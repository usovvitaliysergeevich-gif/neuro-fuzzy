from __future__ import annotations

import uuid
import json
import os
import inspect
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score


MODEL_TYPES = {"linear_regression", "ridge", "logistic_regression", "lasso", "svm", "svc", "knn",
               "knn_classifier", "decision_tree", "random_forest"}
# Models trained on categorical targets: evaluated with accuracy and a stratified split.
CLASSIFIER_TYPES = {"logistic_regression", "svc", "knn_classifier"}
MODEL_INDEX: dict[str, dict] = {}


def correlation(frame: pd.DataFrame, columns: list[str] | None = None) -> dict:
    numeric = frame.select_dtypes(include="number")
    if columns:
        missing = [c for c in columns if c not in frame.columns]
        if missing:
            raise ValueError(f"Columns not found: {missing}")
        non_numeric = [c for c in columns if not pd.api.types.is_numeric_dtype(frame[c])]
        if non_numeric:
            raise ValueError(f"Correlation requires numeric columns: {non_numeric}")
        numeric = frame[columns]
    if numeric.shape[1] < 2:
        raise ValueError("At least two numeric columns are required")
    matrix = numeric.corr().astype(object).where(pd.notna(numeric.corr()), None)
    return {"columns": list(matrix.columns), "matrix": matrix.to_dict(orient="index")}


def _make_model(model_type: str, params: dict):
    if model_type not in MODEL_TYPES:
        raise ValueError(f"Unsupported model_type. Choose: {sorted(MODEL_TYPES)}")
    if model_type == "linear_regression": return LinearRegression()
    # Distance- and margin-based estimators are scale-sensitive, so they get an
    # automatic StandardScaler step inside the fitted pipeline (fit on train split only).
    if model_type == "ridge": return make_pipeline(StandardScaler(), Ridge(alpha=float(params.get("alpha", 1.0))))
    if model_type == "lasso": return make_pipeline(StandardScaler(), Lasso(alpha=float(params.get("alpha", 1.0)), max_iter=int(params.get("max_iter", 5000))))
    if model_type == "logistic_regression":
        penalty = str(params.get("penalty", "l2"))
        if penalty not in {"l1", "l2"}:
            raise ValueError("Logistic regression penalty must be l1 or l2")
        # scikit-learn 1.8 deprecates `penalty` in favor of `l1_ratio`;
        # keep compatibility with the project's supported 1.5–1.x range.
        logistic_kwargs = {"max_iter": int(params.get("max_iter", 5000)), "tol": 1e-3,
                           "solver": "liblinear"}
        if "l1_ratio" in inspect.signature(LogisticRegression).parameters:
            logistic_kwargs["l1_ratio"] = 1.0 if penalty == "l1" else 0.0
        else:
            logistic_kwargs["penalty"] = penalty
        classifier = LogisticRegression(**logistic_kwargs)
        return make_pipeline(StandardScaler(), classifier)
    if model_type == "svm": return make_pipeline(StandardScaler(), SVR(C=float(params.get("C", 1.0)), kernel=str(params.get("kernel", "rbf"))))
    if model_type == "svc": return make_pipeline(StandardScaler(), SVC(C=float(params.get("C", 1.0)), kernel=str(params.get("kernel", "rbf"))))
    if model_type == "knn": return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=int(params.get("n_neighbors", 5))))
    if model_type == "knn_classifier": return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=int(params.get("n_neighbors", 5))))
    if model_type == "decision_tree": return DecisionTreeRegressor(max_depth=params.get("max_depth"), random_state=int(params.get("random_state", 42)))
    return RandomForestRegressor(n_estimators=int(params.get("n_estimators", 100)), max_depth=params.get("max_depth"), random_state=int(params.get("random_state", 42)))


def train_model(frame: pd.DataFrame, model_type: str, feature_columns: list[str], target_column: str, params: dict, model_dir: Path, owner_id: str) -> dict:
    if not feature_columns or len(set(feature_columns)) != len(feature_columns):
        raise ValueError("Provide unique feature_columns")
    if target_column in feature_columns:
        raise ValueError("Target column must not be a feature")
    required = feature_columns + [target_column]
    missing = [c for c in required if c not in frame.columns]
    if missing: raise ValueError(f"Columns not found: {missing}")
    data = frame[required].dropna()
    if len(data) < 5: raise ValueError("At least 5 complete rows are required")
    X = data[feature_columns]
    if not all(pd.api.types.is_numeric_dtype(X[c]) for c in feature_columns):
        raise ValueError("Model features must be numeric; encode categories first")
    y = data[target_column]
    model = _make_model(model_type, params or {})
    if model_type in CLASSIFIER_TYPES:
        if y.nunique() < 2: raise ValueError(f"{model_type} classifier requires at least two target classes")
        if y.nunique() > len(y) // 2:  # small sample guard, not a statistical restriction
            raise ValueError("Not enough repeated observations per class for a stable train/test split")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        metrics = {"accuracy": float(accuracy_score(y_test, predicted))}
        task_type = "classification"
    else:
        if not pd.api.types.is_numeric_dtype(y): raise ValueError("Regression target must be numeric")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        metrics = {"rmse": float(np.sqrt(mean_squared_error(y_test, predicted))),
                   "mae": float(mean_absolute_error(y_test, predicted)),
                   "r2": float(r2_score(y_test, predicted)) if len(y_test) > 1 else 0.0}
        task_type = "regression"
    model_id = str(uuid.uuid4())
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / f"{model_id}.joblib"
    joblib.dump(model, path)
    record = {"owner_id": owner_id, "path": str(path), "features": feature_columns,
              "target": target_column, "model_type": model_type, "task_type": task_type}
    MODEL_INDEX[model_id] = record
    (model_dir / f"{model_id}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    return {"model_id": model_id, "model_type": model_type, "task_type": task_type,
            "feature_columns": feature_columns, "target_column": target_column, "metrics": metrics}


def predict(model_id: str, owner_id: str, features: dict[str, float], model_dir: Path | None = None) -> dict:
    record = MODEL_INDEX.get(model_id)
    if record is None:
        # Recover model metadata after an API process restart from the persistent artifact volume.
        model_root = model_dir or (Path(os.getenv("NEURO_FUZZY_DATA_DIR", ".data/neuro_fuzzy")) / "models")
        for model_root in (model_root,):
            metadata_path = model_root / f"{model_id}.json"
            if metadata_path.is_file():
                try:
                    record = json.loads(metadata_path.read_text(encoding="utf-8"))
                    MODEL_INDEX[model_id] = record
                except (OSError, ValueError):
                    record = None
                break
    if record is None or record["owner_id"] != owner_id:
        raise KeyError("Model not found")
    expected = record["features"]
    if set(features) != set(expected):
        raise ValueError(f"features must contain exactly: {expected}")
    frame = pd.DataFrame([{name: features[name] for name in expected}], columns=expected)
    model = joblib.load(record["path"])
    value = model.predict(frame)[0]
    if isinstance(value, np.generic): value = value.item()
    return {"model_id": model_id, "prediction": value}
