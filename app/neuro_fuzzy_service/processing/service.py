from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler, LabelEncoder


SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler, "maxabs": MaxAbsScaler}


def _require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    if not columns:
        raise ValueError("At least one column must be specified")
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"Columns not found: {missing}")
    if len(set(columns)) != len(columns):
        raise ValueError("Duplicate columns are not allowed")


def remove_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    _require_columns(frame, columns)
    if len(columns) >= len(frame.columns):
        raise ValueError("At least one column must remain")
    return frame.drop(columns=columns)


def remove_rows(frame: pd.DataFrame, row_indices: list[int]) -> pd.DataFrame:
    if not row_indices:
        raise ValueError("At least one row index must be specified")
    if len(set(row_indices)) != len(row_indices):
        raise ValueError("Duplicate row indices are not allowed")
    if any(i < 0 or i >= len(frame) for i in row_indices):
        raise ValueError("Row index is out of range")
    if len(row_indices) >= len(frame):
        raise ValueError("At least one row must remain")
    return frame.drop(frame.index[row_indices]).reset_index(drop=True)


def edit_cell(frame: pd.DataFrame, row_index: int, column: str, value) -> pd.DataFrame:
    _require_columns(frame, [column])
    if row_index < 0 or row_index >= len(frame):
        raise ValueError("Row index is out of range")
    result = frame.copy()
    result.at[result.index[row_index], column] = value
    return result


def missing_report(frame: pd.DataFrame) -> dict:
    counts = frame.isna().sum().astype(int).to_dict()
    return {"columns": {str(k): v for k, v in counts.items()},
            "total_missing": int(sum(counts.values())),
            "rows_with_missing": int(frame.isna().any(axis=1).sum())}


def drop_missing_rows(frame: pd.DataFrame, subset: list[str] | None = None) -> pd.DataFrame:
    if subset:
        _require_columns(frame, subset)
    result = frame.dropna(subset=subset).reset_index(drop=True)
    if result.empty:
        raise ValueError("Operation would remove all rows")
    return result


def fill_missing_mean(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    result = frame.copy()
    selected = columns or list(result.select_dtypes(include="number").columns)
    if columns:
        _require_columns(result, selected)
    non_numeric = [c for c in selected if not pd.api.types.is_numeric_dtype(result[c])]
    if non_numeric:
        raise ValueError(f"Mean imputation supports numeric columns only: {non_numeric}")
    for column in selected:
        if result[column].isna().any():
            mean = result[column].mean()
            if pd.isna(mean):
                raise ValueError(f"Column '{column}' contains no non-missing values")
            result[column] = result[column].fillna(mean)
    return result


def scale_columns(frame: pd.DataFrame, columns: list[str], scaler: str = "standard", suffix: str = "_scaled") -> pd.DataFrame:
    _require_columns(frame, columns)
    if scaler not in SCALERS:
        raise ValueError(f"Unsupported scaler '{scaler}'. Choose: {sorted(SCALERS)}")
    non_numeric = [c for c in columns if not pd.api.types.is_numeric_dtype(frame[c])]
    if non_numeric:
        raise ValueError(f"Scaling supports numeric columns only: {non_numeric}")
    if not suffix or any(f"{c}{suffix}" in frame.columns for c in columns):
        raise ValueError("Scaled column name already exists or suffix is empty")
    result = frame.copy()
    transformed = SCALERS[scaler]().fit_transform(result[columns])
    for idx, column in enumerate(columns):
        result[f"{column}{suffix}"] = transformed[:, idx]
    return result


def encode_categories(frame: pd.DataFrame, columns: list[str], suffix: str = "_encoded", drop_original: bool = True) -> pd.DataFrame:
    _require_columns(frame, columns)
    result = frame.copy()
    new_names = [f"{c}{suffix}" for c in columns]
    if not suffix or any(n in result.columns and n not in columns for n in new_names):
        raise ValueError("Encoded column name already exists or suffix is empty")
    for column, new_name in zip(columns, new_names):
        if pd.api.types.is_numeric_dtype(result[column]):
            raise ValueError(f"Column '{column}' is already numeric")
        if result[column].isna().any():
            raise ValueError(f"Column '{column}' contains missing values; handle them first")
        encoder = LabelEncoder()
        result[new_name] = encoder.fit_transform(result[column].astype(str))
    if drop_original:
        result = result.drop(columns=columns)
    return result


def one_hot_encode(frame: pd.DataFrame, columns: list[str], drop_original: bool = True) -> pd.DataFrame:
    _require_columns(frame, columns)
    for column in columns:
        if frame[column].isna().any():
            raise ValueError(f"Column '{column}' contains missing values; handle them first")
        if pd.api.types.is_numeric_dtype(frame[column]):
            raise ValueError(f"Column '{column}' must be categorical")
    result = pd.get_dummies(frame, columns=columns, drop_first=False, dtype=int)
    if not drop_original:
        # pandas get_dummies replaces source columns; retain them explicitly when requested.
        for column in columns:
            result.insert(frame.columns.get_loc(column), column, frame[column].values)
    return result
