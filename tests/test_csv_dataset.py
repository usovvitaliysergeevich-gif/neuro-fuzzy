import numpy as np
import pytest

from neuro_fuzzy_service.data import StandardScaler, load_csv_dataset, split_dataset


def test_load_csv_selects_features_and_target_columns(tmp_path):
    path = tmp_path / "measurements.csv"
    path.write_text(
        "depth,gradient,potential,station\n"
        "10,0.2,1.5,A\n"
        "20,0.4,2.5,B\n",
        encoding="utf-8",
    )
    dataset = load_csv_dataset(
        path, feature_columns=["depth", "gradient"], target_columns=["potential"]
    )
    assert dataset.X.tolist() == [[10.0, 0.2], [20.0, 0.4]]
    assert dataset.y.tolist() == [[1.5], [2.5]]
    assert dataset.feature_names == ("depth", "gradient")


def test_load_csv_uses_all_non_target_columns_by_default(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("x1,x2,y\n1,2,3\n", encoding="utf-8")
    dataset = load_csv_dataset(path, target_columns=["y"])
    assert dataset.X.tolist() == [[1.0, 2.0]]


@pytest.mark.parametrize("bad_value", ["", "abc", "nan", "inf"])
def test_load_csv_rejects_empty_nonnumeric_and_nonfinite_values(tmp_path, bad_value):
    path = tmp_path / "bad.csv"
    path.write_text(f"x,y\n1,{bad_value}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_csv_dataset(path, target_columns=["y"])


def test_load_csv_rejects_missing_columns_and_duplicate_headers(tmp_path):
    missing = tmp_path / "missing.csv"
    missing.write_text("x,y\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not found"):
        load_csv_dataset(missing, target_columns=["z"])
    duplicate = tmp_path / "duplicate.csv"
    duplicate.write_text("x,x,y\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_csv_dataset(duplicate, target_columns=["y"])


def test_split_dataset_is_deterministic_disjoint_and_complete():
    X = np.arange(200, dtype=float).reshape(100, 2)
    y = np.arange(100, dtype=float)
    a = split_dataset(X, y, random_state=7)
    b = split_dataset(X, y, random_state=7)
    assert {k: v[0].shape[0] for k, v in a.items()} == {
        "train": 70, "validation": 15, "test": 15
    }
    for key in a:
        np.testing.assert_array_equal(a[key][0], b[key][0])
        np.testing.assert_array_equal(a[key][1], b[key][1])
    all_rows = np.concatenate([a[k][0] for k in ("train", "validation", "test")])
    assert len(np.unique(all_rows[:, 0])) == 100


def test_split_dataset_rejects_invalid_fraction_and_shape():
    X = np.ones((10, 2))
    y = np.ones((9, 1))
    with pytest.raises(ValueError, match="same number"):
        split_dataset(X, y)
    with pytest.raises(ValueError, match="sum"):
        split_dataset(X, np.ones((10, 1)), train_fraction=0.6,
                      validation_fraction=0.2, test_fraction=0.1)


def test_standard_scaler_uses_fit_statistics_and_handles_constant_feature():
    train = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
    scaler = StandardScaler().fit(train)
    transformed = scaler.transform(train)
    np.testing.assert_allclose(transformed[:, 0], [-1.22474487, 0.0, 1.22474487])
    np.testing.assert_allclose(transformed[:, 1], [0.0, 0.0, 0.0])
    validation = scaler.transform(np.array([[7.0, 5.0]]))
    assert validation[0, 0] > transformed[:, 0].max()


def test_standard_scaler_requires_fit_and_valid_feature_count():
    scaler = StandardScaler()
    with pytest.raises(RuntimeError):
        scaler.transform(np.ones((2, 1)))
    scaler.fit(np.ones((3, 2)))
    with pytest.raises(ValueError, match="feature columns"):
        scaler.transform(np.ones((2, 1)))


def test_load_csv_supports_semicolon_delimiter(tmp_path):
    path = tmp_path / "semicolon.csv"
    path.write_text("depth;result\n100;1.25\n", encoding="utf-8")
    dataset = load_csv_dataset(path, target_columns=["result"], delimiter=";")
    assert dataset.X.tolist() == [[100.0]]
    assert dataset.y.tolist() == [[1.25]]


def test_standard_scaler_can_be_restored_from_saved_parameters():
    original = StandardScaler().fit(np.array([[1.0, 2.0], [3.0, 4.0]]))
    restored = StandardScaler.from_parameters(original.mean_, original.scale_)
    sample = np.array([[2.0, 3.0]])
    np.testing.assert_allclose(restored.transform(sample), original.transform(sample))
