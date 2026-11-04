import numpy as np
import pandas as pd
import pytest

from ml.preprocessing import (CATEGORICAL, FEATURES, ID_COLUMN, TARGET, DatasetError, build_pipeline, canonicalise_columns,
                              clean_features, load_dataset, split_xy, validate_frame)


def test_dataset_loads_and_target_detected(data_csv):
    df = load_dataset(data_csv)
    assert TARGET in df.columns and set(FEATURES) <= set(df.columns)
    assert set(df[TARGET].unique()) <= {0, 1}


def test_target_and_id_excluded_from_features(data_csv):
    X, y = split_xy(load_dataset(data_csv))
    assert TARGET not in X.columns and ID_COLUMN not in X.columns
    assert list(X.columns) == FEATURES and len(X) == len(y)


def test_target_alias_and_pay1_alias():
    df = pd.DataFrame({"default payment next month": [0], "PAY_1": [1], "id": [1]})
    out = canonicalise_columns(df)
    assert TARGET in out.columns and "PAY_0" in out.columns and "ID" in out.columns


def test_missing_file_gives_clear_error(tmp_path):
    with pytest.raises(DatasetError) as e:
        load_dataset(tmp_path / "nope.csv")
    assert "not found" in str(e.value) and str(tmp_path) not in str(e.value)  # no filesystem path leak


def test_clean_features_folds_undocumented_codes(data_csv):
    X, _ = split_xy(load_dataset(data_csv))
    X = X.head(4).copy()
    X["EDUCATION"] = [0, 5, 6, 2]; X["MARRIAGE"] = [0, 1, 2, 3]
    c = clean_features(X)
    assert list(c["EDUCATION"]) == [4, 4, 4, 2] and list(c["MARRIAGE"]) == [3, 1, 2, 3]


def test_validate_frame_flags_problems(sample_rows):
    X = sample_rows[FEATURES].astype(object).copy().head(4)
    X.loc[0, "AGE"] = None
    X.loc[1, "LIMIT_BAL"] = "abc"
    X.loc[2, "SEX"] = 7
    X.loc[3, "PAY_0"] = 1.5
    _, errs = validate_frame(X)
    got = {(e["row"], e["field"]) for e in errs}
    assert got == {(1, "AGE"), (2, "LIMIT_BAL"), (3, "SEX"), (4, "PAY_0")}


def test_validate_frame_accepts_real_rows(sample_rows):
    _, errs = validate_frame(sample_rows[FEATURES])
    assert errs == []


def test_pipeline_handles_unseen_category_and_has_no_leakage(data_csv):
    from sklearn.linear_model import LogisticRegression
    X, y = split_xy(load_dataset(data_csv))
    pipe = build_pipeline(LogisticRegression(max_iter=500)).fit(X.iloc[:1500], y.iloc[:1500])
    odd = X.iloc[1500:1502].copy(); odd["EDUCATION"] = 99
    assert pipe.predict_proba(odd).shape == (2, 2)
    names = pipe[:-1].get_feature_names_out()
    assert not any("default" in n.lower() for n in names)
