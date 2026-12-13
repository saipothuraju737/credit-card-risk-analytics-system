"""Fixtures. A SMALL model is trained once per session in a temp dir so tests never touch models/ or the real DB.
If data/UCI_Credit_Card.csv is absent, a synthetic schema-conforming CSV is generated ONLY for these tests."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import create_app
from ml.preprocessing import FEATURES, TARGET
from ml.train_model import run_training

REAL_CSV = ROOT / "data" / "UCI_Credit_Card.csv"


def _synthetic(path, n=3000, seed=0):
    r = np.random.RandomState(seed)
    d = {"ID": np.arange(1, n + 1), "LIMIT_BAL": r.choice([20000, 50000, 100000, 200000, 400000], n).astype(float),
         "SEX": r.choice([1, 2], n), "EDUCATION": r.choice([1, 2, 3, 4], n), "MARRIAGE": r.choice([1, 2, 3], n), "AGE": r.randint(21, 70, n)}
    for c in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
        d[c] = r.choice([-2, -1, 0, 0, 0, 1, 2, 3], n)
    for i in range(1, 7):
        d[f"BILL_AMT{i}"] = r.randint(0, 200000, n).astype(float)
        d[f"PAY_AMT{i}"] = r.randint(0, 20000, n).astype(float)
    df = pd.DataFrame(d)
    df[TARGET] = ((df["PAY_0"] + r.normal(0, 1.5, n)) > 1).astype(int)
    df.to_csv(path, index=False)


@pytest.fixture(scope="session")
def data_csv(tmp_path_factory):
    if REAL_CSV.exists():
        return REAL_CSV
    p = tmp_path_factory.mktemp("data") / "synthetic_test_fixture.csv"
    _synthetic(p)
    return p


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory, data_csv):
    out = tmp_path_factory.mktemp("models")
    run_training(data_csv, out, sample=4000, quick=True, include_svm=False, cv_folds=3, log=lambda *_: None)
    return out


@pytest.fixture()
def app(tmp_path, model_dir, data_csv):
    return create_app({"TESTING": True, "MODEL_DIR": model_dir, "DATABASE_PATH": tmp_path / "t.db", "DATA_PATH": data_csv, "ADMIN_TOKEN": "",
                       "DATABASE_URL": "", "ADMIN_PASSWORD": "test-password", "CSRF_ENABLED": False, "RATE_LIMIT_ENABLED": False})


@pytest.fixture()
def client(app):
    c = app.test_client()
    with c.session_transaction() as s:
        s["logged_in"] = True
    return c


@pytest.fixture()
def app_no_model(tmp_path):
    return create_app({"TESTING": True, "MODEL_DIR": tmp_path / "empty", "DATABASE_PATH": tmp_path / "t.db", "DATABASE_URL": ""})


@pytest.fixture(scope="session")
def sample_rows(data_csv):
    df = pd.read_csv(data_csv)
    return df.sample(20, random_state=1).reset_index(drop=True)


@pytest.fixture()
def valid_payload(sample_rows):
    return {k: float(sample_rows.loc[0, k]) for k in FEATURES}
