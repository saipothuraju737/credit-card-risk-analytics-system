"""Dataset loading, schema, validation and the scikit-learn preprocessing pipeline.

Everything that touches raw customer features lives here so that training, the API
and the tests share ONE definition of the schema and of the cleaning rules.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "default.payment.next.month"
ID_COLUMN = "ID"
_TARGET_ALIASES = {"default.payment.next.month", "default"}
_FEATURE_ALIASES = {"PAY_1": "PAY_0"}  # some dataset versions rename PAY_0 to PAY_1

MONTHS = ["Sep 2005", "Aug 2005", "Jul 2005", "Jun 2005", "May 2005", "Apr 2005"]


class DatasetError(Exception):
    """Raised when the supplied CSV cannot be used. Message is safe to show to users."""


def _spec(name, label, desc, kind, lo=None, hi=None, choices=None, integer=False, unit=None):
    return dict(name=name, label=label, description=desc, kind=kind, min=lo, max=hi,
                choices=choices, integer=integer, unit=unit)


_PAY_DESC = ("Repayment status in {m}: -2 = no consumption, -1 = paid in full, 0 = revolving credit "
             "(minimum paid), 1..9 = months of payment delay.")

FEATURE_SPECS: list[dict] = [
    _spec("LIMIT_BAL", "Credit limit", "Amount of credit granted (NT$), including family/supplementary credit.",
          "numeric", 1, 10_000_000, unit="NT$"),
    _spec("SEX", "Sex (recorded category)", "Sex category as recorded in the source dataset. "
          "Included because it is in the data; see the fairness notes before using it in any real setting.",
          "categorical", choices={1: "Male", 2: "Female"}, integer=True),
    _spec("EDUCATION", "Education", "Education level category (codes 0, 5 and 6 in the data are folded into 'Other').",
          "categorical", choices={1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}, integer=True),
    _spec("MARRIAGE", "Marital status", "Marital-status category (code 0 in the data is folded into 'Other').",
          "categorical", choices={1: "Married", 2: "Single", 3: "Other"}, integer=True),
    _spec("AGE", "Age", "Age in years.", "numeric", 18, 100, integer=True, unit="years"),
]
for _i, _col in enumerate(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]):
    FEATURE_SPECS.append(_spec(_col, f"Repayment status, {MONTHS[_i]}", _PAY_DESC.format(m=MONTHS[_i]),
                               "numeric", -2, 9, integer=True))
for _i in range(6):
    FEATURE_SPECS.append(_spec(f"BILL_AMT{_i + 1}", f"Bill statement, {MONTHS[_i]}",
                               f"Amount of bill statement in {MONTHS[_i]} (NT$). Negative values mean a credit balance.",
                               "numeric", -5_000_000, 10_000_000, unit="NT$"))
for _i in range(6):
    FEATURE_SPECS.append(_spec(f"PAY_AMT{_i + 1}", f"Payment made, {MONTHS[_i]}",
                               f"Amount paid in {MONTHS[_i]} (NT$).", "numeric", 0, 10_000_000, unit="NT$"))

FEATURES: list[str] = [s["name"] for s in FEATURE_SPECS]
CATEGORICAL: list[str] = [s["name"] for s in FEATURE_SPECS if s["kind"] == "categorical"]
NUMERIC: list[str] = [c for c in FEATURES if c not in CATEGORICAL]
SPEC_BY_NAME = {s["name"]: s for s in FEATURE_SPECS}


# ----------------------------------------------------------------------------- loading
def _norm(col: str) -> str:
    return re.sub(r"[^a-z0-9]+", ".", str(col).strip().lower()).strip(".")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset(path) -> pd.DataFrame:
    """Read the UCI credit-card CSV, detect the target column and canonicalise names."""
    path = Path(path)
    if not path.exists():
        raise DatasetError(
            f"Dataset file not found: {path.name}. Download UCI_Credit_Card.csv from Kaggle "
            "(uciml/default-of-credit-card-clients-dataset) and place it in the data/ folder.")
    df = None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
        except Exception as exc:  # parser errors etc.
            raise DatasetError(f"The file could not be parsed as CSV ({type(exc).__name__}).") from exc
    if df is None or df.empty:
        raise DatasetError("The CSV file is empty or could not be decoded.")
    return canonicalise_columns(df, require_target=True)


def canonicalise_columns(df: pd.DataFrame, require_target: bool = False) -> pd.DataFrame:
    """Strip whitespace, upper-case feature names, map known aliases and the target name."""
    rename = {}
    for col in df.columns:
        key = str(col).strip()
        if _norm(key) in _TARGET_ALIASES:
            rename[col] = TARGET
        elif key.upper() == ID_COLUMN:
            rename[col] = ID_COLUMN
        else:
            up = key.upper().replace(" ", "_")
            rename[col] = _FEATURE_ALIASES.get(up, up)
    df = df.rename(columns=rename)
    if require_target:
        if TARGET not in df.columns:
            raise DatasetError("Could not find the target column (expected 'default.payment.next.month').")
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            raise DatasetError(f"Dataset is missing expected feature columns: {', '.join(missing)}")
    return df


def split_xy(df: pd.DataFrame):
    """Return (X, y). ID and target are never part of X."""
    y = df[TARGET].astype(int)
    X = df[FEATURES].copy()
    assert TARGET not in X.columns and ID_COLUMN not in X.columns
    return X, y


# ----------------------------------------------------------------------------- cleaning
def clean_features(X: pd.DataFrame) -> pd.DataFrame:
    """Documented, deterministic category fixes (applied inside the pipeline, train and inference).

    EDUCATION 0/5/6 are undocumented codes -> 'Other' (4). MARRIAGE 0 is undocumented -> 'Other' (3).
    """
    X = X.copy()
    X["EDUCATION"] = X["EDUCATION"].where(~X["EDUCATION"].isin([0, 5, 6]), 4)
    X["MARRIAGE"] = X["MARRIAGE"].where(X["MARRIAGE"] != 0, 3)
    return X


def build_preprocessor() -> Pipeline:
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    ct = ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)], verbose_feature_names_out=True)
    return Pipeline([("clean", FunctionTransformer(clean_features, validate=False, feature_names_out="one-to-one")), ("prep", ct)])


def build_pipeline(estimator) -> Pipeline:
    """Cleaning -> imputation/scaling/one-hot -> estimator. All state is fitted on training data only."""
    return Pipeline([("clean", FunctionTransformer(clean_features, validate=False, feature_names_out="one-to-one")),
                     ("prep", build_preprocessor().named_steps["prep"]),
                     ("clf", estimator)])


def original_feature_name(transformed_name: str) -> str:
    """Map 'num__PAY_0' / 'cat__EDUCATION_2' back to the raw input column."""
    base = transformed_name.split("__", 1)[-1]
    for c in CATEGORICAL:
        if base == c or base.startswith(c + "_"):
            return c
    return base


# ----------------------------------------------------------------------------- validation
def validate_frame(df: pd.DataFrame):
    """Validate raw inputs. Returns (clean_df, errors) where errors is a list of
    {row, field, message}; row is the 1-based data-row number. Rows with any error are
    flagged and must be excluded by the caller (we never silently impute user data)."""
    out = pd.DataFrame(index=df.index)
    bad = pd.Series(False, index=df.index)
    errors: list[dict] = []

    def flag(mask, field, msg):
        nonlocal bad
        for idx in df.index[mask & ~bad_fields[field]]:
            errors.append({"row": int(df.index.get_loc(idx)) + 1, "field": field, "message": msg})
        bad_fields[field] |= mask
        bad = bad | mask

    bad_fields = {f: pd.Series(False, index=df.index) for f in FEATURES}
    for spec in FEATURE_SPECS:
        f = spec["name"]
        raw = df[f]
        num = pd.to_numeric(raw, errors="coerce")
        blank = raw.isna() | (raw.astype(str).str.strip() == "")
        flag(blank, f, "missing value")
        flag(~blank & num.isna(), f, "not a number")
        ok = num.notna()
        flag(ok & ~np.isfinite(num.where(ok, 0)), f, "not a finite number")
        if spec["integer"]:
            flag(ok & (num != np.floor(num.where(ok, 0))), f, "must be a whole number")
        if spec["kind"] == "categorical":
            allowed = set(spec["choices"]) | ({0, 5, 6} if f == "EDUCATION" else set()) | ({0} if f == "MARRIAGE" else set())
            flag(ok & ~num.isin(list(allowed)), f, f"must be one of {sorted(allowed)}")
        else:
            flag(ok & ((num < spec["min"]) | (num > spec["max"])), f,
                 f"must be between {spec['min']:,} and {spec['max']:,}")
        out[f] = num
    errors.sort(key=lambda e: (e["row"], e["field"]))
    return out, errors
