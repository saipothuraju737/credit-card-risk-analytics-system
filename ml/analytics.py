"""Descriptive statistics computed from the real dataset (used by the dashboard & README EDA)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocessing import FEATURES, TARGET, SPEC_BY_NAME, split_xy

PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]


def _rate_table(series: pd.Series, y: pd.Series) -> list[dict]:
    g = pd.DataFrame({"k": series, "y": y}).groupby("k", observed=True)["y"].agg(["count", "sum", "mean"])
    return [{"label": str(k), "count": int(r["count"]), "defaults": int(r["sum"]), "default_rate": float(r["mean"])}
            for k, r in g.iterrows()]


def compute_analytics(df: pd.DataFrame) -> dict:
    X, y = split_xy(df)
    n = len(df)
    d = int(y.sum())
    out: dict = {
        "records": n,
        "defaults": d,
        "non_defaults": n - d,
        "default_rate": d / n,
        "non_default_rate": (n - d) / n,
    }
    # credit limit histogram + default rate per bin
    edges = [0, 25_000, 50_000, 100_000, 150_000, 200_000, 300_000, 400_000, 1_000_001]
    labels = ["<=25k", "25-50k", "50-100k", "100-150k", "150-200k", "200-300k", "300-400k", ">400k"]
    b = pd.cut(X["LIMIT_BAL"], bins=edges, labels=labels, right=True)
    out["credit_limit_bins"] = _rate_table(b, y)
    # age groups
    ab = pd.cut(X["AGE"], bins=[17, 24, 29, 34, 39, 44, 49, 59, 120], labels=["<=24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-59", "60+"])
    out["age_groups"] = _rate_table(ab, y)
    # repayment status: distribution and default rate for the most recent month and each month
    out["pay_status_latest"] = sorted(_rate_table(X["PAY_0"], y), key=lambda r: int(r["label"]))
    out["pay_status_by_month"] = {c: {str(k): int(v) for k, v in X[c].value_counts().sort_index().items()} for c in PAY_COLS}
    # categorical group default rates (after the same cleaning used in the pipeline)
    edu = X["EDUCATION"].where(~X["EDUCATION"].isin([0, 5, 6]), 4)
    mar = X["MARRIAGE"].where(X["MARRIAGE"] != 0, 3)
    for name, ser in (("SEX", X["SEX"]), ("EDUCATION", edu), ("MARRIAGE", mar)):
        rows = _rate_table(ser, y)
        for r in rows:
            r["label"] = SPEC_BY_NAME[name]["choices"].get(int(r["label"]), r["label"])
        out[f"by_{name.lower()}"] = rows
    # months delayed in the last 6 months (count of PAY_x > 0)
    delayed = (X[PAY_COLS] > 0).sum(axis=1)
    out["delayed_months"] = _rate_table(delayed, y)
    # repayment ratio: payments / bills, recent month (for bills > 0)
    mask = X["BILL_AMT2"] > 0
    ratio = (X.loc[mask, "PAY_AMT1"] / X.loc[mask, "BILL_AMT2"]).clip(0, 1.5)
    rb = pd.cut(ratio, bins=[-0.001, 0.0, 0.05, 0.25, 0.5, 0.99, 1.5], labels=["0%", "0-5%", "5-25%", "25-50%", "50-99%", ">=99%"])
    out["payment_ratio_bins"] = _rate_table(rb, y[mask])
    # numeric distribution summaries
    out["numeric_summary"] = {c: {k: float(v) for k, v in X[c].describe().items()} for c in ["LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1"]}
    # bill / payment amount histograms (log-ish bins on positive values)
    for col, key in (("BILL_AMT1", "bill_hist"), ("PAY_AMT1", "pay_hist")):
        e = [-np.inf, 0, 1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000, np.inf]
        lab = ["<=0", "0-1k", "1-5k", "5-10k", "10-25k", "25-50k", "50-100k", "100-250k", ">250k"]
        out[key] = _rate_table(pd.cut(X[col], bins=e, labels=lab), y)
    # association with the target (Spearman handles ordinal PAY codes); NOT causal
    corr = X.apply(lambda s: s.corr(y, method="spearman")).sort_values(key=lambda s: s.abs(), ascending=False)
    out["target_association_spearman"] = [{"feature": k, "rho": float(v)} for k, v in corr.items()]
    return out


def data_quality_report(df: pd.DataFrame) -> dict:
    X, y = split_xy(df)
    return {
        "rows": int(df.shape[0]), "columns": int(df.shape[1]),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicate_rows_full": int(df.duplicated().sum()),
        "duplicate_rows_excluding_id": int(df.drop(columns=["ID"], errors="ignore").duplicated().sum()),
        "class_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "undocumented_codes": {
            "EDUCATION in {0,5,6}": int(X["EDUCATION"].isin([0, 5, 6]).sum()),
            "MARRIAGE == 0": int((X["MARRIAGE"] == 0).sum()),
        },
        "negative_bill_amounts": int((X[[f"BILL_AMT{i}" for i in range(1, 7)]] < 0).any(axis=1).sum()),
    }
