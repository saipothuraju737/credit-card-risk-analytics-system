"""Group metrics for the deployed model, and the effect of removing sensitive features.

    python -m ml.fairness            # writes reports/fairness.md

Uses the same stratified test split as training. Nothing in models/ is changed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import Config
from ml.preprocessing import CATEGORICAL, NUMERIC, SPEC_BY_NAME, clean_features, load_dataset, split_xy
from ml.train_model import METADATA_FILE, PIPELINE_FILE

SENSITIVE = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]


def group_table(groups: pd.Series, y: pd.Series, p, flag) -> str:
    lines = ["| Group | Customers | Actual default | Flagged | Recall | False-positive rate | ROC-AUC |", "|---|---|---|---|---|---|---|"]
    frame = pd.DataFrame({"g": groups.values, "y": y.values, "p": p, "f": flag})
    for name, g in frame.groupby("g", observed=True):
        auc = f"{roc_auc_score(g.y, g.p):.3f}" if g.y.nunique() == 2 else "n/a"
        note = " (small group)" if len(g) < 200 else ""
        lines.append(f"| {name}{note} | {len(g)} | {g.y.mean():.1%} | {g.f.mean():.1%} | "
                     f"{g.f[g.y == 1].mean():.1%} | {g.f[g.y == 0].mean():.1%} | {auc} |")
    return "\n".join(lines)


def without(estimator, dropped):
    ct = ColumnTransformer([
        ("num", "passthrough", [c for c in NUMERIC if c not in dropped]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), [c for c in CATEGORICAL if c not in dropped]),
    ])
    from sklearn.preprocessing import FunctionTransformer
    return Pipeline([("clean", FunctionTransformer(clean_features)), ("prep", ct), ("clf", clone(estimator))])


def main():
    meta = json.loads((Config.MODEL_DIR / METADATA_FILE).read_text())
    pipe = joblib.load(Config.MODEL_DIR / PIPELINE_FILE)
    X, y = split_xy(load_dataset(Config.DATA_PATH))
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=Config.TEST_SIZE, stratify=y, random_state=Config.RANDOM_SEED)
    threshold = meta["threshold"]["value"]
    p = pipe.predict_proba(X_te)[:, 1]
    flag = (p >= threshold).astype(int)

    out = ["# Fairness report", "",
           f"Model: {meta['model_name']} ({meta['model_version']}), threshold {threshold}, held-out test set of {len(y_te)} customers.",
           "This describes differences between groups. It does not show that the model is fair.", ""]
    cleaned = clean_features(X_te)
    for col in ["SEX", "EDUCATION", "MARRIAGE"]:
        out += [f"## By {col}", "", group_table(cleaned[col].map(SPEC_BY_NAME[col]["choices"]), y_te, p, flag), ""]
    ages = pd.cut(X_te["AGE"], [0, 29, 39, 49, 200], labels=["under 30", "30-39", "40-49", "50 and over"])
    out += ["## By age", "", group_table(ages, y_te, p, flag), ""]

    cv = StratifiedKFold(5, shuffle=True, random_state=Config.RANDOM_SEED)
    out += ["## Removing sensitive features", "", "Same model settings, 5-fold cross-validation on the training split.", "",
            "| Features removed | CV ROC-AUC |", "|---|---|"]
    for dropped in ([], ["SEX"], SENSITIVE):
        score = cross_val_score(without(pipe[-1], dropped), X_tr, y_tr, cv=cv, scoring="roc_auc")
        out.append(f"| {', '.join(dropped) or 'none'} | {score.mean():.4f} ± {score.std():.4f} |")
    out += ["", "Removing a feature does not remove bias that other features carry indirectly."]

    path = Path("reports/fairness.md")
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(out) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
