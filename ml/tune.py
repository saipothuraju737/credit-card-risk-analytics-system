"""Hyper-parameter search and calibration check, on the training split only.

    pip install -r requirements-dev.txt
    python -m ml.tune                # writes reports/tuning.md; does NOT change models/
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split

from config import Config
from ml.preprocessing import build_pipeline, load_dataset, split_xy


def searches(seed):
    yield "Random Forest", RandomForestClassifier(random_state=seed, n_jobs=1), {
        "n_estimators": [150, 300, 500], "max_depth": [8, 10, 12, 16], "min_samples_leaf": [5, 10, 20, 40],
        "max_features": ["sqrt", 0.3, 0.5]}
    try:
        from xgboost import XGBClassifier
        yield "XGBoost", XGBClassifier(random_state=seed, n_jobs=1, eval_metric="logloss"), {
            "n_estimators": [200, 400, 600], "max_depth": [2, 3, 4, 6], "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.7, 0.85, 1.0]}
    except ImportError:
        print("xgboost not installed: skipped")
    try:
        from lightgbm import LGBMClassifier
        yield "LightGBM", LGBMClassifier(random_state=seed, n_jobs=1, verbose=-1), {
            "n_estimators": [200, 400, 600], "num_leaves": [7, 15, 31], "learning_rate": [0.01, 0.02, 0.05],
            "min_child_samples": [20, 50, 100], "subsample": [0.7, 0.85, 1.0], "subsample_freq": [1]}
    except ImportError:
        print("lightgbm not installed: skipped")


def main():
    seed = Config.RANDOM_SEED
    X, y = split_xy(load_dataset(Config.DATA_PATH))
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=Config.TEST_SIZE, stratify=y, random_state=seed)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    lines = ["# Tuning report", "",
             "20 random settings per model, 5-fold CV on the training split. The test set is not used.",
             "The best score of a search is slightly optimistic. Deployed Random Forest CV ROC-AUC for reference: 0.7832.", "",
             "| Model | Best CV ROC-AUC (±sd) | Settings |", "|---|---|---|"]
    best = None
    for name, est, grid in searches(seed):
        s = RandomizedSearchCV(build_pipeline(est), {f"clf__{k}": v for k, v in grid.items()}, n_iter=20,
                               scoring="roc_auc", cv=cv, random_state=seed, n_jobs=-1, refit=True)
        s.fit(X_tr, y_tr)
        sd = s.cv_results_["std_test_score"][s.best_index_]
        params = ", ".join(f"{k[5:]}={v}" for k, v in s.best_params_.items())
        lines.append(f"| {name} | {s.best_score_:.4f} ± {sd:.4f} | {params} |")
        print(lines[-1], flush=True)
        if best is None or s.best_score_ > best[0]:
            best = (s.best_score_, name, s.best_estimator_)

    lines += ["", f"## Calibration of the best model ({best[1]})", "", "| Variant | Brier score (lower is better) | CV ROC-AUC |", "|---|---|---|"]
    variants = {"as trained": best[2], "isotonic": CalibratedClassifierCV(best[2], method="isotonic", cv=5),
                "sigmoid": CalibratedClassifierCV(best[2], method="sigmoid", cv=5)}
    for label, model in variants.items():
        r = cross_validate(model, X_tr, y_tr, cv=cv, scoring=["neg_brier_score", "roc_auc"], n_jobs=-1)
        lines.append(f"| {label} | {-r['test_neg_brier_score'].mean():.4f} | {r['test_roc_auc'].mean():.4f} |")

    path = Path("reports/tuning.md")
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
