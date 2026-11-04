"""Reproducible training script.

    python -m ml.train_model --data data/UCI_Credit_Card.csv

What it does (all numbers written to models/metadata.json are measured, never hard-coded):
  1. loads + audits the CSV, 2. stratified train/test split (test set is never used for selection or tuning),
  3. cross-validates and fits every candidate on the TRAINING split only, 4. evaluates all on the held-out test set,
  5. selects the deployed model by cross-validated ROC-AUC (probability-capable models only),
  6. chooses the decision threshold on out-of-fold TRAINING predictions using a configurable cost ratio,
  7. computes permutation importance + SHAP, calibration, 8. saves pipeline / metadata / analytics atomically.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict, train_test_split
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

if __package__ in (None, ""):  # allow `python ml/train_model.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.analytics import compute_analytics, data_quality_report
from ml.evaluate_model import binary_metrics, threshold_table
from ml.explain import Explainer
from ml.preprocessing import (CATEGORICAL, FEATURE_SPECS, FEATURES, TARGET, build_pipeline, file_sha256,
                              load_dataset, split_xy)

PIPELINE_FILE = "credit_default_pipeline.joblib"
METADATA_FILE = "metadata.json"
ANALYTICS_FILE = "analytics.json"
RISK_BAND_FACTOR = 0.6  # "Medium" starts at 60% of the decision threshold (a configuration choice, not learned)


def candidates(seed: int, quick: bool, include_svm: bool) -> dict:
    n_rf = 60 if quick else 150
    n_gb = 60 if quick else 200
    c = {
        "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=seed), True, "Linear, interpretable baseline"),
        "Logistic Regression (balanced weights)": (LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed), True, "Linear; class weights applied inside training only"),
        "Decision Tree": (DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, random_state=seed), True, "Single shallow tree"),
        "Random Forest": (RandomForestClassifier(n_estimators=n_rf, min_samples_leaf=10, max_depth=12, n_jobs=-1, random_state=seed), True, "Bagged trees"),
        "Random Forest (balanced weights)": (RandomForestClassifier(n_estimators=n_rf, min_samples_leaf=10, max_depth=12, class_weight="balanced_subsample", n_jobs=-1, random_state=seed), True, "Bagged trees; class weights inside training only"),
        "Gradient Boosting": (GradientBoostingClassifier(n_estimators=n_gb, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=seed), True, "Boosted shallow trees"),
    }
    if include_svm:
        c["Support Vector Machine (RBF)"] = (SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed), False,
                                           "Kernel SVM; no calibrated probabilities, so not eligible for deployment")
    return c


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def feature_stats(X: pd.DataFrame) -> dict:
    stats = {}
    for s in FEATURE_SPECS:
        col = X[s["name"]]
        d = {"observed_min": float(col.min()), "observed_max": float(col.max())}
        d["typical"] = float(col.mode().iloc[0]) if s["kind"] == "categorical" else float(col.median())
        stats[s["name"]] = d
    return stats


def run_training(data_path, out_dir, seed=42, test_size=0.2, cost_fn=2.0, cost_fp=1.0, cv_folds=5,
                 sample=None, quick=False, include_svm=True, log=print) -> dict:
    t_start = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. data ---------------------------------------------------------------------------------
    df = load_dataset(data_path)
    quality = data_quality_report(df)
    analytics = compute_analytics(df)  # descriptive stats on the FULL dataset (no model fitting involved)
    log(f"Loaded {quality['rows']} rows x {quality['columns']} cols; defaults={quality['class_counts']}")
    if sample:
        df, _ = train_test_split(df, train_size=min(sample, int(len(df) * 0.9)), stratify=df[TARGET], random_state=seed)
    X, y = split_xy(df)
    assert TARGET not in X.columns

    # 2. split --------------------------------------------------------------------------------
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    log(f"Train {len(X_tr)} / Test {len(X_te)} (stratified, seed={seed}); train default rate {y_tr.mean():.4f}, test {y_te.mean():.4f}")

    # 3-4. candidates ---------------------------------------------------------------------------
    results, fitted = [], {}
    scoring = {"roc_auc": "roc_auc", "average_precision": "average_precision", "f1": "f1", "recall": "recall", "precision": "precision"}
    for name, (est, proba, note) in candidates(seed, quick, include_svm).items():
        folds = 3 if "Support Vector" in name else cv_folds
        cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
        t0 = time.time()
        cvr = cross_validate(build_pipeline(clone(est)), X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=1)
        cv_seconds = time.time() - t0
        t0 = time.time()
        pipe = build_pipeline(clone(est)).fit(X_tr, y_tr)
        train_seconds = time.time() - t0
        t0 = time.time()
        scores = pipe.predict_proba(X_te)[:, 1] if proba else pipe.decision_function(X_te)
        pred = pipe.predict(X_te)
        infer_ms = (time.time() - t0) / len(X_te) * 1000
        m = binary_metrics(y_te, pred, scores, proba)
        results.append({
            "name": name, "note": note, "supports_probability": proba, "cv_folds": folds,
            "cv": {k: {"mean": float(np.mean(cvr[f"test_{k}"])), "std": float(np.std(cvr[f"test_{k}"]))} for k in scoring},
            "test_at_default_cutoff": m, "train_seconds": train_seconds, "cv_seconds": cv_seconds,
            "inference_ms_per_row": infer_ms, "decision_cutoff": "predict_proba >= 0.5" if proba else "decision_function >= 0",
            "params": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in est.get_params().items()},
        })
        fitted[name] = pipe
        log(f"  {name:42s} cv-AUC {results[-1]['cv']['roc_auc']['mean']:.4f}  test-AUC {m['roc_auc']:.4f}  "
            f"F1 {m['f1']:.3f}  recall {m['recall']:.3f}  fit {train_seconds:.1f}s")

    # 5. selection (cross-validation only; the test set plays no part) ----------------------------
    eligible = [r for r in results if r["supports_probability"] and "balanced" not in r["name"]]
    best = max(eligible, key=lambda r: r["cv"]["roc_auc"]["mean"])
    runner = sorted(eligible, key=lambda r: -r["cv"]["roc_auc"]["mean"])[1]
    sel_name = best["name"]
    pipe = fitted[sel_name]
    reason = (f"{sel_name} had the highest mean {best['cv_folds']}-fold cross-validated ROC-AUC on the training split "
              f"({best['cv']['roc_auc']['mean']:.4f} vs {runner['cv']['roc_auc']['mean']:.4f} for {runner['name']}). "
              "Only models that output probabilities were eligible, and class-weighted variants were excluded from deployment because re-weighting classes inflates predicted probabilities and the application reports an estimated probability of default (they are still compared). "
              "Accuracy was not used for selection: with ~22% positives, a model that never flags anyone already scores ~78%.")

    # 6. threshold from out-of-fold TRAINING predictions ----------------------------------------
    oof = cross_val_predict(clone(pipe), X_tr, y_tr, cv=StratifiedKFold(cv_folds, shuffle=True, random_state=seed + 1),
                            method="predict_proba", n_jobs=1)[:, 1]
    grid = threshold_table(y_tr, oof, cost_fn, cost_fp)
    chosen = min(grid, key=lambda r: (r["cost_per_customer"], r["threshold"]))
    f1_best = max(grid, key=lambda r: r["f1"])
    thr = chosen["threshold"]
    scores_te = pipe.predict_proba(X_te)[:, 1]
    sel_metrics = binary_metrics(y_te, (scores_te >= thr).astype(int), scores_te, True)
    log(f"Selected {sel_name}; threshold {thr:.2f} (cost FN:FP = {cost_fn}:{cost_fp}); test recall {sel_metrics['recall']:.3f} precision {sel_metrics['precision']:.3f}")

    # 7. calibration, importance --------------------------------------------------------------
    frac_pos, mean_pred = calibration_curve(y_te, scores_te, n_bins=10, strategy="quantile")
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(X_te), size=min(2000, len(X_te)), replace=False)
    pi = permutation_importance(pipe, X_te.iloc[idx], y_te.iloc[idx], scoring="roc_auc", n_repeats=3, random_state=seed, n_jobs=1)
    perm = sorted(({"feature": f, "importance": float(m), "std": float(s)} for f, m, s in zip(FEATURES, pi.importances_mean, pi.importances_std)),
                  key=lambda d: -d["importance"])
    explainer = Explainer(pipe)
    shap_global = explainer.global_importance(X_te.iloc[idx[:1000]])

    band_low = round(thr * RISK_BAND_FACTOR, 4)
    bands = {"high_min": thr, "medium_min": band_low}
    risk = np.where(scores_te >= thr, "High", np.where(scores_te >= band_low, "Medium", "Low"))
    version = "1.0.0-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")

    meta = {
        "model_name": sel_name, "model_version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selection_reason": reason, "selection_criterion": "mean cross-validated ROC-AUC (training split)",
        "threshold": {"value": thr, "method": "minimise expected misclassification cost on out-of-fold training predictions",
                      "cost_false_negative": cost_fn, "cost_false_positive": cost_fp,
                      "f1_optimal_threshold_for_reference": f1_best["threshold"], "curve": grid[::2],
                      "rationale": "A missed future defaulter (false negative) is assumed to be costlier than an unnecessary, human-reviewed follow-up (false positive). "
                                   "The cost ratio is an ASSUMPTION set in configuration; replace it with Geldium-style business estimates before relying on the threshold."},
        "risk_bands": {**bands, "definition": "High: p >= threshold. Medium: p >= 0.6 x threshold. Low: otherwise. Band edges are a configuration choice, not learned from data."},
        "dataset": {"source_file": Path(data_path).name, "sha256": file_sha256(Path(data_path)), "target": TARGET,
                    "quality": quality, "rows_used_for_training_run": int(len(df)), "sampled": bool(sample)},
        "split": {"test_size": test_size, "random_seed": seed, "stratified": True, "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
                  "train_default_rate": float(y_tr.mean()), "test_default_rate": float(y_te.mean())},
        "models": results,
        "selected_test_metrics_at_threshold": sel_metrics,
        "calibration": {"mean_predicted": mean_pred.tolist(), "fraction_positive": frac_pos.tolist(),
                        "note": "Quantile bins on the held-out test set. Points near the diagonal mean predicted probabilities match observed default frequencies."},
        "test_prediction_summary": {
            "n": int(len(X_te)), "predicted_default": int((scores_te >= thr).sum()), "predicted_no_default": int((scores_te < thr).sum()),
            "risk_counts": {k: int((risk == k).sum()) for k in ("Low", "Medium", "High")},
            "mean_probability": float(scores_te.mean()),
            "probability_histogram": np.histogram(scores_te, bins=np.linspace(0, 1, 11))[0].tolist(),
            "note": "Model predictions on the held-out test set only (never used for training or selection)."},
        "feature_importance": {"permutation_roc_auc_drop": perm, "shap_mean_abs": shap_global,
                               "shap_units": explainer.units, "shap_method": explainer.method},
        "features": FEATURES, "categorical_features": CATEGORICAL, "feature_stats": feature_stats(X_tr),
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "training_wall_seconds": time.time() - t_start,
    }

    # 8. save atomically ------------------------------------------------------------------------
    for fname, obj in ((METADATA_FILE, _jsonable(meta)), (ANALYTICS_FILE, _jsonable({"analytics": analytics}))):
        tmp = out_dir / (fname + ".tmp")
        tmp.write_text(json.dumps(obj, indent=2))
    tmp_model = out_dir / (PIPELINE_FILE + ".tmp")
    joblib.dump(pipe, tmp_model)
    os.replace(tmp_model, out_dir / PIPELINE_FILE)
    os.replace(out_dir / (METADATA_FILE + ".tmp"), out_dir / METADATA_FILE)
    os.replace(out_dir / (ANALYTICS_FILE + ".tmp"), out_dir / ANALYTICS_FILE)
    log(f"Saved pipeline + metadata to {out_dir} in {time.time() - t_start:.0f}s")
    return meta


def main():
    from config import Config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(Config.DATA_PATH))
    ap.add_argument("--out-dir", default=str(Config.MODEL_DIR))
    ap.add_argument("--seed", type=int, default=Config.RANDOM_SEED)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--cost-fn", type=float, default=Config.COST_FALSE_NEGATIVE)
    ap.add_argument("--cost-fp", type=float, default=Config.COST_FALSE_POSITIVE)
    ap.add_argument("--quick", action="store_true", help="smaller ensembles, for smoke tests")
    ap.add_argument("--no-svm", action="store_true", help="skip the (slow) SVM")
    a = ap.parse_args()
    try:
        run_training(a.data, a.out_dir, seed=a.seed, cv_folds=a.cv_folds, cost_fn=a.cost_fn, cost_fp=a.cost_fp,
                     quick=a.quick, include_svm=not a.no_svm)
    except Exception as exc:
        from ml.preprocessing import DatasetError
        if isinstance(exc, DatasetError):
            print(f"ERROR: {exc}", file=sys.stderr); sys.exit(2)
        raise


if __name__ == "__main__":
    main()
