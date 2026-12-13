"""REST API blueprint. All responses: {"status": "ok", "data": ...} or {"status": "error", "error": {...}}."""
from __future__ import annotations

import hmac
import io
import uuid

import numpy as np
import pandas as pd
from flask import Blueprint, Response, current_app, jsonify, request

from database import db
from security import login_required, rate_limit
from ml.preprocessing import FEATURES
from services.prediction_service import ModelUnavailable

bp = Blueprint("api", __name__, url_prefix="/api")


def ok(data, status=200):
    return jsonify({"status": "ok", "data": data}), status


def err(code, message, http=400, details=None):
    body = {"status": "error", "error": {"code": code, "message": message}}
    if details is not None:
        body["error"]["details"] = details
    return jsonify(body), http


def svc():
    return current_app.extensions["prediction_service"]


def ana():
    return current_app.extensions["analytics_service"]


def _db_path():
    return current_app.config["DATABASE"]


@bp.errorhandler(ModelUnavailable)
def _no_model(e):
    return err("model_unavailable", "No trained model is available yet. Run `python -m ml.train_model` and reload.", 503)


# ----------------------------------------------------------------------------- read-only
@bp.get("/health")
def health():
    try:
        db.history_counts(_db_path()); db_ok = True
    except Exception:
        db_ok = False
    available = svc().available
    return ok({"app": "up", "model_available": available, "database_ok": db_ok,
               "model": svc().model_info() if available else None,
               "message": None if available else svc().load_error})


@bp.get("/schema")
def schema():
    svc().ensure_loaded()
    return ok({"features": svc().schema(), "model": svc().model_info()})


@bp.get("/metrics")
def metrics():
    a, meta = ana().dataset_analytics(), ana().metadata()
    if not meta or not a:
        return err("model_unavailable", "No training results found. Run `python -m ml.train_model` first.", 503)
    sel = meta["selected_test_metrics_at_threshold"]
    keep = ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "brier_score", "specificity", "confusion_matrix", "class_report")
    return ok({
        "dataset": {"records": a["records"], "defaults": a["defaults"], "non_defaults": a["non_defaults"],
                    "default_rate": a["default_rate"], "non_default_rate": a["non_default_rate"],
                    "source": "Historical labels from the UCI/Kaggle credit-card dataset (actual outcomes)."},
        "model": {"name": meta["model_name"], "version": meta["model_version"], "trained_at": meta["trained_at"],
                  "threshold": meta["threshold"]["value"], "selection_reason": meta["selection_reason"],
                  "test_metrics_at_threshold": {k: sel[k] for k in keep if k in sel}},
        "test_predictions": meta["test_prediction_summary"],
        "history": db.history_counts(_db_path()),
        "split": meta["split"],
        "analytics": {k: a[k] for k in a if k not in ("records", "defaults", "non_defaults", "default_rate", "non_default_rate")},
    })


@bp.get("/models")
def models():
    meta = ana().metadata()
    if not meta:
        return err("model_unavailable", "No training results found. Run `python -m ml.train_model` first.", 503)
    return ok({
        "selected": {"name": meta["model_name"], "version": meta["model_version"], "reason": meta["selection_reason"],
                     "criterion": meta["selection_criterion"], "trained_at": meta["trained_at"]},
        "threshold": meta["threshold"], "risk_bands": meta["risk_bands"], "split": meta["split"],
        "models": ana().models_summary(), "selected_metrics_at_threshold": meta["selected_test_metrics_at_threshold"],
        "calibration": meta["calibration"], "dataset": {k: meta["dataset"][k] for k in ("source_file", "sha256", "quality")},
        "environment": meta["environment"],
    })


@bp.get("/feature-importance")
def feature_importance():
    meta = ana().metadata()
    if not meta:
        return err("model_unavailable", "No training results found. Run `python -m ml.train_model` first.", 503)
    fi = meta["feature_importance"]
    labels = {s["name"]: s["label"] for s in svc().schema()} if svc().available else {}
    return ok({"model": meta["model_name"], **fi, "labels": labels,
               "limitations": ["Importance reflects what the fitted model relies on, not causal effects.",
                               "Correlated inputs (e.g. consecutive months' bills) share importance, so single values can understate a group's role.",
                               "Computed on a held-out sample from a historical Taiwanese dataset."]})


# ----------------------------------------------------------------------------- predictions
@bp.post("/predict")
@rate_limit("predict", 60, 60)
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        return err("invalid_json", "Send a JSON object with the feature values (Content-Type: application/json).", 400)
    result, errors = svc().predict_one(payload, explain=True)
    if errors:
        return err("validation_error", "Some inputs are missing or invalid.", 422, errors)
    pid = db.record_predictions(_db_path(), [result], "single", result["model"]["version"])[0]
    result["prediction_id"] = pid
    result["disclaimer"] = ("Model estimate from a historical dataset, not a guarantee. Human review is required before any customer action.")
    return ok(result)


@bp.post("/explain")
@rate_limit("explain", 60, 60)
def explain():
    """Same as /predict but is NOT written to prediction history (used by the Explainability page)."""
    payload = request.get_json(silent=True)
    if payload is None:
        return err("invalid_json", "Send a JSON object with the feature values.", 400)
    result, errors = svc().predict_one(payload, explain=True)
    if errors:
        return err("validation_error", "Some inputs are missing or invalid.", 422, errors)
    return ok(result)


def _read_csv(file_storage) -> pd.DataFrame:
    raw = file_storage.read()
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.StringIO(raw.decode(enc)), dtype=str, skipinitialspace=True)
        except UnicodeDecodeError:
            continue
    raise ValueError("encoding")


def _csv_safe(v):
    s = str(v)
    return "'" + s if s[:1] in ("=", "+", "-", "@", "\t", "\r") else s


@bp.post("/predict/batch")
@rate_limit("batch", 10, 60)
@login_required
def predict_batch():
    f = request.files.get("file")
    if f is None or not f.filename:
        return err("no_file", "Upload a CSV file in the 'file' form field.", 400)
    if not f.filename.lower().endswith(".csv"):
        return err("bad_file_type", "Only .csv files are accepted.", 415)
    try:
        df = _read_csv(f)
    except pd.errors.EmptyDataError:
        return err("empty_file", "The CSV file is empty.", 400)
    except Exception:
        return err("unreadable_csv", "The file could not be read as a CSV (check delimiter, encoding and quoting).", 400)
    out = svc().predict_batch(df, current_app.config["MAX_BATCH_ROWS"])
    if "missing_columns" in out:
        return err("missing_columns", "The CSV is missing required columns.", 422,
                   {"missing_columns": out["missing_columns"], "required_columns": FEATURES})
    if out.get("empty"):
        return err("empty_file", "The CSV has a header but no data rows.", 400)
    if "too_many_rows" in out:
        return err("too_many_rows", f"Too many rows ({out['too_many_rows']}). Limit is {current_app.config['MAX_BATCH_ROWS']}.", 413)
    res: pd.DataFrame = out["results"]
    if res.empty:
        return err("no_valid_rows", "Every row failed validation, so no predictions were made.", 422,
                   {"errors": out["errors"][:100], "total_errors": len(out["errors"])})
    version = svc().model_info()["version"]
    batch_id = uuid.uuid4().hex[:10]
    db.record_predictions(_db_path(), res[["predicted_class", "probability", "risk_category"]].to_dict("records"),
                          "batch", version, batch_id)
    res = res.copy()
    res["probability"] = res["probability"].round(4)
    if "ID" in res.columns:
        res["ID"] = res["ID"].map(_csv_safe)
    if request.args.get("format") == "csv":
        csv = res.to_csv(index=False)
        return Response(csv, mimetype="text/csv", headers={"Content-Disposition": f'attachment; filename="predictions_{batch_id}.csv"'})
    p = res["probability"].to_numpy()
    summary = {
        "rows_in_file": out["n_rows"], "rows_predicted": int(len(res)), "rows_rejected": out["invalid_rows"],
        "predicted_default": int(res["predicted_class"].sum()), "predicted_no_default": int((res["predicted_class"] == 0).sum()),
        "risk_counts": {k: int((res["risk_category"] == k).sum()) for k in ("Low", "Medium", "High")},
        "mean_probability": float(p.mean()), "probability_histogram": np.histogram(p, bins=np.linspace(0, 1, 11))[0].tolist(),
        "target_column_ignored": out["target_column_ignored"], "batch_id": batch_id,
    }
    return ok({"summary": summary, "model": svc().model_info(), "errors": out["errors"][:200], "total_errors": len(out["errors"]),
               "results": res.to_dict("records"),
               "notes": ["Rows with missing or invalid values are rejected, not imputed.",
                         "Uploaded records are not stored; only prediction metadata (class, probability, risk band) is logged.",
                         "Model estimates only - human review is required before any customer action."]})


@bp.get("/predictions")
@login_required
def predictions():
    def _int(name, default, lo, hi):
        try:
            return max(lo, min(hi, int(request.args.get(name, default))))
        except ValueError:
            return default
    page, per_page = _int("page", 1, 1, 10**6), _int("per_page", 20, 1, 100)
    risk = request.args.get("risk")
    if risk and risk not in ("Low", "Medium", "High"):
        return err("bad_filter", "risk must be Low, Medium or High.", 400)
    pc = request.args.get("predicted_class")
    if pc not in (None, "", "0", "1"):
        return err("bad_filter", "predicted_class must be 0 or 1.", 400)
    src = request.args.get("source")
    if src and src not in ("single", "batch"):
        return err("bad_filter", "source must be single or batch.", 400)
    rows, total, risk_counts = db.query_predictions(
        _db_path(), page, per_page, risk or None, int(pc) if pc in ("0", "1") else None, src or None,
        request.args.get("date_from") or None, request.args.get("date_to") or None, request.args.get("model_version") or None)
    return ok({"items": rows, "page": page, "per_page": per_page, "total": total,
               "pages": max(1, -(-total // per_page)), "risk_counts": risk_counts})


# ----------------------------------------------------------------------------- retraining (optional, protected)
def _authorised() -> bool:
    token = current_app.config.get("ADMIN_TOKEN", "")
    given = request.headers.get("X-Admin-Token", "")
    return bool(token) and hmac.compare_digest(token.encode(), given.encode())


@bp.post("/train")
def train():
    if not current_app.config.get("ADMIN_TOKEN"):
        return err("training_disabled", "Retraining is disabled. Set ADMIN_TOKEN on the server to enable it.", 403)
    if not _authorised():
        return err("unauthorized", "Missing or invalid admin token.", 401)
    if not current_app.config["DATA_PATH"].exists():
        return err("dataset_missing", "The training dataset file is not on the server (see data/README.md).", 409)
    started = current_app.extensions["training_service"].start()
    if not started:
        return err("already_running", "A training job is already running.", 409)
    return ok({"message": "Training started. Poll /api/train/status."}, 202)


@bp.get("/train/status")
def train_status():
    return ok(current_app.extensions["training_service"].status())
