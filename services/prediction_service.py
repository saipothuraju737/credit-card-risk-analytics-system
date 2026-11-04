"""Loads the saved pipeline once and serves validated predictions + explanations."""
from __future__ import annotations

import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.explain import Explainer
from ml.preprocessing import FEATURES, SPEC_BY_NAME, canonicalise_columns, validate_frame
from ml.train_model import METADATA_FILE, PIPELINE_FILE
import json


class ModelUnavailable(Exception):
    pass


class PredictionService:
    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        self._lock = threading.Lock()
        self.pipeline = None
        self.meta = None
        self.explainer = None
        self._mtime = None
        self.load_error = None

    # ------------------------------------------------------------------ loading
    def _paths(self):
        return self.model_dir / PIPELINE_FILE, self.model_dir / METADATA_FILE

    def load(self) -> bool:
        pp, mp = self._paths()
        with self._lock:
            if not pp.exists() or not mp.exists():
                self.pipeline = self.meta = self.explainer = None
                self.load_error = "Model files not found. Run `python -m ml.train_model` first."
                return False
            try:
                self.pipeline = joblib.load(pp)
                self.meta = json.loads(mp.read_text())
                self._mtime = pp.stat().st_mtime
                try:
                    self.explainer = Explainer(self.pipeline)
                except Exception:  # explanations are optional; predictions still work
                    self.explainer = None
                self.load_error = None
                return True
            except Exception:
                self.pipeline = self.meta = self.explainer = None
                self.load_error = "Model files could not be loaded (they may be corrupt or from an incompatible scikit-learn version)."
                return False

    def ensure_loaded(self):
        pp, _ = self._paths()
        if self.pipeline is None or (pp.exists() and pp.stat().st_mtime != self._mtime):
            self.load()
        if self.pipeline is None:
            raise ModelUnavailable(self.load_error or "Model not available.")

    @property
    def available(self) -> bool:
        try:
            self.ensure_loaded()
            return True
        except ModelUnavailable:
            return False

    # ------------------------------------------------------------------ helpers
    @property
    def threshold(self) -> float:
        return float(self.meta["threshold"]["value"])

    def risk_category(self, p: float) -> str:
        b = self.meta["risk_bands"]
        return "High" if p >= b["high_min"] else "Medium" if p >= b["medium_min"] else "Low"

    def model_info(self) -> dict:
        m = self.meta
        return {"name": m["model_name"], "version": m["model_version"], "trained_at": m["trained_at"], "threshold": self.threshold}

    def schema(self) -> list[dict]:
        stats = (self.meta or {}).get("feature_stats", {})
        out = []
        from ml.preprocessing import FEATURE_SPECS
        for s in FEATURE_SPECS:
            d = dict(s)
            d["choices"] = {str(k): v for k, v in s["choices"].items()} if s["choices"] else None
            d.update(stats.get(s["name"], {}))
            out.append(d)
        return out

    # ------------------------------------------------------------------ prediction
    def predict_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        """X must already be validated numeric data with FEATURES columns."""
        self.ensure_loaded()
        p = self.pipeline.predict_proba(X[FEATURES])[:, 1]
        cls = (p >= self.threshold).astype(int)
        return pd.DataFrame({"predicted_class": cls, "probability": p,
                             "risk_category": [self.risk_category(v) for v in p]}, index=X.index)

    def predict_one(self, payload: dict, explain: bool = True):
        """Returns (result, errors). errors is {field: message}."""
        self.ensure_loaded()
        if not isinstance(payload, dict):
            return None, {"_": "Request body must be a JSON object of feature values."}
        unknown_target = {k: v for k, v in payload.items()}
        df = canonicalise_columns(pd.DataFrame([unknown_target]))
        errs = {}
        for f in FEATURES:
            if f not in df.columns:
                errs[f] = "required field is missing"
        if errs:
            return None, errs
        clean, row_errors = validate_frame(df[FEATURES])
        if row_errors:
            return None, {e["field"]: e["message"] for e in row_errors}
        res = self.predict_frame(clean).iloc[0]
        out = {"predicted_class": int(res.predicted_class),
               "predicted_label": "Predicted to default next month" if res.predicted_class else "Predicted not to default next month",
               "probability": float(res.probability), "risk_category": res.risk_category,
               "threshold": self.threshold, "model": self.model_info()}
        if explain:
            out["explanation"] = self.explain_frame(clean)
        return out, {}

    def explain_frame(self, clean: pd.DataFrame, top_n: int = 8):
        if self.explainer is None:
            return {"available": False, "reason": "Explanations are not available for the loaded model."}
        try:
            contrib = self.explainer.contributions(clean.iloc[[0]]).iloc[0]
        except Exception:
            return {"available": False, "reason": "Explanation could not be computed for this input."}
        order = contrib.abs().sort_values(ascending=False).head(top_n).index
        items = []
        for f in order:
            raw = clean.iloc[0][f]
            spec = SPEC_BY_NAME[f]
            shown = spec["choices"].get(int(raw), raw) if spec["choices"] else raw
            v = float(contrib[f])
            items.append({"feature": f, "label": spec["label"], "value": float(raw) if not isinstance(shown, str) else shown,
                          "contribution": v, "direction": "raises estimated risk" if v > 0 else "lowers estimated risk"})
        return {"available": True, "method": self.explainer.method, "units": self.explainer.units, "top_features": items,
                "limitations": "Contributions describe how the model used each input for THIS estimate. They show statistical association learned from historical data, not causes of default."}

    # ------------------------------------------------------------------ batch
    def predict_batch(self, df_raw: pd.DataFrame, max_rows: int):
        """Returns dict with results (valid rows), errors (invalid rows) and summary."""
        self.ensure_loaded()
        df = canonicalise_columns(df_raw)
        # never use a target column present in an upload
        target_present = "default.payment.next.month" in df.columns
        missing = [f for f in FEATURES if f not in df.columns]
        if missing:
            return {"missing_columns": missing}
        if len(df) == 0:
            return {"empty": True}
        if len(df) > max_rows:
            return {"too_many_rows": len(df)}
        id_series = df["ID"].astype(str).reset_index(drop=True) if "ID" in df.columns else None
        clean, errors = validate_frame(df[FEATURES].reset_index(drop=True))
        bad_rows = {e["row"] for e in errors}
        valid_mask = np.array([i + 1 not in bad_rows for i in range(len(clean))])
        res = self.predict_frame(clean[valid_mask]) if valid_mask.any() else pd.DataFrame(columns=["predicted_class", "probability", "risk_category"])
        res = res.copy()
        res.insert(0, "row_number", res.index + 1)
        if id_series is not None:
            res.insert(1, "ID", id_series[res.index].values)
        return {"results": res, "errors": errors, "invalid_rows": len(bad_rows), "target_column_ignored": target_present,
                "n_rows": len(clean)}
