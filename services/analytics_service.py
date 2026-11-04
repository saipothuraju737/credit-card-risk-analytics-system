"""Serves dataset statistics and saved model-evaluation results (read from files written by training)."""
from __future__ import annotations

import json
from pathlib import Path

from ml.train_model import ANALYTICS_FILE, METADATA_FILE


class AnalyticsService:
    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        self._cache: dict = {}

    def _load(self, fname):
        p = self.model_dir / fname
        if not p.exists():
            return None
        mtime = p.stat().st_mtime
        hit = self._cache.get(fname)
        if hit and hit[0] == mtime:
            return hit[1]
        data = json.loads(p.read_text())
        self._cache[fname] = (mtime, data)
        return data

    def metadata(self):
        return self._load(METADATA_FILE)

    def dataset_analytics(self):
        d = self._load(ANALYTICS_FILE)
        return d["analytics"] if d else None

    def models_summary(self):
        meta = self.metadata()
        if not meta:
            return None
        rows = []
        for m in meta["models"]:
            t = m["test_at_default_cutoff"]
            rows.append({"name": m["name"], "note": m["note"], "supports_probability": m["supports_probability"],
                         "selected": m["name"] == meta["model_name"], "cv_roc_auc": m["cv"]["roc_auc"], "cv_f1": m["cv"]["f1"],
                         "train_seconds": m["train_seconds"], "inference_ms_per_row": m["inference_ms_per_row"],
                         "cv_folds": m["cv_folds"], "decision_cutoff": m["decision_cutoff"],
                         **{k: t[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision",
                                              "confusion_matrix", "specificity", "roc_curve", "pr_curve")},
                         "brier_score": t.get("brier_score")})
        return rows
