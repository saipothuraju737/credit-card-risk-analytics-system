import json
import joblib
import numpy as np
import pytest

from ml.preprocessing import FEATURES
from ml.train_model import METADATA_FILE, PIPELINE_FILE
from services.prediction_service import ModelUnavailable, PredictionService


def test_training_artifacts_exist_and_metrics_are_real(model_dir):
    meta = json.loads((model_dir / METADATA_FILE).read_text())
    assert (model_dir / PIPELINE_FILE).exists()
    assert {"Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"} <= {m["name"] for m in meta["models"]}
    for m in meta["models"]:
        t = m["test_at_default_cutoff"]
        assert 0 <= t["roc_auc"] <= 1 and sum(t["confusion_matrix"].values()) == meta["split"]["n_test"]
    assert meta["model_name"] in {m["name"] for m in meta["models"]} and "balanced" not in meta["model_name"]


def test_saved_pipeline_reloads_and_predicts(model_dir, sample_rows):
    pipe = joblib.load(model_dir / PIPELINE_FILE)
    p = pipe.predict_proba(sample_rows[FEATURES])[:, 1]
    assert p.shape == (20,) and ((p >= 0) & (p <= 1)).all()


def test_service_prediction_and_explanation(model_dir, valid_payload):
    s = PredictionService(model_dir)
    res, errs = s.predict_one(valid_payload)
    assert not errs and res["risk_category"] in ("Low", "Medium", "High") and 0 <= res["probability"] <= 1
    assert res["predicted_class"] == int(res["probability"] >= res["threshold"])
    assert res["explanation"]["available"] and len(res["explanation"]["top_features"]) > 0


def test_missing_required_feature_rejected(model_dir, valid_payload):
    s = PredictionService(model_dir)
    valid_payload.pop("AGE")
    res, errs = s.predict_one(valid_payload)
    assert res is None and "AGE" in errs


def test_target_in_payload_is_ignored(model_dir, valid_payload):
    s = PredictionService(model_dir)
    a, _ = s.predict_one(dict(valid_payload, **{"default.payment.next.month": 1}), explain=False)
    b, _ = s.predict_one(dict(valid_payload, **{"default.payment.next.month": 0}), explain=False)
    assert a["probability"] == pytest.approx(b["probability"])  # parallel trees differ in the last digit


def test_missing_model_is_graceful(tmp_path):
    s = PredictionService(tmp_path / "nothing")
    assert s.available is False
    with pytest.raises(ModelUnavailable):
        s.predict_one({})
