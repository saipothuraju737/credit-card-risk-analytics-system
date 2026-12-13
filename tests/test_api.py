import io
import pandas as pd
import pytest
from ml.preprocessing import FEATURES, TARGET


def test_health_and_pages(client):
    d = client.get("/api/health").get_json()["data"]
    assert d["model_available"] is True and d["database_ok"] is True
    for path in ["/", "/dashboard", "/predict", "/batch", "/models", "/explainability", "/history", "/about"]:
        assert client.get(path).status_code == 200, path
    assert client.get("/nope").status_code == 404
    assert client.get("/api/nope").get_json()["status"] == "error"


def test_metrics_models_importance_schema(client):
    m = client.get("/api/metrics").get_json()["data"]
    assert m["dataset"]["records"] > 0 and abs(m["dataset"]["default_rate"] + m["dataset"]["non_default_rate"] - 1) < 1e-9
    mo = client.get("/api/models").get_json()["data"]
    assert mo["selected"]["name"] and len(mo["models"]) >= 4
    assert client.get("/api/feature-importance").get_json()["data"]["shap_mean_abs"]
    sc = client.get("/api/schema").get_json()["data"]["features"]
    assert [f["name"] for f in sc] == FEATURES


def test_predict_success_and_history(client, valid_payload):
    r = client.post("/api/predict", json=valid_payload)
    assert r.status_code == 200
    d = r.get_json()["data"]
    assert d["prediction_id"] and d["model"]["version"] and "disclaimer" in d
    h = client.get("/api/predictions").get_json()["data"]
    assert h["total"] == 1 and h["items"][0]["prediction_id"] == d["prediction_id"]
    # no feature values are stored
    assert set(h["items"][0]) == {"prediction_id", "created_at", "source", "batch_id", "model_version", "predicted_class", "probability", "risk_category"}


def test_predict_validation_errors(client, valid_payload):
    assert client.post("/api/predict", data="not json", content_type="text/plain").status_code == 400
    bad = dict(valid_payload, AGE=5, SEX=9)
    r = client.post("/api/predict", json=bad)
    body = r.get_json()
    assert r.status_code == 422 and {"AGE", "SEX"} <= set(body["error"]["details"])
    missing = {k: v for k, v in valid_payload.items() if k != "LIMIT_BAL"}
    assert "LIMIT_BAL" in client.post("/api/predict", json=missing).get_json()["error"]["details"]
    assert client.get("/api/predictions").get_json()["data"]["total"] == 0  # failed requests are not logged


def test_explain_does_not_log(client, valid_payload):
    assert client.post("/api/explain", json=valid_payload).status_code == 200
    assert client.get("/api/predictions").get_json()["data"]["total"] == 0


def _csv(df):
    return (io.BytesIO(df.to_csv(index=False).encode()), "customers.csv")


def test_batch_success_download_and_target_ignored(client, sample_rows):
    df = sample_rows[["ID"] + FEATURES].copy() if "ID" in sample_rows else sample_rows[FEATURES].copy()
    df[TARGET] = 1
    r = client.post("/api/predict/batch", data={"file": _csv(df)}, content_type="multipart/form-data")
    d = r.get_json()["data"]
    assert r.status_code == 200 and d["summary"]["rows_predicted"] == 20 and d["summary"]["target_column_ignored"] is True
    df0 = df.copy(); df0[TARGET] = 0
    d0 = client.post("/api/predict/batch", data={"file": _csv(df0)}, content_type="multipart/form-data").get_json()["data"]
    assert [x["probability"] for x in d["results"]] == pytest.approx([x["probability"] for x in d0["results"]])
    r = client.post("/api/predict/batch?format=csv", data={"file": _csv(df)}, content_type="multipart/form-data")
    assert r.mimetype == "text/csv" and "attachment" in r.headers["Content-Disposition"]
    out = pd.read_csv(io.StringIO(r.get_data(as_text=True)))
    assert len(out) == 20 and {"predicted_class", "probability", "risk_category"} <= set(out.columns)
    assert client.get("/api/predictions?source=batch").get_json()["data"]["total"] == 60  # three batch uploads x 20 rows


def test_batch_reports_invalid_rows(client, sample_rows):
    df = sample_rows[FEATURES].astype(object).copy()
    df.loc[0, "AGE"] = ""; df.loc[1, "LIMIT_BAL"] = "x"
    d = client.post("/api/predict/batch", data={"file": _csv(df)}, content_type="multipart/form-data").get_json()["data"]
    assert d["summary"]["rows_rejected"] == 2 and d["summary"]["rows_predicted"] == 18
    assert {(e["row"], e["field"]) for e in d["errors"]} == {(1, "AGE"), (2, "LIMIT_BAL")}


def test_batch_error_cases(client, sample_rows):
    post = lambda **k: client.post("/api/predict/batch", content_type="multipart/form-data", **k)
    assert post(data={}).status_code == 400
    assert post(data={"file": (io.BytesIO(b"a,b\n1,2"), "x.txt")}).status_code == 415
    r = post(data={"file": _csv(sample_rows[FEATURES].drop(columns=["AGE", "PAY_6"]))})
    assert r.status_code == 422 and set(r.get_json()["error"]["details"]["missing_columns"]) == {"AGE", "PAY_6"}
    assert post(data={"file": (io.BytesIO(b""), "e.csv")}).status_code == 400
    assert post(data={"file": (io.BytesIO(",".join(FEATURES).encode() + b"\n"), "h.csv")}).status_code == 400


def test_history_filters_and_pagination(client, valid_payload):
    for _ in range(3):
        client.post("/api/predict", json=valid_payload)
    d = client.get("/api/predictions?per_page=2&page=2").get_json()["data"]
    assert d["total"] == 3 and len(d["items"]) == 1 and d["pages"] == 2
    assert client.get("/api/predictions?risk=Banana").status_code == 400
    assert client.get("/api/predictions?source=single").get_json()["data"]["total"] == 3
    assert client.get("/api/predictions?source=batch").get_json()["data"]["total"] == 0


def test_sql_injection_in_filter_is_harmless(client):
    r = client.get("/api/predictions?date_from=' OR 1=1; DROP TABLE predictions;--")
    assert r.status_code == 200 and client.get("/api/predictions").status_code == 200


def test_missing_model_handled_gracefully(app_no_model):
    c = app_no_model.test_client()
    h = c.get("/api/health").get_json()["data"]
    assert h["model_available"] is False and h["message"]
    r = c.post("/api/predict", json={})
    assert r.status_code == 503 and "Traceback" not in r.get_data(as_text=True)
    assert c.get("/api/metrics").status_code == 503
    assert c.get("/predict").status_code == 200


def test_train_endpoint_protected(client, app):
    assert client.post("/api/train").status_code == 403  # disabled: no token configured
    app.config["ADMIN_TOKEN"] = "secret-token"
    assert client.post("/api/train").status_code == 401
    assert client.post("/api/train", headers={"X-Admin-Token": "wrong"}).status_code == 401


def test_upload_too_large(client, app):
    app.config["MAX_CONTENT_LENGTH"] = 1000
    r = client.post("/api/predict/batch", data={"file": (io.BytesIO(b"x" * 5000), "big.csv")}, content_type="multipart/form-data")
    assert r.status_code == 413 and r.get_json()["status"] == "error"
