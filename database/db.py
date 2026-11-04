"""SQLite access (parameterised SQL only). Stores prediction METADATA, never raw feature values."""
from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id   TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,
    source          TEXT NOT NULL CHECK (source IN ('single', 'batch')),
    batch_id        TEXT,
    model_version   TEXT NOT NULL,
    predicted_class INTEGER NOT NULL CHECK (predicted_class IN (0, 1)),
    probability     REAL NOT NULL CHECK (probability >= 0 AND probability <= 1),
    risk_category   TEXT NOT NULL CHECK (risk_category IN ('Low', 'Medium', 'High'))
);
CREATE INDEX IF NOT EXISTS idx_pred_created ON predictions (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_pred_risk ON predictions (risk_category);
CREATE TABLE IF NOT EXISTS model_metadata (
    model_version TEXT PRIMARY KEY,
    model_name    TEXT NOT NULL,
    trained_at    TEXT NOT NULL,
    threshold     REAL NOT NULL,
    roc_auc       REAL,
    recall        REAL,
    precision     REAL,
    f1            REAL,
    registered_at TEXT NOT NULL
);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(db_path) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db(db_path) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


def register_model(db_path, meta: dict) -> None:
    m = meta["selected_test_metrics_at_threshold"]
    with connect(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO model_metadata (model_version, model_name, trained_at, threshold, roc_auc, recall, precision, f1, registered_at) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (meta["model_version"], meta["model_name"], meta["trained_at"], meta["threshold"]["value"],
             m["roc_auc"], m["recall"], m["precision"], m["f1"], utcnow()))


def record_predictions(db_path, rows: list[dict], source: str, model_version: str, batch_id: str | None = None) -> list[str]:
    """rows: [{predicted_class, probability, risk_category}]"""
    ts = utcnow()
    ids = [uuid.uuid4().hex[:12] for _ in rows]
    with connect(db_path) as conn:
        conn.executemany(
            "INSERT INTO predictions (prediction_id, created_at, source, batch_id, model_version, predicted_class, probability, risk_category) "
            "VALUES (?,?,?,?,?,?,?,?)",
            [(i, ts, source, batch_id, model_version, int(r["predicted_class"]), float(r["probability"]), r["risk_category"])
             for i, r in zip(ids, rows)])
    return ids


def query_predictions(db_path, page=1, per_page=20, risk=None, predicted_class=None, source=None,
                      date_from=None, date_to=None, model_version=None):
    where, params = [], []
    if risk:
        where.append("risk_category = ?"); params.append(risk)
    if predicted_class in (0, 1):
        where.append("predicted_class = ?"); params.append(predicted_class)
    if source:
        where.append("source = ?"); params.append(source)
    if model_version:
        where.append("model_version = ?"); params.append(model_version)
    if date_from:
        where.append("created_at >= ?"); params.append(date_from)
    if date_to:
        where.append("created_at <= ?"); params.append(date_to + "T23:59:59" if len(date_to) == 10 else date_to)
    clause = ("WHERE " + " AND ".join(where)) if where else ""
    with connect(db_path) as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM predictions {clause}", params).fetchone()[0]
        rows = conn.execute(
            f"SELECT prediction_id, created_at, source, batch_id, model_version, predicted_class, probability, risk_category "
            f"FROM predictions {clause} ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
            params + [per_page, (page - 1) * per_page]).fetchall()
        summ = conn.execute(f"SELECT risk_category, COUNT(*) c FROM predictions {clause} GROUP BY risk_category", params).fetchall()
    return [dict(r) for r in rows], total, {r["risk_category"]: r["c"] for r in summ}


def history_counts(db_path) -> dict:
    with connect(db_path) as conn:
        r = conn.execute("SELECT COUNT(*) n, COALESCE(SUM(predicted_class),0) pos FROM predictions").fetchone()
    return {"total": r["n"], "predicted_default": r["pos"], "predicted_no_default": r["n"] - r["pos"]}
