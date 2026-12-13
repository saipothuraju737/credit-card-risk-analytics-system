"""Database access through SQLAlchemy (SQLite by default, PostgreSQL when DATABASE_URL is set).
Stores prediction METADATA, never raw feature values."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from sqlalchemy import (CheckConstraint, Column, Float, Index, Integer, MetaData, String, Table, create_engine,
                        delete, func, insert, select)

metadata = MetaData()

predictions = Table(
    "predictions", metadata,
    Column("prediction_id", String(32), primary_key=True),
    Column("created_at", String(40), nullable=False),
    Column("source", String(10), nullable=False),
    Column("batch_id", String(32)),
    Column("model_version", String(64), nullable=False),
    Column("predicted_class", Integer, nullable=False),
    Column("probability", Float(53), nullable=False),
    Column("risk_category", String(10), nullable=False),
    CheckConstraint("source IN ('single', 'batch')"),
    CheckConstraint("predicted_class IN (0, 1)"),
    CheckConstraint("probability >= 0 AND probability <= 1"),
    CheckConstraint("risk_category IN ('Low', 'Medium', 'High')"),
    Index("idx_pred_created", "created_at"),
    Index("idx_pred_risk", "risk_category"),
)

model_metadata = Table(
    "model_metadata", metadata,
    Column("model_version", String(64), primary_key=True),
    Column("model_name", String(80), nullable=False),
    Column("trained_at", String(40), nullable=False),
    Column("threshold", Float(53), nullable=False),
    Column("roc_auc", Float(53)),
    Column("recall", Float(53)),
    Column("precision", Float(53)),
    Column("f1", Float(53)),
    Column("registered_at", String(40), nullable=False),
)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def database_url(target) -> str:
    """Accept a SQLite file path or a database URL (Render gives postgres:// or postgresql://)."""
    text = str(target)
    for prefix in ("postgres://", "postgresql://"):
        if text.startswith(prefix):
            return "postgresql+psycopg://" + text[len(prefix):]
    if "://" in text:
        return text
    Path(text).parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{text}"


@lru_cache(maxsize=16)
def _engine(url: str):
    return create_engine(url, pool_pre_ping=True)


def engine(target):
    return _engine(database_url(target))


def init_db(target) -> None:
    metadata.create_all(engine(target))


def register_model(target, meta: dict) -> None:
    m = meta["selected_test_metrics_at_threshold"]
    version = meta["model_version"]
    with engine(target).begin() as conn:
        conn.execute(delete(model_metadata).where(model_metadata.c.model_version == version))
        conn.execute(insert(model_metadata).values(
            model_version=version, model_name=meta["model_name"], trained_at=meta["trained_at"],
            threshold=meta["threshold"]["value"], roc_auc=m["roc_auc"], recall=m["recall"],
            precision=m["precision"], f1=m["f1"], registered_at=utcnow()))


def record_predictions(target, rows: list[dict], source: str, model_version: str, batch_id: str | None = None) -> list[str]:
    """rows: [{predicted_class, probability, risk_category}]"""
    if not rows:
        return []
    ts = utcnow()
    ids = [uuid.uuid4().hex[:12] for _ in rows]
    with engine(target).begin() as conn:
        conn.execute(insert(predictions), [
            {"prediction_id": i, "created_at": ts, "source": source, "batch_id": batch_id, "model_version": model_version,
             "predicted_class": int(r["predicted_class"]), "probability": float(r["probability"]),
             "risk_category": r["risk_category"]}
            for i, r in zip(ids, rows)])
    return ids


def query_predictions(target, page=1, per_page=20, risk=None, predicted_class=None, source=None,
                      date_from=None, date_to=None, model_version=None):
    c = predictions.c
    where = []
    if risk:
        where.append(c.risk_category == risk)
    if predicted_class in (0, 1):
        where.append(c.predicted_class == predicted_class)
    if source:
        where.append(c.source == source)
    if model_version:
        where.append(c.model_version == model_version)
    if date_from:
        where.append(c.created_at >= date_from)
    if date_to:
        where.append(c.created_at <= (date_to + "T23:59:59+00:00" if len(date_to) == 10 else date_to))
    with engine(target).connect() as conn:
        total = conn.execute(select(func.count()).select_from(predictions).where(*where)).scalar_one()
        rows = conn.execute(select(predictions).where(*where).order_by(c.created_at.desc(), c.prediction_id)
                            .limit(per_page).offset((page - 1) * per_page)).mappings().all()
        summary = conn.execute(select(c.risk_category, func.count()).where(*where).group_by(c.risk_category)).all()
    return [dict(r) for r in rows], total, {name: count for name, count in summary}


def history_counts(target) -> dict:
    c = predictions.c
    with engine(target).connect() as conn:
        n, pos = conn.execute(select(func.count(), func.coalesce(func.sum(c.predicted_class), 0)).select_from(predictions)).one()
    return {"total": n, "predicted_default": int(pos), "predicted_no_default": n - int(pos)}
