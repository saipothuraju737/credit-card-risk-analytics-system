"""Initial tables: predictions and model_metadata."""
from alembic import op
import sqlalchemy as sa

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    existing = set(sa.inspect(op.get_bind()).get_table_names())  # older installs already have the tables
    if "predictions" not in existing:
        op.create_table(
            "predictions",
            sa.Column("prediction_id", sa.String(32), primary_key=True),
            sa.Column("created_at", sa.String(40), nullable=False),
            sa.Column("source", sa.String(10), nullable=False),
            sa.Column("batch_id", sa.String(32)),
            sa.Column("model_version", sa.String(64), nullable=False),
            sa.Column("predicted_class", sa.Integer, nullable=False),
            sa.Column("probability", sa.Float(53), nullable=False),
            sa.Column("risk_category", sa.String(10), nullable=False),
            sa.CheckConstraint("source IN ('single', 'batch')"),
            sa.CheckConstraint("predicted_class IN (0, 1)"),
            sa.CheckConstraint("probability >= 0 AND probability <= 1"),
            sa.CheckConstraint("risk_category IN ('Low', 'Medium', 'High')"),
        )
        op.create_index("idx_pred_created", "predictions", ["created_at"])
        op.create_index("idx_pred_risk", "predictions", ["risk_category"])
    if "model_metadata" not in existing:
        op.create_table(
            "model_metadata",
            sa.Column("model_version", sa.String(64), primary_key=True),
            sa.Column("model_name", sa.String(80), nullable=False),
            sa.Column("trained_at", sa.String(40), nullable=False),
            sa.Column("threshold", sa.Float(53), nullable=False),
            sa.Column("roc_auc", sa.Float(53)),
            sa.Column("recall", sa.Float(53)),
            sa.Column("precision", sa.Float(53)),
            sa.Column("f1", sa.Float(53)),
            sa.Column("registered_at", sa.String(40), nullable=False),
        )


def downgrade():
    op.drop_table("model_metadata")
    op.drop_table("predictions")
