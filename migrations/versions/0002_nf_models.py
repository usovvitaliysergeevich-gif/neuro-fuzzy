"""Add nf_models table for persisted classical-analysis models."""
from alembic import op


revision = "0002_nf_models"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade():
    # Classical analysis models built through /api/v1/analysis/models are stored
    # as joblib artifacts in MinIO; this table keeps their metadata durable.
    op.execute("""
        CREATE TABLE IF NOT EXISTS nf_models (
            id UUID PRIMARY KEY,
            owner_id TEXT NOT NULL,
            model_type TEXT NOT NULL,
            task_type TEXT NOT NULL,
            features_json JSONB NOT NULL,
            target_column TEXT NOT NULL,
            metrics_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            object_name TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS ix_nf_models_owner_created ON nf_models(owner_id, created_at DESC)")


def downgrade():
    # Keep user data by default; drop only if explicitly required.
    pass