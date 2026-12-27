"""Create persistent dataset and training task tables.

Revision ID: 0001_initial
Revises:
"""
from alembic import op

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # IF NOT EXISTS allows adoption of databases initialized by Step 16-20,
    # whose bootstrap code created these tables before Alembic was introduced.
    op.execute("""
        CREATE TABLE IF NOT EXISTS nf_datasets (
            id UUID PRIMARY KEY,
            owner_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            object_name TEXT NOT NULL,
            rows_count INTEGER NOT NULL,
            size_bytes BIGINT NOT NULL,
            columns_json JSONB NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
    """)
    op.execute("""
        CREATE TABLE IF NOT EXISTS nf_tasks (
            id UUID PRIMARY KEY,
            dataset_id UUID NOT NULL REFERENCES nf_datasets(id),
            owner_id TEXT NOT NULL,
            status TEXT NOT NULL,
            current_epoch INTEGER NOT NULL DEFAULT 0,
            total_epochs INTEGER NOT NULL,
            payload JSONB NOT NULL DEFAULT '{}'::jsonb,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS ix_nf_datasets_owner_created ON nf_datasets(owner_id, created_at DESC)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_nf_tasks_owner_updated ON nf_tasks(owner_id, updated_at DESC)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_nf_tasks_status_updated ON nf_tasks(status, updated_at)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_nf_tasks_status_updated")
    op.execute("DROP INDEX IF EXISTS ix_nf_tasks_owner_updated")
    op.execute("DROP INDEX IF EXISTS ix_nf_datasets_owner_created")
    # Keep user data by default; dropping tables is intentionally not automatic.
