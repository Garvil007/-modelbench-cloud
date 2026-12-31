"""add the llama.cpp engine type, for GGUF models

Revision ID: c9d0e1f2a3b4
Revises: b8c9d0e1f2a3

"""

import sqlalchemy as sa
from alembic import op

revision = "c9d0e1f2a3b4"
down_revision = "b8c9d0e1f2a3"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TYPE engine_type ADD VALUE IF NOT EXISTS 'llamacpp'")


def downgrade() -> None:
    uses = op.get_bind().scalar(
        sa.text("SELECT count(*) FROM inference_engines WHERE engine_type::text = 'llamacpp'")
    )
    if uses:
        # Their runs belong to them, so removing them here would destroy results.
        raise RuntimeError(f"{uses} llama.cpp engine(s) exist; the older version can't show them")
    # PostgreSQL cannot remove a value from a type.
    op.execute("ALTER TYPE engine_type RENAME TO engine_type_with_llamacpp")
    op.execute("CREATE TYPE engine_type AS ENUM ('transformers', 'vllm', 'sglang')")
    op.execute(
        "ALTER TABLE inference_engines ALTER COLUMN engine_type TYPE engine_type "
        "USING engine_type::text::engine_type"
    )
    op.execute("DROP TYPE engine_type_with_llamacpp")
