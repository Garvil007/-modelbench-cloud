"""lowercase enum labels

Revision ID: d339edc02453
Revises: 52ba8a795a58
Create Date: 2026-12-25 00:33:51.571883

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'd339edc02453'
down_revision: Union[str, None] = '52ba8a795a58'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


JOB_STATUS_LABELS = [
    "PENDING",
    "QUEUED",
    "INITIALIZING",
    "RUNNING",
    "COMPLETED",
    "FAILED",
    "CANCELLED",
]
USER_ROLE_LABELS = ["ADMIN", "MEMBER"]


def upgrade() -> None:
    for label in JOB_STATUS_LABELS:
        op.execute(f"ALTER TYPE job_status RENAME VALUE '{label}' TO '{label.lower()}'")
    for label in USER_ROLE_LABELS:
        op.execute(f"ALTER TYPE user_role RENAME VALUE '{label}' TO '{label.lower()}'")


def downgrade() -> None:
    for label in JOB_STATUS_LABELS:
        op.execute(f"ALTER TYPE job_status RENAME VALUE '{label.lower()}' TO '{label}'")
    for label in USER_ROLE_LABELS:
        op.execute(f"ALTER TYPE user_role RENAME VALUE '{label.lower()}' TO '{label}'")
