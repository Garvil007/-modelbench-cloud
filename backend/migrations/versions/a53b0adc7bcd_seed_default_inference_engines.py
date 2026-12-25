"""seed default inference engines

Revision ID: a53b0adc7bcd
Revises: 427ab35e8156
Create Date: 2026-12-25 15:47:04.683756

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a53b0adc7bcd'
down_revision: Union[str, None] = '427ab35e8156'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        sa.text(
            """
            INSERT INTO inference_engines
                (id, name, version, description, engine_type, model_path, endpoint_url,
                 dtype, device, timeout_seconds, max_retries, is_active, created_at, updated_at)
            VALUES
                (gen_random_uuid(), 'tiny-gpt2-cpu', NULL,
                 'Local CPU Transformers engine running a tiny GPT-2 for fast playground testing.',
                 'transformers', 'sshleifer/tiny-gpt2', NULL, 'auto', 'auto', 60, 1, true, now(), now()),
                (gen_random_uuid(), 'local-vllm', NULL,
                 'vLLM OpenAI-compatible endpoint. Point at a real running vLLM server.',
                 'vllm', NULL, 'http://localhost:8001/v1', 'auto', 'auto', 30, 2, true, now(), now()),
                (gen_random_uuid(), 'local-sglang', NULL,
                 'SGLang native-API endpoint. Point at a real running SGLang server.',
                 'sglang', NULL, 'http://localhost:30000', 'auto', 'auto', 30, 2, true, now(), now())
            ON CONFLICT (name) DO NOTHING
            """
        )
    )


def downgrade() -> None:
    op.execute(
        sa.text(
            "DELETE FROM inference_engines WHERE name IN ('tiny-gpt2-cpu', 'local-vllm', 'local-sglang')"
        )
    )
