import logging
import sys

from app.core.config import get_settings


def configure_logging() -> None:
    """Configure root logging once at app startup."""
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stdout,
    )
