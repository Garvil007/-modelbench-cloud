"""Standalone worker health check.

Run as `python -m app.healthcheck`. Exits 0 if at least one live worker
responds to a broker-level ping, non-zero otherwise. Used by Docker
HEALTHCHECK and manual verification; makes no inference calls.
"""

import sys

from app.celery_app import celery_app


def check_worker_alive(timeout: float = 3.0) -> bool:
    replies = celery_app.control.ping(timeout=timeout)
    return bool(replies)


if __name__ == "__main__":
    sys.exit(0 if check_worker_alive() else 1)
