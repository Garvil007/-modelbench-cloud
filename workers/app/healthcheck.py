"""Standalone worker health check.

Run as `python -m app.healthcheck`. Exits 0 if the worker on this machine
responds to a broker-level ping, non-zero otherwise. Other workers sharing the
broker do not count, or one of them could hide that this one has died. Used by Docker
HEALTHCHECK and manual verification; makes no inference calls.
"""

import socket
import sys

from app.celery_app import celery_app


def check_worker_alive(timeout: float = 3.0) -> bool:
    name = f"celery@{socket.gethostname()}"
    replies = celery_app.control.ping(destination=[name], timeout=timeout)
    return bool(replies)


if __name__ == "__main__":
    sys.exit(0 if check_worker_alive() else 1)
