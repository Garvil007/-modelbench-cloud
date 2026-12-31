"""Stops a check that would otherwise never end."""

import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from types import FrameType


class CheckTimeoutError(Exception):
    pass


@contextmanager
def time_limit(seconds: float) -> Iterator[None]:
    """A regular expression from a dataset can take longer than the age of the
    universe on the right text, and Python cannot stop a thread. A signal does
    interrupt it. Signals only work on Linux and macOS and in the main thread,
    which is where a Celery process runs its task; elsewhere there is no limit."""
    if not hasattr(signal, "setitimer") or threading.current_thread() is not (
        threading.main_thread()
    ):
        yield
        return

    def stop(_signal: int, _frame: FrameType | None) -> None:
        raise CheckTimeoutError

    previous = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
