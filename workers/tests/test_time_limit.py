import signal
import time

import pytest

from app.evaluation.metrics import check_structure

needs_signals = pytest.mark.skipif(
    not hasattr(signal, "setitimer"), reason="Windows has no timer signals"
)


@needs_signals
def test_a_pattern_that_never_ends_is_stopped() -> None:
    """Anyone who may upload a dataset could otherwise block a worker forever."""
    schema = {"type": "string", "pattern": "^(a+)+$"}
    started = time.monotonic()

    valid, error = check_structure(
        '"' + "a" * 40 + '!"', {"expected_format": "json", "json_schema": schema}
    )

    assert valid is None
    assert error is not None and "too long" in error
    assert time.monotonic() - started < 15


@needs_signals
def test_the_timer_is_off_after_a_check() -> None:
    schema = {"type": "string", "pattern": "^a+$"}

    result = check_structure('"aaa"', {"expected_format": "json", "json_schema": schema})

    assert result == (True, None)
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
