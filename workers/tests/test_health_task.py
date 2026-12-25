from app.tasks.health import ping


def test_ping_task_runs_synchronously_and_returns_pong() -> None:
    # .run() executes the task body directly, no broker needed for this test
    assert ping.run() == "pong"
