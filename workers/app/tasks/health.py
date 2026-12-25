from app.celery_app import celery_app


@celery_app.task(name="health.ping")
def ping() -> str:
    """Trivial task used to confirm a worker can accept and execute jobs."""
    return "pong"
