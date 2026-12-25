from celery import Celery

from app.core.config import get_settings

settings = get_settings()

celery_client = Celery(
    "modelbench_api",
    broker=settings.redis_url,
    backend=settings.redis_url,
)
celery_client.conf.update(task_serializer="json", accept_content=["json"], timezone="UTC")
