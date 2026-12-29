import ssl

from celery import Celery

from app.core.config import get_settings

settings = get_settings()

celery_client = Celery(
    "modelbench_api",
    broker=settings.redis_url,
    backend=settings.redis_url,
)
celery_client.conf.update(task_serializer="json", accept_content=["json"], timezone="UTC")

if settings.redis_url.startswith("rediss://"):
    # Celery refuses a rediss:// URL without an explicit certificate policy.
    tls = {"ssl_cert_reqs": ssl.CERT_REQUIRED}
    celery_client.conf.update(broker_use_ssl=tls, redis_backend_use_ssl=tls)
