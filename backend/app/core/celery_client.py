import ssl

from celery import Celery

from app.core.config import get_settings

settings = get_settings()

celery_client = Celery(
    "modelbench_api",
    broker=settings.redis_url,
    backend=settings.redis_url,
)
# Someone is waiting for the answer. The defaults keep trying to reach a queue
# that is down for most of a minute.
QUICK_RETRY = {"max_retries": 1, "interval_start": 0, "interval_step": 0.2, "interval_max": 0.2}
CONNECT_TIMEOUT_SECONDS = 3

celery_client.conf.update(
    task_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    task_publish_retry_policy=QUICK_RETRY,
    broker_transport_options={"socket_connect_timeout": CONNECT_TIMEOUT_SECONDS},
    redis_socket_connect_timeout=CONNECT_TIMEOUT_SECONDS,
    result_backend_transport_options={"retry_policy": QUICK_RETRY},
)

if settings.redis_url.startswith("rediss://"):
    # Celery refuses a rediss:// URL without an explicit certificate policy.
    tls = {"ssl_cert_reqs": ssl.CERT_REQUIRED}
    celery_client.conf.update(broker_use_ssl=tls, redis_backend_use_ssl=tls)
