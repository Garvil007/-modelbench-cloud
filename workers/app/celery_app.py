from celery import Celery

from app.core.config import get_worker_settings

settings = get_worker_settings()

celery_app = Celery(
    "modelbench_worker",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=[
        "app.tasks.health",
        "app.tasks.benchmarks",
        "app.tasks.inference",
        "app.tasks.load_tests",
        "app.tasks.quantization",
        "app.tasks.evaluations",
        "app.tasks.monitoring",
    ],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    beat_schedule={
        "sample-gpu-resources": {
            "task": "monitoring.sample",
            "schedule": settings.gpu_monitor_interval_seconds,
        },
    },
)
