from fastapi import APIRouter

from app.api.v1 import (
    benchmarks,
    engines,
    gpu,
    health,
    huggingface,
    inference,
    load_tests,
    models,
    quantization,
)

api_v1_router = APIRouter()
api_v1_router.include_router(health.router)
api_v1_router.include_router(models.router)
api_v1_router.include_router(benchmarks.router)
api_v1_router.include_router(gpu.router)
api_v1_router.include_router(huggingface.router)
api_v1_router.include_router(engines.router)
api_v1_router.include_router(inference.router)
api_v1_router.include_router(load_tests.router)
api_v1_router.include_router(quantization.router)
