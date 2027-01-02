from fastapi import APIRouter, Depends

from app.api.deps import limit_requests
from app.api.v1 import (
    analytics,
    auth,
    benchmarks,
    engines,
    evaluation_datasets,
    evaluations,
    gpu,
    health,
    huggingface,
    inference,
    load_tests,
    models,
    quantization,
    reports,
    speculative,
)

# Signing in is required by default. Only the routers named at the end are public.
protected_router = APIRouter(dependencies=[Depends(limit_requests)])
protected_router.include_router(analytics.router)
protected_router.include_router(models.router)
protected_router.include_router(benchmarks.router)
protected_router.include_router(gpu.router)
protected_router.include_router(huggingface.router)
protected_router.include_router(engines.router)
protected_router.include_router(inference.router)
protected_router.include_router(load_tests.router)
protected_router.include_router(quantization.router)
protected_router.include_router(speculative.router)
protected_router.include_router(evaluation_datasets.router)
protected_router.include_router(evaluations.router)
protected_router.include_router(reports.router)

api_v1_router = APIRouter()
api_v1_router.include_router(health.router)
api_v1_router.include_router(auth.router)
api_v1_router.include_router(protected_router)
