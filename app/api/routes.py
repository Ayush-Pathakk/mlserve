"""HTTP endpoints. Handlers are sync so CPU work runs in the thread pool."""

from dataclasses import asdict

from fastapi import APIRouter, HTTPException, Request, Response

from app.api import schemas
from app.models.registry import ModelRegistry, UnknownVersionError
from app.services import inference_service
from app.services.model_service import ModelLoadError

router = APIRouter()


def _registry(request: Request) -> ModelRegistry:
    return request.app.state.registry


def _health(registry: ModelRegistry) -> schemas.HealthResponse:
    active = registry.active
    return schemas.HealthResponse(
        status="ok" if active else "degraded",
        ready=active is not None,
        active_model=active.version if active else None,
    )


@router.get("/health", response_model=schemas.HealthResponse)
def health(request: Request) -> schemas.HealthResponse:
    """Liveness: 200 whenever the process can answer."""
    return _health(_registry(request))


@router.get("/ready", response_model=schemas.HealthResponse)
def ready(request: Request, response: Response) -> schemas.HealthResponse:
    """Readiness: 503 until a model can serve."""
    result = _health(_registry(request))
    if not result.ready:
        response.status_code = 503
    return result


@router.get("/models", response_model=schemas.ModelsResponse)
def models(request: Request) -> dict:
    return {"models": _registry(request).describe()}


@router.post("/models/activate", response_model=schemas.ModelsResponse)
def activate(body: schemas.ActivateRequest, request: Request) -> dict:
    registry = _registry(request)
    try:
        registry.activate(body.version)
    except UnknownVersionError:
        raise HTTPException(404, f"unknown model version: {body.version!r}") from None
    except ModelLoadError as exc:
        current = registry.active.version if registry.active else "none"
        raise HTTPException(409, f"{exc}. Active model unchanged: {current}") from exc
    return {"models": registry.describe()}


@router.get("/metrics", response_model=schemas.MetricsResponse)
def metrics(request: Request) -> dict:
    return request.app.state.metrics.snapshot()


@router.post("/predict", response_model=schemas.PredictResponse)
def predict(body: schemas.PredictRequest, request: Request) -> dict:
    try:
        return asdict(inference_service.predict(_registry(request), body.features))
    except inference_service.ModelUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc
