from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from app.services.model_service import N_FEATURES

# Bounded so values stay finite when converted to float32 for ONNX Runtime.
Feature = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=-1e12, le=1e12)]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: list[Feature] = Field(min_length=N_FEATURES, max_length=N_FEATURES)


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    prediction: int
    class_name: str
    probabilities: list[float]
    model_version: str
    backend: str
    inference_ms: float
    fallback_used: bool


class ActivateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str


class ModelInfo(BaseModel):
    version: str
    active: bool
    previous: bool
    loaded: bool
    backend: str | None
    algorithm: str | None
    accuracy: float | None
    error: str | None


class ModelsResponse(BaseModel):
    models: list[ModelInfo]


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    ready: bool
    active_model: str | None


class MetricsResponse(BaseModel):
    total_requests: int
    successful_predictions: int
    failed_requests: int
    average_latency_ms: float
    max_latency_ms: float
