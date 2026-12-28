"""Run a prediction, falling back to the previous model if the active one fails."""

import logging
import time
from dataclasses import dataclass

import numpy as np

from app.models.registry import ModelRegistry
from app.services.model_service import LoadedModel

logger = logging.getLogger(__name__)


class ModelUnavailableError(Exception):
    """No model can serve the request."""


@dataclass(frozen=True)
class Prediction:
    prediction: int
    class_name: str
    probabilities: list[float]
    model_version: str
    backend: str
    inference_ms: float
    fallback_used: bool


def _run(model: LoadedModel, rows: np.ndarray) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    probabilities = model.predict_proba(rows)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("model returned non-finite probabilities")
    return probabilities, elapsed_ms


def predict(registry: ModelRegistry, features: list[float]) -> Prediction:
    rows = np.array([features], dtype=np.float64)
    candidates = [m for m in (registry.active, registry.previous) if m is not None]
    for position, model in enumerate(candidates):
        try:
            probabilities, elapsed_ms = _run(model, rows)
        except Exception:
            logger.exception("inference failed on model %s", model.version)
            continue
        label = int(np.argmax(probabilities))
        return Prediction(
            prediction=label,
            class_name=model.metadata["class_names"][label],
            probabilities=[float(p) for p in probabilities],
            model_version=model.version,
            backend=model.backend,
            inference_ms=elapsed_ms,
            fallback_used=position > 0,
        )
    raise ModelUnavailableError("no model is able to serve predictions")
