"""Application factory and entry point: `uvicorn app.main:app`."""

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import Settings, load_settings
from app.models.registry import ModelRegistry
from app.services.metrics_service import Metrics

logger = logging.getLogger(__name__)


async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    # Do not echo the input: it may be large or contain NaN, which is not valid JSON.
    errors = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse({"detail": errors}, status_code=422)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    logging.basicConfig(level=settings.log_level, format="%(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.registry.load_initial(settings.active_model)
        yield

    app = FastAPI(title="Lightweight ML Model Serving", version="1.0.0", lifespan=lifespan)
    app.state.registry = ModelRegistry(settings.artifacts_dir, settings.inference_backend)
    app.state.metrics = Metrics()
    app.include_router(router)
    app.add_exception_handler(RequestValidationError, _validation_error)

    @app.middleware("http")
    async def record_metrics(request: Request, call_next) -> Response:
        if request.method != "POST" or request.url.path != "/predict":
            return await call_next(request)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("unhandled error during prediction")
            response = JSONResponse({"detail": "internal server error"}, status_code=500)
        elapsed_ms = (time.perf_counter() - start) * 1000
        request.app.state.metrics.record(response.status_code == 200, elapsed_ms)
        return response

    return app


app = create_app()
