import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import cast

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from app.domain.models import (
    IrisFeatures,
    MLUnavailable,
    ModelInfo,
    PredictionResult,
    ValidationError,
)
from app.infrastructure.config import model_directory, setup_logging
from app.infrastructure.ml_model import SklearnIrisModel
from app.services.inference import InferenceService

logger = logging.getLogger(__name__)


class FeaturesRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)


def create_app(service: InferenceService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        setup_logging()
        if service is None:
            model = SklearnIrisModel(model_directory())
            try:
                model.load_or_train()
            except Exception:
                logger.exception("Model initialization failed")
                raise
            application.state.inference = InferenceService(model)
        else:
            application.state.inference = service
        logger.info("Inference API started")
        yield
        logger.info("Inference API stopped")

    application = FastAPI(title="Iris classifier", version="1.0.0", lifespan=lifespan)

    def inference() -> InferenceService:
        return cast(InferenceService, application.state.inference)

    @application.exception_handler(MLUnavailable)
    async def unavailable(request: Request, exc: MLUnavailable) -> JSONResponse:
        logger.error("Inference unavailable: %s", exc)
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @application.exception_handler(RequestValidationError)
    async def invalid_input(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details = [
            {"loc": error["loc"], "msg": error["msg"], "type": error["type"]}
            for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": details})

    @application.exception_handler(ValidationError)
    async def invalid_measurements(
        request: Request, exc: ValidationError
    ) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @application.get("/health")
    def health() -> JSONResponse:
        ready = inference().is_ready()
        return JSONResponse(
            status_code=200 if ready else 503,
            content={"status": "ok" if ready else "unavailable", "ready": ready},
        )

    @application.get("/model-info", response_model=ModelInfo)
    def model_info() -> ModelInfo:
        return inference().model_info()

    @application.post("/predict", response_model=PredictionResult)
    def predict(features: FeaturesRequest) -> PredictionResult:
        result = inference().predict(IrisFeatures(**features.model_dump()))
        logger.info(
            "Predicted class=%s version=%s",
            result.predicted_class,
            result.model_version,
        )
        return result

    return application


app = create_app()
