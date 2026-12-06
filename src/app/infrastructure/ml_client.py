import logging

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.domain.models import IrisClass, IrisFeatures, MLUnavailable, PredictionResult

logger = logging.getLogger(__name__)


class PredictionResponse(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    predicted_class: IrisClass
    confidence: float = Field(ge=0, le=1)
    model_version: str = Field(min_length=1)


class HttpxMLApiClient:
    def __init__(self, base_url: str, timeout: float = 10.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def predict(self, features: IrisFeatures) -> PredictionResult:
        try:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(
                    f"{self._base_url}/predict", json=features.as_dict()
                )
                response.raise_for_status()
                result = PredictionResponse.model_validate_json(response.content)
        except (httpx.HTTPError, ValidationError) as exc:
            logger.error("ML request failed: %s", type(exc).__name__)
            raise MLUnavailable("Сервис предсказаний временно недоступен.") from exc
        return PredictionResult(
            result.predicted_class, result.confidence, result.model_version
        )
