from app.domain.interfaces import MLModel
from app.domain.models import IrisFeatures, MLUnavailable, ModelInfo, PredictionResult


class InferenceService:
    def __init__(self, model: MLModel) -> None:
        self._model = model

    def predict(self, features: IrisFeatures) -> PredictionResult:
        if not self.is_ready():
            raise MLUnavailable("Модель ещё не готова.")
        return self._model.predict(features)

    def model_info(self) -> ModelInfo:
        if not self.is_ready():
            raise MLUnavailable("Модель ещё не готова.")
        return self._model.model_info()

    def is_ready(self) -> bool:
        return self._model.is_ready()
