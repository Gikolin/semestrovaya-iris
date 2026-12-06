import logging

from app.domain.interfaces import MLApiClient, PredictionRepository
from app.domain.models import IrisFeatures, Prediction

logger = logging.getLogger(__name__)


class PredictionService:
    def __init__(
        self, predictions: PredictionRepository, ml_client: MLApiClient
    ) -> None:
        self._predictions = predictions
        self._ml_client = ml_client

    def predict_and_save(self, user_id: int, features: IrisFeatures) -> Prediction:
        result = self._ml_client.predict(features)
        prediction = self._predictions.save(user_id, features, result)
        logger.info("Saved prediction id=%s user_id=%s", prediction.id, user_id)
        return prediction

    def get_history(self, user_id: int) -> list[Prediction]:
        return self._predictions.get_by_user(user_id)
