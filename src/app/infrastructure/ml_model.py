import logging
from pathlib import Path
from typing import cast

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.domain.models import (
    FEATURE_NAMES,
    IRIS_CLASSES,
    IrisFeatures,
    MLUnavailable,
    ModelInfo,
    PredictionResult,
    ValidationError,
)

logger = logging.getLogger(__name__)
MODEL_VERSION = "1.0.0"


class SklearnIrisModel:
    def __init__(self, model_dir: Path) -> None:
        self._path = model_dir / "iris_model.joblib"
        self._pipeline: Pipeline | None = None

    def load_or_train(self) -> None:
        if self._path.exists():
            pipeline = cast(Pipeline, joblib.load(self._path))
            logger.info("Loaded Iris model version=%s", MODEL_VERSION)
        else:
            data = load_iris()
            pipeline = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        RandomForestClassifier(n_estimators=100, random_state=42),
                    ),
                ]
            )
            pipeline.fit(data.data, data.target)
            self._path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = self._path.with_suffix(".tmp")
            joblib.dump(pipeline, temporary_path)
            temporary_path.replace(self._path)
            logger.info("Trained and saved Iris model version=%s", MODEL_VERSION)
        pipeline.predict_proba([[5.1, 3.5, 1.4, 0.2]])
        self._pipeline = pipeline

    def predict(self, features: IrisFeatures) -> PredictionResult:
        if self._pipeline is None:
            raise MLUnavailable("Модель ещё не готова.")
        try:
            probabilities = self._pipeline.predict_proba([features.as_list()])[0]
        except (ValueError, OverflowError) as exc:
            raise ValidationError("Размеры вне допустимого диапазона модели.") from exc
        class_index = int(probabilities.argmax())
        return PredictionResult(
            IRIS_CLASSES[class_index], float(probabilities[class_index]), MODEL_VERSION
        )

    def model_info(self) -> ModelInfo:
        return ModelInfo(
            model_name="Iris classifier",
            model_version=MODEL_VERSION,
            algorithm="StandardScaler + RandomForestClassifier",
            feature_names=FEATURE_NAMES,
            feature_types={name: "float" for name in FEATURE_NAMES},
            classes=IRIS_CLASSES,
            training_samples=150,
        )

    def is_ready(self) -> bool:
        return self._pipeline is not None
