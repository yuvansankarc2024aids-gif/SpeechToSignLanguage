"""Gesture classification from hand-landmark feature vectors."""

import json
import os
from typing import Dict, Optional, Tuple

import joblib
import numpy as np


class GestureClassifier:
    """Loads a trained scikit-learn model and predicts gesture labels.

    The model is expected to be a classifier (e.g. ``RandomForestClassifier``
    or ``SVC`` with ``probability=True``) trained on normalized 63-dimensional
    hand-landmark feature vectors produced by
    :meth:`HandTracker.normalize_landmarks`, saved with ``joblib``.
    """

    def __init__(self, model_path: str, label_map_path: str) -> None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found at '{model_path}'. Train a model first "
                "using scripts/train_classifier.py."
            )
        if not os.path.exists(label_map_path):
            raise FileNotFoundError(f"Label map not found at '{label_map_path}'.")

        self._model = joblib.load(model_path)

        with open(label_map_path, "r", encoding="utf-8") as f:
            label_map: Dict[str, str] = json.load(f)
        # label_map keys are class indices as strings, e.g. {"0": "hello", ...}
        self._index_to_label = {int(k): v for k, v in label_map.items()}

    def predict(self, feature_vector: np.ndarray) -> Tuple[str, float]:
        """Predict a gesture label and its confidence for one feature vector.

        Args:
            feature_vector: Normalized landmark vector of shape (63,).

        Returns:
            Tuple of (label, confidence) where confidence is in [0, 1].
        """
        features = feature_vector.reshape(1, -1)

        if hasattr(self._model, "predict_proba"):
            probabilities = self._model.predict_proba(features)[0]
            class_index = int(np.argmax(probabilities))
            confidence = float(probabilities[class_index])
        else:
            class_index = int(self._model.predict(features)[0])
            confidence = 1.0

        label = self._index_to_label.get(class_index, "unknown")
        return label, confidence

    def predict_if_confident(
        self, feature_vector: np.ndarray, threshold: float
    ) -> Optional[Tuple[str, float]]:
        """Predict only if confidence meets or exceeds ``threshold``.

        Args:
            feature_vector: Normalized landmark vector of shape (63,).
            threshold: Minimum confidence required to return a prediction.

        Returns:
            Tuple of (label, confidence), or ``None`` if below threshold.
        """
        label, confidence = self.predict(feature_vector)
        if confidence >= threshold:
            return label, confidence
        return None
