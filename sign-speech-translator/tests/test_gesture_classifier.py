"""Unit tests for GestureClassifier."""

import json

import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from sign_speech_translator.sign_to_speech.gesture_classifier import GestureClassifier


@pytest.fixture
def trained_model_paths(tmp_path):
    """Train a tiny classifier and write it, plus a label map, to disk."""
    rng = np.random.default_rng(42)
    X_class_0 = rng.normal(loc=-1.0, scale=0.1, size=(30, 63))
    X_class_1 = rng.normal(loc=1.0, scale=0.1, size=(30, 63))
    X = np.vstack([X_class_0, X_class_1])
    y = np.array([0] * 30 + [1] * 30)

    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)

    model_path = tmp_path / "model.pkl"
    joblib.dump(model, model_path)

    label_map_path = tmp_path / "label_map.json"
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump({"0": "hello", "1": "goodbye"}, f)

    return str(model_path), str(label_map_path)


def test_predict_returns_known_label(trained_model_paths):
    model_path, label_map_path = trained_model_paths
    classifier = GestureClassifier(model_path, label_map_path)

    sample = np.full(63, -1.0, dtype=np.float32)
    label, confidence = classifier.predict(sample)

    assert label == "hello"
    assert 0.0 <= confidence <= 1.0


def test_predict_if_confident_returns_none_below_threshold(trained_model_paths):
    model_path, label_map_path = trained_model_paths
    classifier = GestureClassifier(model_path, label_map_path)

    sample = np.full(63, -1.0, dtype=np.float32)
    result = classifier.predict_if_confident(sample, threshold=1.1)  # impossible threshold

    assert result is None


def test_missing_model_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        GestureClassifier(str(tmp_path / "missing.pkl"), str(tmp_path / "missing.json"))
