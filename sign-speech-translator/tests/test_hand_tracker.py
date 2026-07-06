"""Unit tests for HandTracker.normalize_landmarks."""

import numpy as np
import pytest

from sign_speech_translator.sign_to_speech.hand_tracker import HandTracker


def _make_landmarks(points):
    """Build a flat (63,) landmark array from a list of (x, y, z) tuples."""
    return np.array(points, dtype=np.float32).flatten()


def test_normalize_landmarks_centers_on_wrist():
    points = [(0.5, 0.5, 0.0)] + [(0.6, 0.6, 0.0)] * 20
    landmarks = _make_landmarks(points)

    normalized = HandTracker.normalize_landmarks(landmarks)
    reshaped = normalized.reshape(-1, 3)

    # The wrist (first landmark) should be centered at the origin.
    np.testing.assert_allclose(reshaped[0], [0.0, 0.0, 0.0], atol=1e-6)


def test_normalize_landmarks_scales_to_unit_distance():
    points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)] + [(0.0, 0.0, 0.0)] * 19
    landmarks = _make_landmarks(points)

    normalized = HandTracker.normalize_landmarks(landmarks)
    reshaped = normalized.reshape(-1, 3)
    distances = np.linalg.norm(reshaped, axis=1)

    # The maximum distance from the wrist should be normalized to ~1.0.
    assert pytest.approx(distances.max(), abs=1e-5) == 1.0


def test_normalize_landmarks_handles_degenerate_hand():
    # All landmarks identical (zero spread) should not raise a division error.
    points = [(0.3, 0.3, 0.0)] * 21
    landmarks = _make_landmarks(points)

    normalized = HandTracker.normalize_landmarks(landmarks)

    assert normalized.shape == (63,)
    assert np.all(np.isfinite(normalized))
