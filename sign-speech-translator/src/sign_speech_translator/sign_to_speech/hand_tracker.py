"""Hand landmark extraction using MediaPipe Hands."""

from dataclasses import dataclass
from typing import List, Optional

import mediapipe as mp
import numpy as np


@dataclass
class HandDetectionResult:
    """Result of a single-frame hand detection.

    Attributes:
        landmarks: Flat array of shape (63,) containing 21 (x, y, z) landmark
            coordinates normalized to the image, or ``None`` if no hand was
            detected in the frame.
        handedness: "Left" or "Right", or ``None`` if no hand was detected.
        raw_landmarks: The raw MediaPipe landmark list, useful for drawing.
    """

    landmarks: Optional[np.ndarray]
    handedness: Optional[str]
    raw_landmarks: Optional[object] = None


class HandTracker:
    """Wraps MediaPipe Hands to provide per-frame landmark extraction."""

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.drawing_utils = mp.solutions.drawing_utils
        self.drawing_styles = mp.solutions.drawing_styles

    def process(self, frame_rgb: np.ndarray) -> HandDetectionResult:
        """Run hand detection on a single RGB frame.

        Args:
            frame_rgb: Image array in RGB color order (H, W, 3).

        Returns:
            A ``HandDetectionResult`` with normalized landmark coordinates,
            or empty fields if no hand is present in the frame.
        """
        results = self._hands.process(frame_rgb)

        if not results.multi_hand_landmarks:
            return HandDetectionResult(landmarks=None, handedness=None)

        hand_landmarks = results.multi_hand_landmarks[0]
        handedness_label = None
        if results.multi_handedness:
            handedness_label = results.multi_handedness[0].classification[0].label

        coords: List[float] = []
        for lm in hand_landmarks.landmark:
            coords.extend([lm.x, lm.y, lm.z])

        return HandDetectionResult(
            landmarks=np.array(coords, dtype=np.float32),
            handedness=handedness_label,
            raw_landmarks=hand_landmarks,
        )

    def draw(self, frame_bgr: np.ndarray, result: HandDetectionResult) -> np.ndarray:
        """Draw detected hand landmarks onto a BGR frame for visualization.

        Args:
            frame_bgr: Image array in BGR color order to draw on.
            result: Detection result returned by :meth:`process`.

        Returns:
            The frame with landmarks drawn, if any were detected.
        """
        if result.raw_landmarks is not None:
            self.drawing_utils.draw_landmarks(
                frame_bgr,
                result.raw_landmarks,
                self._mp_hands.HAND_CONNECTIONS,
                self.drawing_styles.get_default_hand_landmarks_style(),
                self.drawing_styles.get_default_hand_connections_style(),
            )
        return frame_bgr

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._hands.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    @staticmethod
    def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
        """Translate and scale landmarks to be invariant to hand position/size.

        Centers coordinates on the wrist landmark (index 0) and scales by the
        maximum distance from the wrist, so the resulting feature vector is
        robust to where the hand is positioned in the frame and how large it
        appears.

        Args:
            landmarks: Flat array of shape (63,) as produced by :meth:`process`.

        Returns:
            Normalized flat array of the same shape.
        """
        points = landmarks.reshape(-1, 3)
        wrist = points[0].copy()
        centered = points - wrist
        max_dist = np.linalg.norm(centered, axis=1).max()
        if max_dist < 1e-6:
            max_dist = 1e-6
        normalized = centered / max_dist
        return normalized.flatten()
