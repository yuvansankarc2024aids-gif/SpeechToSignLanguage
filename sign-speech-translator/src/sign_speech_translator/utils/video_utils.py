"""Helper functions for video capture and frame handling."""

from typing import Optional

import cv2
import numpy as np


def open_camera(camera_index: int, width: int, height: int) -> cv2.VideoCapture:
    """Open and configure a camera capture device.

    Args:
        camera_index: Index of the camera device to open.
        width: Desired capture frame width.
        height: Desired capture frame height.

    Returns:
        An opened ``cv2.VideoCapture`` object.

    Raises:
        RuntimeError: If the camera cannot be opened.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera at index {camera_index}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def draw_label(frame: np.ndarray, text: str, confidence: Optional[float] = None) -> np.ndarray:
    """Overlay a predicted label (and optional confidence score) on a frame.

    Args:
        frame: BGR image array to annotate (modified and returned).
        text: Label text to draw.
        confidence: Optional confidence value in [0, 1] appended to the label.

    Returns:
        The annotated frame.
    """
    display_text = text if confidence is None else f"{text} ({confidence * 100:.1f}%)"
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(
        frame,
        display_text,
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return frame
