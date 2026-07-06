"""End-to-end Sign Language -> Speech pipeline."""

from collections import deque
from typing import Dict

import cv2

from sign_speech_translator.sign_to_speech.gesture_classifier import GestureClassifier
from sign_speech_translator.sign_to_speech.hand_tracker import HandTracker
from sign_speech_translator.sign_to_speech.text_to_speech import TextToSpeech
from sign_speech_translator.utils.logger import get_logger
from sign_speech_translator.utils.video_utils import draw_label, open_camera


class SignToSpeechPipeline:
    """Captures webcam video, recognizes signs, and speaks them aloud.

    The pipeline maintains a short rolling buffer of recent predictions and
    only speaks a gesture once it has been the stable, high-confidence
    prediction for a configurable number of consecutive frames. This avoids
    speaking out noisy, transient misclassifications.
    """

    def __init__(self, config: Dict) -> None:
        s2s_cfg = config["sign_to_speech"]
        logging_cfg = config.get("logging", {})

        self.logger = get_logger(
            __name__,
            log_file=logging_cfg.get("log_file", "logs/app.log"),
            level=logging_cfg.get("level", "INFO"),
        )

        self.camera_index = s2s_cfg["camera_index"]
        self.frame_width = s2s_cfg["frame_width"]
        self.frame_height = s2s_cfg["frame_height"]
        self.confidence_threshold = s2s_cfg["prediction_confidence_threshold"]
        self.stable_frames_required = s2s_cfg["stable_frames_required"]

        self.tracker = HandTracker(
            min_detection_confidence=s2s_cfg["min_detection_confidence"],
            min_tracking_confidence=s2s_cfg["min_tracking_confidence"],
        )
        self.classifier = GestureClassifier(
            model_path=s2s_cfg["model_path"],
            label_map_path=s2s_cfg["label_map_path"],
        )
        self.tts = TextToSpeech(
            rate=s2s_cfg["tts"]["rate"],
            volume=s2s_cfg["tts"]["volume"],
            voice_id=s2s_cfg["tts"]["voice_id"],
        )

        self._recent_predictions: deque = deque(maxlen=self.stable_frames_required)
        self._last_spoken_label = None

    def _register_prediction(self, label: str) -> bool:
        """Track recent predictions and decide whether to trigger speech.

        Args:
            label: The most recent frame's predicted label.

        Returns:
            True if this label should now be spoken (stable and new).
        """
        self._recent_predictions.append(label)

        if len(self._recent_predictions) < self.stable_frames_required:
            return False

        is_stable = len(set(self._recent_predictions)) == 1
        is_new = label != self._last_spoken_label

        if is_stable and is_new:
            self._last_spoken_label = label
            return True
        return False

    def run(self, display_window: bool = True) -> None:
        """Run the real-time sign-to-speech loop until interrupted.

        Args:
            display_window: If True, shows an OpenCV window with the camera
                feed, hand landmarks, and current prediction overlaid.
        """
        cap = open_camera(self.camera_index, self.frame_width, self.frame_height)
        self.logger.info("Sign-to-speech pipeline started. Press 'q' to quit.")

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    self.logger.warning("Failed to read frame from camera; stopping.")
                    break

                frame = cv2.flip(frame, 1)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = self.tracker.process(frame_rgb)

                label_text = "No hand detected"
                if result.landmarks is not None:
                    normalized = self.tracker.normalize_landmarks(result.landmarks)
                    prediction = self.classifier.predict_if_confident(
                        normalized, self.confidence_threshold
                    )
                    if prediction is not None:
                        label, confidence = prediction
                        label_text = f"{label}"
                        if self._register_prediction(label):
                            self.logger.info("Recognized gesture: %s", label)
                            self.tts.speak(label)
                    else:
                        label_text = "Uncertain"
                        self._recent_predictions.clear()
                else:
                    self._recent_predictions.clear()

                if display_window:
                    self.tracker.draw(frame, result)
                    draw_label(frame, label_text)
                    cv2.imshow("Sign to Speech", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.tracker.close()
            self.logger.info("Sign-to-speech pipeline stopped.")
