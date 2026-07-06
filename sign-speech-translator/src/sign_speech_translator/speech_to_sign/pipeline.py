"""End-to-end Speech -> Sign Language pipeline."""

import os
import time
from typing import Dict

import cv2

from sign_speech_translator.speech_to_sign.sign_mapper import SignMapper
from sign_speech_translator.speech_to_sign.speech_recognizer import SpeechRecognizer
from sign_speech_translator.utils.logger import get_logger


class SpeechToSignPipeline:
    """Listens for speech, transcribes it, and displays matching sign assets."""

    def __init__(self, config: Dict) -> None:
        s2s_cfg = config["speech_to_sign"]
        logging_cfg = config.get("logging", {})

        self.logger = get_logger(
            __name__,
            log_file=logging_cfg.get("log_file", "logs/app.log"),
            level=logging_cfg.get("level", "INFO"),
        )

        self.recognizer = SpeechRecognizer(
            microphone_index=s2s_cfg["microphone_index"],
            language=s2s_cfg["language"],
            energy_threshold=s2s_cfg["energy_threshold"],
            pause_threshold=s2s_cfg["pause_threshold"],
        )
        self.mapper = SignMapper(
            mapping_path=s2s_cfg["sign_mapping_path"],
            sign_assets_dir=s2s_cfg["sign_assets_dir"],
            unknown_word_behavior=s2s_cfg["unknown_word_behavior"],
        )
        self.playback_fps = s2s_cfg["playback_fps"]

    def _display_asset(self, asset_path: str, window_name: str = "Speech to Sign") -> None:
        """Display a single image or video asset in an OpenCV window."""
        if not os.path.exists(asset_path):
            self.logger.warning("Missing sign asset, skipping: %s", asset_path)
            return

        ext = os.path.splitext(asset_path)[1].lower()
        if ext in (".png", ".jpg", ".jpeg"):
            image = cv2.imread(asset_path)
            if image is None:
                self.logger.warning("Could not read image asset: %s", asset_path)
                return
            cv2.imshow(window_name, image)
            cv2.waitKey(int(1000 / self.playback_fps) * 4)
        elif ext in (".mp4", ".avi", ".mov"):
            cap = cv2.VideoCapture(asset_path)
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                cv2.imshow(window_name, frame)
                if cv2.waitKey(int(1000 / self.playback_fps)) & 0xFF == ord("q"):
                    break
            cap.release()
        else:
            self.logger.warning("Unsupported sign asset format: %s", asset_path)

    def process_text(self, text: str) -> None:
        """Map transcribed text to sign assets and display them in sequence.

        Args:
            text: The transcribed spoken sentence.
        """
        asset_sequence = self.mapper.map_text(text)
        if not asset_sequence:
            self.logger.info("No sign assets found for: '%s'", text)
            return

        self.logger.info("Displaying %d sign asset(s) for: '%s'", len(asset_sequence), text)
        for asset_path in asset_sequence:
            self._display_asset(asset_path)
        cv2.destroyAllWindows()

    def run(self) -> None:
        """Run the real-time speech-to-sign loop until interrupted (Ctrl+C)."""
        self.logger.info("Speech-to-sign pipeline started. Speak into the microphone.")
        try:
            while True:
                self.logger.info("Listening...")
                text = self.recognizer.listen_once(timeout=5, phrase_time_limit=8)
                if text:
                    self.logger.info("Recognized speech: '%s'", text)
                    self.process_text(text)
                else:
                    time.sleep(0.2)
        except KeyboardInterrupt:
            self.logger.info("Speech-to-sign pipeline stopped by user.")
        finally:
            cv2.destroyAllWindows()
