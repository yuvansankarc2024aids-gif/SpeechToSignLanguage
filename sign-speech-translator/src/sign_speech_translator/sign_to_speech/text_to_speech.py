"""Text-to-speech synthesis for recognized gestures."""

from typing import Optional

import pyttsx3


class TextToSpeech:
    """Thin wrapper around ``pyttsx3`` for offline text-to-speech synthesis."""

    def __init__(self, rate: int = 165, volume: float = 1.0, voice_id: Optional[str] = None) -> None:
        self._engine = pyttsx3.init()
        self._engine.setProperty("rate", rate)
        self._engine.setProperty("volume", volume)

        if voice_id:
            self._engine.setProperty("voice", voice_id)

    def speak(self, text: str) -> None:
        """Synthesize and play ``text`` synchronously.

        Args:
            text: The text to be spoken aloud.
        """
        if not text:
            return
        self._engine.say(text)
        self._engine.runAndWait()

    def list_voices(self) -> list:
        """Return available system voices for configuration purposes."""
        return self._engine.getProperty("voices")
