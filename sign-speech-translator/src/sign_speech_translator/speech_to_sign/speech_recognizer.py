"""Microphone speech capture and transcription."""

from typing import Optional

import speech_recognition as sr


class SpeechRecognizer:
    """Captures audio from a microphone and transcribes it to text.

    Uses Google's free web speech API via ``SpeechRecognition`` by default.
    Requires an internet connection; swap ``recognize_google`` for an offline
    engine (e.g. ``recognize_sphinx``) if offline operation is required.
    """

    def __init__(
        self,
        microphone_index: Optional[int] = None,
        language: str = "en-US",
        energy_threshold: int = 300,
        pause_threshold: float = 0.8,
    ) -> None:
        self._recognizer = sr.Recognizer()
        self._recognizer.energy_threshold = energy_threshold
        self._recognizer.pause_threshold = pause_threshold
        self._microphone_index = microphone_index
        self._language = language

    def listen_once(self, timeout: Optional[float] = None, phrase_time_limit: Optional[float] = None) -> Optional[str]:
        """Listen for a single utterance and transcribe it.

        Args:
            timeout: Max seconds to wait for speech to start before giving up.
            phrase_time_limit: Max seconds for a single phrase once started.

        Returns:
            The transcribed text, or ``None`` if nothing was understood or an
            error occurred (e.g. network failure, no speech detected).
        """
        with sr.Microphone(device_index=self._microphone_index) as source:
            self._recognizer.adjust_for_ambient_noise(source, duration=0.5)
            try:
                audio = self._recognizer.listen(
                    source, timeout=timeout, phrase_time_limit=phrase_time_limit
                )
            except sr.WaitTimeoutError:
                return None

        try:
            return self._recognizer.recognize_google(audio, language=self._language)
        except sr.UnknownValueError:
            return None
        except sr.RequestError:
            return None

    @staticmethod
    def list_microphones() -> list:
        """Return the names of available microphone devices."""
        return sr.Microphone.list_microphone_names()
