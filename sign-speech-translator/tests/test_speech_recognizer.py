"""Unit tests for SpeechRecognizer, mocking out actual microphone I/O."""

from unittest.mock import MagicMock, patch

import speech_recognition as sr

from sign_speech_translator.speech_to_sign.speech_recognizer import SpeechRecognizer


@patch("sign_speech_translator.speech_to_sign.speech_recognizer.sr.Microphone")
def test_listen_once_returns_transcribed_text(mock_microphone):
    mock_microphone.return_value.__enter__.return_value = MagicMock()

    recognizer = SpeechRecognizer()
    recognizer._recognizer.adjust_for_ambient_noise = MagicMock()
    recognizer._recognizer.listen = MagicMock(return_value=MagicMock())
    recognizer._recognizer.recognize_google = MagicMock(return_value="hello world")

    result = recognizer.listen_once()

    assert result == "hello world"


@patch("sign_speech_translator.speech_to_sign.speech_recognizer.sr.Microphone")
def test_listen_once_returns_none_on_unknown_value(mock_microphone):
    mock_microphone.return_value.__enter__.return_value = MagicMock()

    recognizer = SpeechRecognizer()
    recognizer._recognizer.adjust_for_ambient_noise = MagicMock()
    recognizer._recognizer.listen = MagicMock(return_value=MagicMock())
    recognizer._recognizer.recognize_google = MagicMock(
        side_effect=sr.UnknownValueError()
    )

    result = recognizer.listen_once()

    assert result is None


@patch("sign_speech_translator.speech_to_sign.speech_recognizer.sr.Microphone")
def test_listen_once_returns_none_on_timeout(mock_microphone):
    mock_microphone.return_value.__enter__.return_value = MagicMock()

    recognizer = SpeechRecognizer()
    recognizer._recognizer.adjust_for_ambient_noise = MagicMock()
    recognizer._recognizer.listen = MagicMock(side_effect=sr.WaitTimeoutError())

    result = recognizer.listen_once(timeout=1)

    assert result is None
