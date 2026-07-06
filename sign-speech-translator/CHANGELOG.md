# Changelog

All notable changes to this project are documented in this file.

## [1.0.0] - 2026-07-06

### Added

- Initial release with two pipelines:
  - Sign Language → Speech via MediaPipe hand tracking, a scikit-learn
    gesture classifier, and offline TTS (`pyttsx3`).
  - Speech → Sign Language via microphone speech recognition and a
    configurable word-to-sign-asset mapping.
- CLI entry point (`sign_speech_translator.main`) supporting both modes.
- Data collection and model training scripts.
- Unit test suite covering landmark normalization, gesture classification,
  sign asset mapping, and speech recognition (mocked).
- GitHub Actions CI workflow for linting and testing across Python 3.9–3.11.
