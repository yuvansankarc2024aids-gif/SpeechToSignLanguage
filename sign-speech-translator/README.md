# Sign-Speech Translator

A bidirectional communication tool that translates **Sign Language to Speech** and
**Speech to Sign Language** in real time, built with computer vision and speech
processing.

## Overview

This project provides two pipelines:

1. **Sign → Speech**: Captures hand gestures from a webcam, extracts hand
   landmarks with MediaPipe, classifies the gesture with a trained model, and
   converts the recognized sign into spoken audio using text-to-speech.
2. **Speech → Sign**: Captures spoken audio from a microphone, transcribes it
   to text using speech recognition, and maps the recognized words/phrases to
   corresponding sign language visual assets (images/video clips) which are
   displayed to the user in sequence.

The codebase is organized as an installable Python package (`sign_speech_translator`)
with a clear separation between data capture, inference, and presentation layers,
so each stage can be tested, replaced, or extended independently.

## Project Structure

```
sign-speech-translator/
├── config/                     # Runtime configuration (YAML)
├── src/sign_speech_translator/ # Installable package source
│   ├── sign_to_speech/          # Hand tracking, classifier, TTS pipeline
│   ├── speech_to_sign/          # Speech recognition, sign mapping pipeline
│   ├── data/                    # Label maps / static metadata
│   ├── utils/                   # Shared logging and video helpers
│   └── main.py                  # CLI entry point
├── models/                     # Trained model artifacts (not tracked in git)
├── data/                       # Raw/processed datasets and sign assets
├── scripts/                    # Data collection, training, and run scripts
├── tests/                      # Unit tests
├── docs/                       # Architecture, usage, and contribution docs
└── .github/workflows/          # CI configuration
```

## Requirements

- Python 3.9+
- A webcam (for Sign → Speech)
- A microphone (for Speech → Sign)
- See [requirements.txt](requirements.txt) for Python dependencies

## Installation

```bash
git clone https://github.com/<your-username>/sign-speech-translator.git
cd sign-speech-translator
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Usage

### Sign Language → Speech

```bash
python -m sign_speech_translator.main sign-to-speech --config config/config.yaml
```

### Speech → Sign Language

```bash
python -m sign_speech_translator.main speech-to-sign --config config/config.yaml
```

See [docs/USAGE.md](docs/USAGE.md) for detailed usage, configuration options, and
troubleshooting.

## Training Your Own Gesture Classifier

Raw landmark data can be collected and a classifier trained using the scripts in
`scripts/`:

```bash
python scripts/collect_data.py --label hello --samples 200
python scripts/train_classifier.py --data-dir data/processed --output models/gesture_classifier.pkl
```

## Architecture

Detailed design notes, data flow diagrams, and module responsibilities are in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Testing

```bash
pytest tests/ -v
```

## Contributing

Contributions are welcome. Please read [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md)
before opening a pull request.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
