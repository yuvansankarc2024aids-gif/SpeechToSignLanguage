# Usage Guide

## Configuration

All runtime behavior is controlled through `config/config.yaml`. Key options:

| Key | Description |
|---|---|
| `sign_to_speech.camera_index` | Index of the webcam to use. |
| `sign_to_speech.prediction_confidence_threshold` | Minimum classifier confidence required before a gesture is considered. |
| `sign_to_speech.stable_frames_required` | Number of consecutive stable frames required before speaking. |
| `speech_to_sign.microphone_index` | Index of the microphone to use (`null` for default). |
| `speech_to_sign.unknown_word_behavior` | `"spell"` to fingerspell unmapped words, `"skip"` to ignore them. |

Run `python -c "from sign_speech_translator.speech_to_sign.speech_recognizer import SpeechRecognizer; print(SpeechRecognizer.list_microphones())"`
to list available microphone indices.

## Running Sign → Speech

```bash
python -m sign_speech_translator.main sign-to-speech --config config/config.yaml
```

- A window opens showing the camera feed with hand landmarks overlaid.
- Once a gesture is recognized with sufficient confidence and stability, it
  is spoken aloud and logged.
- Press `q` in the video window to quit.

### Prerequisites

You need a trained model at `models/gesture_classifier.pkl` and a matching
`src/sign_speech_translator/data/label_map.json`. See
[Training a Custom Gesture Classifier](#training-a-custom-gesture-classifier)
below.

## Running Speech → Sign

```bash
python -m sign_speech_translator.main speech-to-sign --config config/config.yaml
```

- Speak into the microphone when prompted with "Listening...".
- Recognized speech is transcribed, tokenized, and each word is mapped to a
  sign asset (image or short video clip) which is displayed in sequence.
- Press `Ctrl+C` to stop.

### Prerequisites

Populate `data/sign_assets/` with the image/video files referenced in
`src/sign_speech_translator/data/sign_mapping.json`, or edit that file to
point at your own asset library.

## Training a Custom Gesture Classifier

1. **Collect samples** for each gesture you want to recognize:

   ```bash
   python scripts/collect_data.py --label hello --samples 200
   python scripts/collect_data.py --label thank_you --samples 200
   ```

   Press `c` in the preview window to capture a sample once your hand is in
   frame; press `q` to stop early.

2. **Train the classifier**:

   ```bash
   python scripts/train_classifier.py --data-dir data/raw --output models/gesture_classifier.pkl
   ```

   This also regenerates `src/sign_speech_translator/data/label_map.json`
   to match the trained classes, and prints a classification report on a
   held-out test split.

3. **Run** `sign-to-speech` mode as described above; the new model is picked
   up automatically.

## Troubleshooting

- **`RuntimeError: Unable to open camera at index 0`**: Try a different
  `camera_index` in the config, and confirm no other application is using
  the webcam.
- **`PyAudio` fails to install**: On Debian/Ubuntu, install the system
  dependency first: `sudo apt-get install portaudio19-dev`. On macOS:
  `brew install portaudio`.
- **Speech recognition returns nothing**: Check your internet connection
  (the default backend uses Google's web API), adjust
  `speech_to_sign.energy_threshold` for your microphone's noise floor, or
  reduce background noise.
- **Low gesture classification confidence**: Collect more training samples
  per gesture, ensure consistent lighting/background during collection, and
  make sure the hand is fully visible in frame.
