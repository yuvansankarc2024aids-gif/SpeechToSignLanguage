"""Collect labeled hand-landmark samples from a webcam for training.

Usage:
    python scripts/collect_data.py --label hello --samples 200

Saves one .npy file per sample under data/raw/<label>/, each containing a
normalized 63-dimensional landmark feature vector.
"""

import argparse
import os

import cv2
import numpy as np

from sign_speech_translator.sign_to_speech.hand_tracker import HandTracker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="Gesture label to record, e.g. 'hello'.")
    parser.add_argument("--samples", type=int, default=200, help="Number of samples to capture.")
    parser.add_argument("--camera-index", type=int, default=0, help="Camera device index.")
    parser.add_argument("--output-dir", default="data/raw", help="Root directory for raw samples.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    label_dir = os.path.join(args.output_dir, args.label)
    os.makedirs(label_dir, exist_ok=True)

    existing = len([f for f in os.listdir(label_dir) if f.endswith(".npy")])

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera at index {args.camera_index}")

    print(f"Collecting {args.samples} samples for label '{args.label}'.")
    print("Position your hand in frame. Press 'c' to capture, 'q' to quit early.")

    with HandTracker() as tracker:
        collected = 0
        while collected < args.samples:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = tracker.process(frame_rgb)
            tracker.draw(frame, result)

            status = f"Captured: {collected}/{args.samples}"
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("Data Collection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c") and result.landmarks is not None:
                normalized = tracker.normalize_landmarks(result.landmarks)
                sample_index = existing + collected
                out_path = os.path.join(label_dir, f"{args.label}_{sample_index:04d}.npy")
                np.save(out_path, normalized)
                collected += 1
                print(f"Saved sample {collected}/{args.samples} -> {out_path}")

    cap.release()
    cv2.destroyAllWindows()
    print("Data collection complete.")


if __name__ == "__main__":
    main()
