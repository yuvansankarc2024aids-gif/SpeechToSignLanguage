"""Train a gesture classifier from collected landmark samples.

Expects a directory structure of:
    data/raw/<label_1>/*.npy
    data/raw/<label_2>/*.npy
    ...

Usage:
    python scripts/train_classifier.py --data-dir data/raw --output models/gesture_classifier.pkl
"""

import argparse
import json
import os

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/raw", help="Directory of per-label sample folders.")
    parser.add_argument("--output", default="models/gesture_classifier.pkl", help="Output model path.")
    parser.add_argument(
        "--label-map-output",
        default="src/sign_speech_translator/data/label_map.json",
        help="Where to write the generated class-index-to-label map.",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction of data held out for testing.")
    parser.add_argument("--n-estimators", type=int, default=200, help="Number of trees in the forest.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility.")
    return parser.parse_args()


def load_dataset(data_dir: str):
    labels = sorted(
        d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))
    )
    if not labels:
        raise RuntimeError(f"No label subdirectories found in '{data_dir}'.")

    features, targets = [], []
    for class_index, label in enumerate(labels):
        label_dir = os.path.join(data_dir, label)
        sample_files = [f for f in os.listdir(label_dir) if f.endswith(".npy")]
        for sample_file in sample_files:
            features.append(np.load(os.path.join(label_dir, sample_file)))
            targets.append(class_index)

    return np.array(features), np.array(targets), labels


def main() -> None:
    args = parse_args()

    X, y, labels = load_dataset(args.data_dir)
    print(f"Loaded {len(X)} samples across {len(labels)} labels: {labels}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=args.n_estimators, random_state=args.random_state
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\nClassification report on held-out test set:")
    print(classification_report(y_test, y_pred, target_names=labels))

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    joblib.dump(model, args.output)
    print(f"Model saved to {args.output}")

    label_map = {str(i): label for i, label in enumerate(labels)}
    os.makedirs(os.path.dirname(args.label_map_output), exist_ok=True)
    with open(args.label_map_output, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)
    print(f"Label map saved to {args.label_map_output}")


if __name__ == "__main__":
    main()
