"""Command-line entry point for the Sign-Speech Translator."""

import argparse
import sys

import yaml

from sign_speech_translator.sign_to_speech.pipeline import SignToSpeechPipeline
from sign_speech_translator.speech_to_sign.pipeline import SpeechToSignPipeline


def load_config(config_path: str) -> dict:
    """Load and parse the YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration as a dictionary.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="sign-speech-translator",
        description="Bidirectional Sign Language <-> Speech translator.",
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    sign_to_speech_parser = subparsers.add_parser(
        "sign-to-speech", help="Run the sign-language-to-speech pipeline."
    )
    sign_to_speech_parser.add_argument(
        "--config", default="config/config.yaml", help="Path to config YAML file."
    )
    sign_to_speech_parser.add_argument(
        "--no-display", action="store_true", help="Run without an OpenCV preview window."
    )

    speech_to_sign_parser = subparsers.add_parser(
        "speech-to-sign", help="Run the speech-to-sign-language pipeline."
    )
    speech_to_sign_parser.add_argument(
        "--config", default="config/config.yaml", help="Path to config YAML file."
    )

    return parser


def main(argv=None) -> int:
    """CLI entry point.

    Args:
        argv: Optional list of CLI arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (0 for success).
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)

    if args.mode == "sign-to-speech":
        pipeline = SignToSpeechPipeline(config)
        pipeline.run(display_window=not args.no_display)
    elif args.mode == "speech-to-sign":
        pipeline = SpeechToSignPipeline(config)
        pipeline.run()
    else:
        parser.print_help()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
