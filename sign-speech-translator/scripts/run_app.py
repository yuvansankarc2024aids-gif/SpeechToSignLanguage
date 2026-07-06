"""Convenience launcher that prompts the user to pick a translation mode."""

import sys

from sign_speech_translator.main import main as cli_main


def main() -> None:
    print("Sign-Speech Translator")
    print("1) Sign Language -> Speech")
    print("2) Speech -> Sign Language")
    choice = input("Select mode [1/2]: ").strip()

    if choice == "1":
        sys.exit(cli_main(["sign-to-speech"]))
    elif choice == "2":
        sys.exit(cli_main(["speech-to-sign"]))
    else:
        print("Invalid selection.")
        sys.exit(1)


if __name__ == "__main__":
    main()
