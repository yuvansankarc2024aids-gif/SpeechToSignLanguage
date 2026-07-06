"""Maps recognized words/phrases to sign language visual assets."""

import json
import os
import re
from typing import Dict, List


class SignMapper:
    """Resolves transcribed text into an ordered list of sign asset paths.

    The mapping file associates words or short phrases with an image/video
    filename located under ``sign_assets_dir``. Words with no direct mapping
    fall back to letter-by-letter fingerspelling (if available) or are
    skipped, depending on configuration.
    """

    _WORD_PATTERN = re.compile(r"[a-zA-Z']+")

    def __init__(
        self,
        mapping_path: str,
        sign_assets_dir: str,
        unknown_word_behavior: str = "spell",
    ) -> None:
        if not os.path.exists(mapping_path):
            raise FileNotFoundError(f"Sign mapping file not found at '{mapping_path}'.")

        with open(mapping_path, "r", encoding="utf-8") as f:
            raw_map: Dict[str, str] = json.load(f)

        # Expects a word/letter -> asset filename map, e.g.
        # {"hello": "hello.mp4", "a": "a.png", ...}
        self._word_to_asset: Dict[str, str] = {k.lower(): v for k, v in raw_map.items()}
        self.sign_assets_dir = sign_assets_dir
        self.unknown_word_behavior = unknown_word_behavior

    def _asset_path(self, filename: str) -> str:
        return os.path.join(self.sign_assets_dir, filename)

    def _resolve_word(self, word: str) -> List[str]:
        """Resolve a single word to one or more asset paths."""
        asset = self._word_to_asset.get(word)
        if asset:
            return [self._asset_path(asset)]

        if self.unknown_word_behavior == "spell":
            letter_paths = []
            for letter in word:
                letter_asset = self._word_to_asset.get(letter)
                if letter_asset:
                    letter_paths.append(self._asset_path(letter_asset))
            return letter_paths

        return []

    def map_text(self, text: str) -> List[str]:
        """Convert a transcribed sentence into an ordered list of asset paths.

        Args:
            text: The transcribed spoken sentence.

        Returns:
            Ordered list of file paths to display/play in sequence. Words
            without a mapping are handled per ``unknown_word_behavior``.
        """
        words = self._WORD_PATTERN.findall(text.lower())
        asset_sequence: List[str] = []
        for word in words:
            asset_sequence.extend(self._resolve_word(word))
        return asset_sequence
