"""Unit tests for SignMapper."""

import json
import os

import pytest

from sign_speech_translator.speech_to_sign.sign_mapper import SignMapper


@pytest.fixture
def mapping_file(tmp_path):
    mapping = {
        "hello": "hello.mp4",
        "world": "world.mp4",
        "h": "letters/h.png",
        "i": "letters/i.png",
    }
    path = tmp_path / "sign_mapping.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(mapping, f)
    return str(path)


def test_map_text_resolves_known_words(mapping_file, tmp_path):
    mapper = SignMapper(mapping_file, str(tmp_path / "assets"), unknown_word_behavior="skip")

    result = mapper.map_text("Hello World")

    assert result == [
        os.path.join(str(tmp_path / "assets"), "hello.mp4"),
        os.path.join(str(tmp_path / "assets"), "world.mp4"),
    ]


def test_map_text_spells_unknown_word(mapping_file, tmp_path):
    mapper = SignMapper(mapping_file, str(tmp_path / "assets"), unknown_word_behavior="spell")

    result = mapper.map_text("hi")

    assert result == [
        os.path.join(str(tmp_path / "assets"), "letters/h.png"),
        os.path.join(str(tmp_path / "assets"), "letters/i.png"),
    ]


def test_map_text_skips_unknown_word_when_configured(mapping_file, tmp_path):
    mapper = SignMapper(mapping_file, str(tmp_path / "assets"), unknown_word_behavior="skip")

    result = mapper.map_text("xyz")

    assert result == []


def test_missing_mapping_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        SignMapper(str(tmp_path / "missing.json"), str(tmp_path / "assets"))
