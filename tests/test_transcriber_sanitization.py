"""Tests for transcription sanitization and anti-hallucination post-processing."""

from credo.preprocessing.transcriber import (
    is_degenerate_segment,
    parse_vtt_subtitles,
    sanitize_transcript_text,
)


def test_vtt_header_metadata_is_not_transcribed(tmp_path):
    vtt = tmp_path / "captions.vtt"
    vtt.write_text(
        "WEBVTT\nKind: captions\nLanguage: hi\n\n00:00:00.000 --> 00:00:02.000\nकम ऑन स्पीच\n",
        encoding="utf-8",
    )
    segments = parse_vtt_subtitles(vtt)
    assert segments[0].text == "कम ऑन स्पीच"


def test_sanitize_repeated_characters():
    # Urdu repeated characters
    raw_urdu = "میری نینg ڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈ"
    cleaned = sanitize_transcript_text(raw_urdu)
    assert "ڈڈڈڈ" not in cleaned
    assert "ڈڈ" in cleaned

    # Digit / letter repetition
    raw_digits = "hello 33333333333333 world"
    cleaned_digits = sanitize_transcript_text(raw_digits)
    assert "3333" not in cleaned_digits
    assert "33" in cleaned_digits


def test_sanitize_repeated_patterns():
    # Syllable loops like naiyayayayayayayay
    raw_loop = "Pyaar koi fatranj naiyayayayayayayayayayayayay"
    cleaned = sanitize_transcript_text(raw_loop)
    assert "yayayayayaya" not in cleaned


def test_sanitize_repeated_words():
    raw_words = "stop now now now now now please"
    cleaned = sanitize_transcript_text(raw_words)
    assert "now now now" not in cleaned
    assert "now now" in cleaned


def test_is_degenerate_segment():
    # Degenerate: low character entropy
    assert is_degenerate_segment("33333333333333333333333") is True
    assert is_degenerate_segment("ڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈڈ") is True
    assert is_degenerate_segment("   ") is True
    assert is_degenerate_segment("....") is True

    # Valid Hindi / English speech: normal character entropy
    assert is_degenerate_segment("यह हिंदी भाषा में वार्तालाप है।") is False
    assert is_degenerate_segment("Dil garden garden ho gaya hai") is False
    assert is_degenerate_segment("Tere neend ud gayi hai tera chain kho gaya hai") is False
