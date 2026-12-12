"""Unit tests for Kannada number-to-words conversion and speaking-rate defaults."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai.tts.kn_numbers import number_to_kannada_words, verbalize_kannada_numbers
from ai.tts.mms_tts import default_speaking_rate


def test_required_numbers():
    assert number_to_kannada_words(0) == "ಸೊನ್ನೆ"
    assert number_to_kannada_words(11) == "ಹನ್ನೊಂದು"
    assert number_to_kannada_words(41) == "ನಲವತ್ತೊಂದು"
    assert number_to_kannada_words(70) == "ಎಪ್ಪತ್ತು"
    assert number_to_kannada_words(100) == "ನೂರು"


def test_larger_numbers():
    assert number_to_kannada_words(12345) == "ಹನ್ನೆರಡು ಸಾವಿರದ ಮುನ್ನೂರ ನಲವತ್ತೈದು"
    assert number_to_kannada_words(10_500_000) == "ಒಂದು ಕೋಟಿಯ ಐದು ಲಕ್ಷ"


def test_decimals():
    assert verbalize_kannada_numbers("3.14") == "ಮೂರು ದಶಾಂಶ ಒಂದು ನಾಲ್ಕು"
    assert verbalize_kannada_numbers("3.05") == "ಮೂರು ದಶಾಂಶ ಸೊನ್ನೆ ಐದು"


def test_hyphenated_numbers_do_not_guess_range():
    assert verbalize_kannada_numbers("11-4s ಮತ್ತು 2-6s") == "ಹನ್ನೊಂದು ನಾಲ್ಕುs ಮತ್ತು ಎರಡು ಆರುs"
    assert verbalize_kannada_numbers("11-4 ಮತ್ತು 2-6") == "ಹನ್ನೊಂದು ನಾಲ್ಕು ಮತ್ತು ಎರಡು ಆರು"
    assert verbalize_kannada_numbers("well-known") == "well-known"


def test_kannada_digits_and_sentence():
    assert verbalize_kannada_numbers("೪೧ ಚೆಂಡುಗಳು.") == "ನಲವತ್ತೊಂದು ಚೆಂಡುಗಳು."


def test_unsupported_formats_left_unchanged():
    assert verbalize_kannada_numbers("-5") == "-5"
    assert verbalize_kannada_numbers("1,000") == "1,000"
    assert verbalize_kannada_numbers("1/2") == "1/2"
    assert verbalize_kannada_numbers("1st") == "1st"
    assert verbalize_kannada_numbers("1.2.3") == "1.2.3"
    assert verbalize_kannada_numbers("1000000000") == "1000000000"


def test_default_speaking_rates():
    assert default_speaking_rate("kn") == 1.25
    assert default_speaking_rate("hi") == 1.0
    assert default_speaking_rate("fr") == 1.0
