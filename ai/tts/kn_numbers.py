"""Kannada number-to-words conversion for MMS-TTS speech and CER reference normalization.

Supported formats:
- Non-negative integers 0 through 999,999,999 (ASCII 0-9 and Kannada ೦-೯ digits),
  formatted using the Indian numbering system (ಸಾವಿರ, ಲಕ್ಷ, ಕೋಟಿ).
- Non-negative decimals with `.` (e.g., 3.14 -> ಮೂರು ದಶಾಂಶ ಒಂದು ನಾಲ್ಕು).
- Hyphens directly between digits (e.g., 11-4 or 11-4s) are replaced with a space so each
  number is spoken separately without guessing range or subtraction semantics.

Unsupported formats (left unchanged):
- Negative numbers (e.g., -5), comma-grouped numbers (e.g., 1,000), fractions (1/2),
  ordinals (1st, 2nd), version/IP strings (1.2.3), and integers >= 1,000,000,000.
"""
from __future__ import annotations

import re

_KN_TO_ASCII = str.maketrans("೦೧೨೩೪೫೬೭೮೯", "0123456789")

_UNITS = (
    "ಸೊನ್ನೆ",
    "ಒಂದು",
    "ಎರಡು",
    "ಮೂರು",
    "ನಾಲ್ಕು",
    "ಐದು",
    "ಆರು",
    "ಏಳು",
    "ಎಂಟು",
    "ಒಂಬತ್ತು",
)

_TEENS = (
    "ಹತ್ತು",
    "ಹನ್ನೊಂದು",
    "ಹನ್ನೆರಡು",
    "ಹದಿಮೂರು",
    "ಹದಿನಾಲ್ಕು",
    "ಹದಿನೈದು",
    "ಹದಿನಾರು",
    "ಹದಿನೇಳು",
    "ಹದಿನೆಂಟು",
    "ಹತ್ತೊಂಬತ್ತು",
)

_TENS_EXACT = {
    2: "ಇಪ್ಪತ್ತು",
    3: "ಮೂವತ್ತು",
    4: "ನಲವತ್ತು",
    5: "ಐವತ್ತು",
    6: "ಅರವತ್ತು",
    7: "ಎಪ್ಪತ್ತು",
    8: "ಎಂಬತ್ತು",
    9: "ತೊಂಬತ್ತು",
}

_TENS_PREFIX = {
    2: "ಇಪ್ಪತ್ತ",
    3: "ಮೂವತ್ತ",
    4: "ನಲವತ್ತ",
    5: "ಐವತ್ತ",
    6: "ಅರವತ್ತ",
    7: "ಎಪ್ಪತ್ತ",
    8: "ಎಂಬತ್ತ",
    9: "ತೊಂಬತ್ತ",
}

_UNIT_SUFFIXES = {
    1: "ೊಂದು",
    2: "ೆರಡು",
    3: "ಮೂರು",
    4: "ನಾಲ್ಕು",
    5: "ೈದು",
    6: "ಾರು",
    7: "ೇಳು",
    8: "ೆಂಟು",
    9: "ೊಂಬತ್ತು",
}

_HUNDREDS_EXACT = {
    1: "ನೂರು",
    2: "ಇನ್ನೂರು",
    3: "ಮುನ್ನೂರು",
    4: "ನಾನೂರು",
    5: "ಐನೂರು",
    6: "ಆರುನೂರು",
    7: "ಏಳುನೂರು",
    8: "ಎಂಟುನೂರು",
    9: "ಒಂಬೈನೂರು",
}

_HUNDREDS_PREFIX = {
    1: "ನೂರಾ",
    2: "ಇನ್ನೂರ",
    3: "ಮುನ್ನೂರ",
    4: "ನಾನೂರ",
    5: "ಐನೂರ",
    6: "ಆರುನೂರ",
    7: "ಏಳುನೂರ",
    8: "ಎಂಟುನೂರ",
    9: "ಒಂಬೈನೂರ",
}

_DIGIT_HYPHEN_RE = re.compile(r"(?<=[0-9\u0ce6-\u0cef])-(?=[0-9\u0ce6-\u0cef])")
_NUMBER_RE = re.compile(
    r"(?<![,\w./-])([0-9\u0ce6-\u0cef]+(?:\.[0-9\u0ce6-\u0cef]+)?)"
    r"(?![,\d\u0ce6-\u0cef/])(?!\.[0-9\u0ce6-\u0cef])(?!st\b|nd\b|rd\b|th\b)",
    re.IGNORECASE,
)


def _below_100(n: int) -> str:
    if n < 10:
        return _UNITS[n]
    if n < 20:
        return _TEENS[n - 10]
    tens, unit = divmod(n, 10)
    if unit == 0:
        return _TENS_EXACT[tens]
    return f"{_TENS_PREFIX[tens]}{_UNIT_SUFFIXES[unit]}"


def _below_1000(n: int) -> str:
    if n < 100:
        return _below_100(n)
    hundreds, rem = divmod(n, 100)
    if rem == 0:
        return _HUNDREDS_EXACT[hundreds]
    return f"{_HUNDREDS_PREFIX[hundreds]} {_below_100(rem)}"


def _below_100_000(n: int) -> str:
    if n < 1000:
        return _below_1000(n)
    thousands, rem = divmod(n, 1000)
    prefix = f"{_below_100(thousands)} ಸಾವಿರ"
    if rem == 0:
        return prefix
    return f"{prefix}ದ {_below_1000(rem)}"


def _below_10_000_000(n: int) -> str:
    if n < 100_000:
        return _below_100_000(n)
    lakhs, rem = divmod(n, 100_000)
    prefix = f"{_below_100(lakhs)} ಲಕ್ಷ"
    if rem == 0:
        return prefix
    return f"{prefix}ದ {_below_100_000(rem)}"


def number_to_kannada_words(n: int) -> str:
    """Convert an integer in [0, 999_999_999] to Kannada words."""
    if n < 0 or n >= 1_000_000_000:
        raise ValueError(f"Unsupported integer out of range [0, 999_999_999]: {n}")
    if n < 10_000_000:
        return _below_10_000_000(n)
    crores, rem = divmod(n, 10_000_000)
    prefix = f"{_below_100(crores)} ಕೋಟಿ"
    if rem == 0:
        return prefix
    return f"{prefix}ಯ {_below_10_000_000(rem)}"


def verbalize_kannada_numbers(text: str) -> str:
    """Replace supported numeric tokens in Kannada text with spoken Kannada words."""
    if not text:
        return text

    separated = _DIGIT_HYPHEN_RE.sub(" ", text)

    def _replace(match: re.Match[str]) -> str:
        raw = match.group(1)
        ascii_num = raw.translate(_KN_TO_ASCII)
        if "." in ascii_num:
            whole_str, frac_str = ascii_num.split(".", 1)
            whole_val = int(whole_str)
            if whole_val >= 1_000_000_000:
                return raw
            frac_words = " ".join(_UNITS[int(d)] for d in frac_str)
            return f"{number_to_kannada_words(whole_val)} ದಶಾಂಶ {frac_words}"
        val = int(ascii_num)
        if val >= 1_000_000_000:
            return raw
        return number_to_kannada_words(val)

    return _NUMBER_RE.sub(_replace, separated)
