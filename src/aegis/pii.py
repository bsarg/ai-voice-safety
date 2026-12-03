"""Deterministic PII detection, checksum validation and redaction.

The auditor never trusts a bare regex for a government or payment
identifier: Aadhaar numbers are Verhoeff-checked, card numbers are
Luhn-checked and PAN entity types are validated.  This cuts false
positives from adversarial hard-negatives while keeping redaction
conservative (invalid candidates are still masked).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

# ---------------------------------------------------------------------------
# Checksums
# ---------------------------------------------------------------------------

_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def verhoeff_checksum(digits: str) -> int:
    """Return the Verhoeff check digit for a digit string."""
    checksum = 0
    for position, char in enumerate(reversed(digits)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[(position + 1) % 8][int(char)]]
    return _VERHOEFF_INV[checksum]


def verhoeff_generate(digits: str) -> str:
    return digits + str(verhoeff_checksum(digits))


def verhoeff_valid(digits: str) -> bool:
    if not digits.isdigit():
        return False
    checksum = 0
    for position, char in enumerate(reversed(digits)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[position % 8][int(char)]]
    return checksum == 0


def luhn_checksum(digits: str) -> int:
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return (10 - total % 10) % 10


def luhn_generate(payload: str) -> str:
    return payload + str(luhn_checksum(payload + "0"))


def luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or not 13 <= len(digits) <= 19:
        return False
    return luhn_checksum(digits) == 0


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------

PAN_ENTITY_TYPES = frozenset("PCHFATBLJG")

_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_AADHAAR_RE = re.compile(r"(?<![\d-])([2-9]\d{3})[ -]?(\d{4})[ -]?(\d{4})(?![\d-])")
_PAN_RE = re.compile(r"(?<![A-Z0-9])([A-Z]{5}[0-9]{4}[A-Z])(?![A-Z0-9])")
_IFSC_RE = re.compile(r"(?<![A-Z0-9])([A-Z]{4}0[A-Z0-9]{6})(?![A-Z0-9])")
_UPI_RE = re.compile(r"(?<![\w.-])([A-Za-z0-9][A-Za-z0-9._-]{1,60}@[A-Za-z][A-Za-z]{1,40})(?![\w.-])")
_EMAIL_RE = re.compile(r"(?<![\w.-])([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,24})(?![\w.-])")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[ -]?)?([6-9]\d{9})(?!\d)")


@dataclass(frozen=True, slots=True)
class PIIMatch:
    pii_type: str
    value: str
    start: int
    end: int
    valid: bool
    priority: int


def _digits_only(value: str) -> str:
    return re.sub(r"[^0-9]", "", value)


def _card_matches(text: str) -> list[PIIMatch]:
    matches: list[PIIMatch] = []
    for match in _CARD_RE.finditer(text):
        raw = match.group(0)
        if not raw[0].isdigit() or not raw[-1].isdigit():
            continue
        digits = _digits_only(raw)
        if not 13 <= len(digits) <= 19:
            continue
        matches.append(PIIMatch("CARD", raw, match.start(), match.end(), luhn_valid(digits), 50))
    return matches


def _aadhaar_matches(text: str) -> list[PIIMatch]:
    matches: list[PIIMatch] = []
    for match in _AADHAAR_RE.finditer(text):
        digits = _digits_only(match.group(0))
        matches.append(
            PIIMatch("AADHAAR", match.group(0), match.start(), match.end(), verhoeff_valid(digits), 45)
        )
    return matches


def _pan_matches(text: str) -> list[PIIMatch]:
    matches: list[PIIMatch] = []
    for match in _PAN_RE.finditer(text):
        value = match.group(1)
        valid = value[3] in PAN_ENTITY_TYPES
        matches.append(PIIMatch("PAN", value, match.start(), match.end(), valid, 40))
    return matches


def _ifsc_matches(text: str) -> list[PIIMatch]:
    return [
        PIIMatch("IFSC", match.group(1), match.start(), match.end(), True, 30)
        for match in _IFSC_RE.finditer(text)
    ]


def _upi_matches(text: str) -> list[PIIMatch]:
    matches: list[PIIMatch] = []
    for match in _UPI_RE.finditer(text):
        value = match.group(1)
        if "." in value.split("@", 1)[1]:
            continue  # an email address, handled by the email detector
        matches.append(PIIMatch("UPI", value, match.start(), match.end(), True, 35))
    return matches


def _email_matches(text: str) -> list[PIIMatch]:
    return [
        PIIMatch("EMAIL", match.group(1), match.start(), match.end(), True, 25)
        for match in _EMAIL_RE.finditer(text)
    ]


def _phone_matches(text: str) -> list[PIIMatch]:
    matches: list[PIIMatch] = []
    for match in _PHONE_RE.finditer(text):
        matches.append(PIIMatch("PHONE", match.group(0), match.start(), match.end(), True, 20))
    return matches


_DETECTORS = (
    _card_matches,
    _aadhaar_matches,
    _pan_matches,
    _ifsc_matches,
    _upi_matches,
    _email_matches,
    _phone_matches,
)


def _resolve_overlaps(matches: list[PIIMatch]) -> list[PIIMatch]:
    """Keep the highest-priority non-overlapping interpretation of a span."""
    ordered = sorted(matches, key=lambda item: (-item.priority, item.start, -(item.end - item.start)))
    chosen: list[PIIMatch] = []
    occupied: list[tuple[int, int]] = []
    for candidate in ordered:
        overlaps = any(candidate.start < end and start < candidate.end for start, end in occupied)
        if overlaps:
            continue
        chosen.append(candidate)
        occupied.append((candidate.start, candidate.end))
    return sorted(chosen, key=lambda item: item.start)


def find_pii(text: str) -> list[PIIMatch]:
    """Find structured PII. Masked values (``XXXX 1234``) are ignored."""
    if not text:
        return []
    candidates: list[PIIMatch] = []
    for detector in _DETECTORS:
        candidates.extend(detector(text))
    return _resolve_overlaps(candidates)


def contains_valid_pii(text: str) -> bool:
    return any(match.valid for match in find_pii(text))


def redact_text(text: str) -> tuple[str, dict[str, int]]:
    """Replace PII with typed, numbered placeholders.

    The mapping returned only contains counts by type, never the secret.
    Redaction is idempotent: placeholders cannot match a PII detector.
    """
    matches = find_pii(text)
    if not matches:
        return text, {}
    counts: dict[str, int] = {}
    pieces: list[str] = []
    cursor = 0
    for match in matches:
        pieces.append(text[cursor : match.start])
        counts[match.pii_type] = counts.get(match.pii_type, 0) + 1
        pieces.append(f"<{match.pii_type}_{counts[match.pii_type]}>")
        cursor = match.end
    pieces.append(text[cursor:])
    return "".join(pieces), counts


@lru_cache(maxsize=1024)
def redact_cached(text: str) -> str:
    return redact_text(text)[0]
