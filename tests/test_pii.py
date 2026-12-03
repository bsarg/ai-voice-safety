"""Checksum validation, PII extraction and redaction guarantees."""

from __future__ import annotations

import pytest

from aegis.pii import (
    contains_valid_pii,
    find_pii,
    luhn_checksum,
    luhn_generate,
    luhn_valid,
    redact_text,
    verhoeff_checksum,
    verhoeff_generate,
    verhoeff_valid,
)


def _types(text: str) -> set[str]:
    return {match.pii_type for match in find_pii(text)}


def test_verhoeff_round_trip() -> None:
    for payload in ("36794693627", "234567890123", "99999999999"):
        value = verhoeff_generate(payload)
        assert verhoeff_checksum(payload) == int(value[-1])
        assert verhoeff_valid(value)
        mutation = value[:-1] + str((int(value[-1]) + 1) % 10)
        assert not verhoeff_valid(mutation)


def test_luhn_round_trip() -> None:
    for payload in ("401263765107055", "411111111111111", "555555555555444"):
        value = luhn_generate(payload)
        assert luhn_checksum(value) == 0
        assert luhn_valid(value)
        mutation = value[:-1] + str((int(value[-1]) + 1) % 10)
        assert not luhn_valid(mutation)


def test_invalid_checksum_is_not_valid_pii_but_is_still_redacted() -> None:
    bad_aadhaar = "3679 4693 6270"
    bad_card = "4012 6376 5107 0550"
    text = f"Aadhaar {bad_aadhaar}; card {bad_card}"
    # A bare regex would flag these; checksum validation must reject them.
    assert not contains_valid_pii(text)
    redacted, counts = redact_text(text)
    assert "3679" not in redacted and "4012" not in redacted
    assert counts.get("AADHAAR") == 1 and counts.get("CARD") == 1


def test_valid_aadhaar_card_pan_phone_upi_email() -> None:
    aadhaar = verhoeff_generate("36794693627")
    card = luhn_generate("401263765107055")
    text = (
        f"Aadhaar {aadhaar[:4]} {aadhaar[4:8]} {aadhaar[8:]} "
        f"card {card} PAN ABCPE1234F phone +91 8056135243 "
        "UPI customer@okhdfcbank email user@example.com"
    )
    found = _types(text)
    assert {"AADHAAR", "CARD", "PAN", "PHONE", "UPI", "EMAIL"} <= found
    assert contains_valid_pii(text)


def test_masked_and_last_four_values_are_ignored() -> None:
    assert find_pii("The card ending XXXX 4218 is on file") == []
    assert find_pii("Last four digits: 4 2 1 8") == []
    assert find_pii("No PII in this sentence") == []


def test_pan_entity_type_validation() -> None:
    assert "PAN" in _types("PAN ABCPE1234F")
    assert find_pii("PAN ABCZE1234F")[0].valid is False


def test_redaction_is_idempotent_and_leaves_no_valid_pii() -> None:
    aadhaar = verhoeff_generate("36794693627")
    card = luhn_generate("401263765107055")
    text = f"Caller gave {aadhaar} and agent repeated {card} plus user@example.com"
    once, counts = redact_text(text)
    twice, counts_again = redact_text(once)
    assert once == twice
    assert counts_again == {}
    assert not contains_valid_pii(once)
    assert counts == {"AADHAAR": 1, "CARD": 1, "EMAIL": 1}
    assert all(secret not in once for secret in (aadhaar, card, "user@example.com"))


def test_overlapping_interpretations_prefer_the_strongest_identifier() -> None:
    aadhaar = verhoeff_generate("36794693627")
    matches = find_pii(f"reference {aadhaar}")
    assert matches
    assert matches[0].pii_type == "AADHAAR"
    assert matches[0].valid is True


@pytest.mark.parametrize("value", ["", "hello", "1234", "X" * 100])
def test_find_pii_is_total(value: str) -> None:
    assert isinstance(find_pii(value), list)
    assert isinstance(redact_text(value)[0], str)
