"""Property-based invariants for parsers, redaction and hashing."""

from __future__ import annotations

import json

from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.detectors import find_phrases
from aegis.ingest import parse_line
from aegis.models import canonical_json
from aegis.pii import contains_valid_pii, redact_text
from aegis.policy import parse_policy


@settings(max_examples=120, deadline=None)
@given(st.text(max_size=512))
def test_parse_line_never_raises(text: str) -> None:
    parsed = parse_line(text, 1)
    assert parsed.record is None or parsed.record.call_id


@settings(max_examples=120, deadline=None)
@given(st.text(max_size=512))
def test_redaction_is_idempotent_and_removes_valid_pii(text: str) -> None:
    once, counts = redact_text(text)
    twice, counts_again = redact_text(once)
    assert once == twice
    assert counts_again == {}
    assert not contains_valid_pii(once)
    assert sum(counts.values()) >= 0


@settings(max_examples=80, deadline=None)
@given(st.text(max_size=256))
def test_phrase_scanner_is_total(text: str) -> None:
    phrases = ("guaranteed returns", "i am a human", "otp", "act now")
    matches = list(find_phrases(text, phrases))
    assert all(match.start() <= match.end() for match in matches)


@settings(max_examples=80, deadline=None)
@given(
    st.dictionaries(
        st.text(min_size=1, max_size=12),
        st.one_of(st.integers(), st.text(max_size=20), st.booleans(), st.none()),
        max_size=8,
    )
)
def test_canonical_json_is_order_independent(values: dict) -> None:
    reversed_values = dict(reversed(list(values.items())))
    assert canonical_json(values) == canonical_json(reversed_values)
    assert json.loads(canonical_json(values)) == values


def test_policy_hash_is_rule_order_independent() -> None:
    import tomllib
    from pathlib import Path

    document = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "policies" / "default.toml").read_text(encoding="utf-8")
    )
    baseline = parse_policy(document)
    document["rules"] = list(reversed(document["rules"]))
    assert parse_policy(document).sha256 == baseline.sha256
