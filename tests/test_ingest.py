"""Strict JSONL ingestion: malformed input must be quarantined, never passed."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from aegis.ingest import MAX_CALL_MS, parse_line, read_labels


def _base(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "schema_version": "1.0",
        "call_id": "call-1",
        "agent_id": "agent_017",
        "started_at": "2026-11-01T10:00:00Z",
        "duration_ms": 5000,
        "declared": {"recording": False, "two_party_consent": False, "ai_disclosure_required": True},
        "turns": [
            {"speaker": "agent", "text": "Hello, I am an AI assistant.", "start_ms": 0, "end_ms": 1200, "asr_conf": 0.95},
            {"speaker": "caller", "text": "Hi.", "start_ms": 1400, "end_ms": 2000, "asr_conf": 0.90},
        ],
    }
    record.update(overrides)
    return record


def _parse(record: object) -> object:
    return parse_line(json.dumps(record), 1)


def test_valid_record_round_trips() -> None:
    parsed = _parse(_base())
    assert parsed.issue is None
    assert parsed.record is not None
    assert parsed.record.call_id == "call-1"
    assert [turn.speaker for turn in parsed.record.turns] == ["agent", "caller"]
    assert parsed.record.declared["ai_disclosure_required"] is True


def test_timestamp_must_be_timezone_aware_and_plausible() -> None:
    assert _parse(_base(started_at="2026-11-01T10:00:00")).issue.reason == "invalid_started_at"
    assert _parse(_base(started_at="not-a-date")).issue.reason == "invalid_started_at"
    assert _parse(_base(started_at="1990-01-01T00:00:00Z")).issue.reason == "invalid_started_at"
    assert _parse(_base(started_at="2099-01-01T00:00:00Z")).issue.reason == "invalid_started_at"


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ({"call_id": ""}, "invalid_call_id"),
        ({"call_id": "bad id"}, "invalid_call_id"),
        ({"call_id": None}, "invalid_call_id"),
        ({"agent_id": ""}, "invalid_agent_id"),
        ({"agent_id": "bad agent"}, "invalid_agent_id"),
        ({"duration_ms": -1}, "invalid_duration"),
        ({"duration_ms": MAX_CALL_MS + 1}, "invalid_duration"),
        ({"duration_ms": True}, "invalid_duration"),
        ({"duration_ms": "5000"}, "invalid_duration"),
        ({"declared": []}, "invalid_declared_block"),
        ({"declared": {"recording": "yes"}}, "invalid_declared_recording"),
        ({"turns": {}}, "turns_not_list"),
        ({"turns": []}, None),
    ],
)
def test_field_validation(mutation: dict[str, object], reason: str | None) -> None:
    parsed = _parse(_base(**mutation))
    if reason is None:
        assert parsed.issue is None and parsed.record is not None
    else:
        assert parsed.issue is not None
        assert parsed.issue.reason == reason


@pytest.mark.parametrize(
    ("turn", "reason"),
    [
        ({"speaker": "robot", "text": "hi", "start_ms": 0, "end_ms": 100}, "turn_0_invalid_speaker"),
        ({"speaker": "agent", "text": "   ", "start_ms": 0, "end_ms": 100}, "turn_0_invalid_text"),
        ({"speaker": "agent", "text": 7, "start_ms": 0, "end_ms": 100}, "turn_0_invalid_text"),
        ({"speaker": "agent", "text": "hi", "start_ms": -1, "end_ms": 100}, "turn_0_negative_timing"),
        ({"speaker": "agent", "text": "hi", "start_ms": 200, "end_ms": 100}, "turn_0_negative_timing"),
        ({"speaker": "agent", "text": "hi", "start_ms": 0, "end_ms": 10_001}, "turn_0_exceeds_duration"),
        ({"speaker": "agent", "text": "hi", "start_ms": 0, "end_ms": 100, "asr_conf": 1.5}, "turn_0_invalid_asr_conf"),
        ({"speaker": "agent", "text": "hi", "start_ms": 0, "end_ms": 100, "asr_conf": True}, "turn_0_invalid_asr_conf"),
    ],
)
def test_turn_validation(turn: dict[str, object], reason: str) -> None:
    parsed = _parse(_base(turns=[turn]))
    assert parsed.issue is not None
    assert parsed.issue.reason == reason


def test_turns_must_be_non_decreasing() -> None:
    turns = [
        {"speaker": "agent", "text": "first", "start_ms": 600, "end_ms": 700},
        {"speaker": "caller", "text": "second", "start_ms": 100, "end_ms": 200},
    ]
    parsed = _parse(_base(turns=turns))
    assert parsed.issue.reason == "turn_1_out_of_order"


def test_text_length_limit() -> None:
    turn = {"speaker": "agent", "text": "x" * 20_001, "start_ms": 0, "end_ms": 100}
    parsed = _parse(_base(turns=[turn]))
    assert parsed.issue.reason == "turn_0_text_too_long"


@pytest.mark.parametrize("line", ["{not json", "[]", '"hello"', "null"])
def test_malformed_json_is_quarantined_not_raised(line: str) -> None:
    parsed = parse_line(line, 9)
    assert parsed.record is None
    assert parsed.issue is not None
    assert parsed.issue.line_number == 9


def test_read_labels_rejects_malformed_labels(tmp_path) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_text('{"call_id": "a", "breach": true}\n', encoding="utf-8")
    assert read_labels(path)["a"]["breach"] is True
    path.write_text("{oops\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_labels(path)
    path.write_text('{"breach": true}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        read_labels(path)
