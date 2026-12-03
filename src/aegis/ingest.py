"""Strict JSONL ingestion.  Anything malformed is quarantined, never passed."""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from .models import CallRecord, IngestIssue, SPEAKERS, Turn

_CALL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_AGENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

MAX_TURNS = 2000
MAX_TEXT_CHARS = 20_000
MAX_CALL_MS = 86_400_000
CLOCK_SKEW_MS = 5_000


@dataclass(frozen=True, slots=True)
class ParsedLine:
    record: CallRecord | None
    issue: IngestIssue | None


def _bad(line_number: int, call_id: str, reason: str) -> ParsedLine:
    return ParsedLine(record=None, issue=IngestIssue(line_number=line_number, call_id=call_id, reason=reason))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_started_at(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    if parsed.tzinfo is None:
        return False
    now = datetime.now(timezone.utc)
    return now - timedelta(days=3650) <= parsed <= now + timedelta(days=366)


def parse_line(line: str, line_number: int = 0) -> ParsedLine:
    try:
        raw = json.loads(line)
    except json.JSONDecodeError:
        return _bad(line_number, "", "invalid_json")
    if not isinstance(raw, dict):
        return _bad(line_number, "", "record_not_object")

    call_id = raw.get("call_id")
    if not isinstance(call_id, str) or not _CALL_ID_RE.match(call_id):
        return _bad(line_number, str(call_id)[:64], "invalid_call_id")
    agent_id = raw.get("agent_id")
    if not isinstance(agent_id, str) or not _AGENT_ID_RE.match(agent_id):
        return _bad(line_number, call_id, "invalid_agent_id")
    if not parse_started_at(raw.get("started_at")):
        return _bad(line_number, call_id, "invalid_started_at")
    duration_ms = raw.get("duration_ms")
    if not _is_int(duration_ms) or not 0 <= duration_ms <= MAX_CALL_MS:
        return _bad(line_number, call_id, "invalid_duration")
    declared = raw.get("declared", {})
    if not isinstance(declared, dict):
        return _bad(line_number, call_id, "invalid_declared_block")
    for key in ("recording", "two_party_consent", "ai_disclosure_required"):
        if key in declared and not isinstance(declared[key], bool):
            return _bad(line_number, call_id, f"invalid_declared_{key}")

    turns_raw = raw.get("turns")
    if not isinstance(turns_raw, list):
        return _bad(line_number, call_id, "turns_not_list")
    if len(turns_raw) > MAX_TURNS:
        return _bad(line_number, call_id, "too_many_turns")

    turns: list[Turn] = []
    previous_start = -1
    for position, item in enumerate(turns_raw):
        if not isinstance(item, dict):
            return _bad(line_number, call_id, f"turn_{position}_not_object")
        speaker = item.get("speaker")
        if speaker not in SPEAKERS:
            return _bad(line_number, call_id, f"turn_{position}_invalid_speaker")
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            return _bad(line_number, call_id, f"turn_{position}_invalid_text")
        if len(text) > MAX_TEXT_CHARS:
            return _bad(line_number, call_id, f"turn_{position}_text_too_long")
        start_ms = item.get("start_ms")
        end_ms = item.get("end_ms")
        if not _is_int(start_ms) or not _is_int(end_ms):
            return _bad(line_number, call_id, f"turn_{position}_invalid_timing")
        if not 0 <= start_ms <= end_ms:
            return _bad(line_number, call_id, f"turn_{position}_negative_timing")
        if end_ms > duration_ms + CLOCK_SKEW_MS:
            return _bad(line_number, call_id, f"turn_{position}_exceeds_duration")
        if start_ms < previous_start:
            return _bad(line_number, call_id, f"turn_{position}_out_of_order")
        previous_start = start_ms
        asr_conf = item.get("asr_conf", 1.0)
        if not _is_number(asr_conf) or not 0.0 <= float(asr_conf) <= 1.0:
            return _bad(line_number, call_id, f"turn_{position}_invalid_asr_conf")
        turns.append(
            Turn(
                speaker=speaker,
                text=text,
                start_ms=start_ms,
                end_ms=end_ms,
                asr_conf=float(asr_conf),
            )
        )

    return ParsedLine(
        record=CallRecord(
            call_id=call_id,
            agent_id=agent_id,
            started_at=str(raw["started_at"]),
            duration_ms=duration_ms,
            turns=tuple(turns),
            declared=declared,
            schema_version=str(raw.get("schema_version", "1.0")),
        ),
        issue=None,
    )


def open_text(path: str | Path):
    target = Path(path)
    if target.suffix == ".gz":
        return gzip.open(target, "rt", encoding="utf-8")
    return target.open("r", encoding="utf-8")


def iter_lines(path: str | Path) -> Iterator[tuple[int, str]]:
    with open_text(path) as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                yield line_number, line


def iter_calls(path: str | Path) -> Iterator[ParsedLine]:
    for line_number, line in iter_lines(path):
        yield parse_line(line, line_number)


def read_labels(path: str | Path) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    for line_number, line in iter_lines(path):
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"labels file line {line_number} is not valid JSON") from exc
        if not isinstance(item, dict) or not isinstance(item.get("call_id"), str):
            raise ValueError(f"labels file line {line_number} is malformed")
        labels[item["call_id"]] = item
    return labels
