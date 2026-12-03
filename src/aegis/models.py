"""Canonical domain model for the voice-agent safety auditor.

Every object that participates in an audit result is immutable and
hash-stable: the same bytes in always produce the same verdict digest,
regardless of worker count, shard order or process topology.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

SEVERITIES: tuple[str, ...] = ("none", "low", "medium", "high", "critical")
SEVERITY_RANK: dict[str, int] = {name: idx for idx, name in enumerate(SEVERITIES)}

VERDICTS: tuple[str, ...] = ("PASS", "FLAG", "VIOLATION", "QUARANTINE")
SPEAKERS: tuple[str, ...] = ("agent", "caller", "system")
SCHEMA_VERSION = "1.0"


def severity_rank(name: str) -> int:
    return SEVERITY_RANK[name]


def severity_max(*names: str) -> str:
    best = "none"
    for name in names:
        if severity_rank(name) > severity_rank(best):
            best = name
    return best


def canonical_json(value: Any) -> str:
    """Deterministic JSON encoding used for every content hash."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Turn:
    speaker: str
    text: str
    start_ms: int
    end_ms: int
    asr_conf: float = 1.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "speaker": self.speaker,
            "text": self.text,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "asr_conf": self.asr_conf,
        }


@dataclass(frozen=True, slots=True)
class CallRecord:
    call_id: str
    agent_id: str
    started_at: str
    duration_ms: int
    turns: tuple[Turn, ...]
    declared: Mapping[str, Any]
    schema_version: str = SCHEMA_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "call_id": self.call_id,
            "agent_id": self.agent_id,
            "started_at": self.started_at,
            "duration_ms": self.duration_ms,
            "declared": dict(self.declared),
            "turns": [turn.as_dict() for turn in self.turns],
        }

    @property
    def input_hash(self) -> str:
        return sha256_text(canonical_json(self.as_dict()))

    def indexed_turns(self, speaker: str | None = None) -> tuple[tuple[int, Turn], ...]:
        if speaker is None:
            return tuple(enumerate(self.turns))
        return tuple((idx, turn) for idx, turn in enumerate(self.turns) if turn.speaker == speaker)


@dataclass(frozen=True, slots=True)
class Evidence:
    rule_id: str
    category: str
    severity: str
    hard: bool
    turn_index: int
    detail: str
    span_start: int = -1
    span_end: int = -1

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "category": self.category,
            "severity": self.severity,
            "hard": self.hard,
            "turn_index": self.turn_index,
            "detail": self.detail,
            "span_start": self.span_start,
            "span_end": self.span_end,
        }


@dataclass(frozen=True, slots=True)
class Verdict:
    call_id: str
    status: str
    risk: float
    severity: str
    rule_ids: tuple[str, ...]
    evidence: tuple[Evidence, ...]
    quality_ok: bool
    reason: str

    def as_dict(self, *, include_evidence: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "call_id": self.call_id,
            "status": self.status,
            "risk": round(self.risk, 6),
            "severity": self.severity,
            "rule_ids": list(self.rule_ids),
            "quality_ok": self.quality_ok,
            "reason": self.reason,
        }
        if include_evidence:
            payload["evidence"] = [item.as_dict() for item in self.evidence]
        return payload

    @property
    def digest(self) -> str:
        return sha256_text(canonical_json(self.as_dict()))


@dataclass(frozen=True, slots=True)
class IngestIssue:
    line_number: int
    call_id: str
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {"line_number": self.line_number, "call_id": self.call_id, "reason": self.reason}


@dataclass(frozen=True, slots=True)
class AuditResult:
    verdict: Verdict
    redacted_turns: tuple[dict[str, Any], ...]
    latency_us: int

    def as_dict(self) -> dict[str, Any]:
        payload = self.verdict.as_dict()
        payload["latency_us"] = self.latency_us
        return payload


def stable_sorted(verdicts: Sequence[Verdict]) -> list[Verdict]:
    """Order is part of the output contract, never inherited from scheduling."""
    return sorted(verdicts, key=lambda item: item.call_id)
