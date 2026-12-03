"""Bounded, exactly-once audit pipeline.

- malformed records become synthetic QUARANTINE verdicts (never dropped)
- duplicate call IDs are audited once and counted (no double-audit)
- worker count is a performance knob, never a correctness knob
- outputs are sorted by call_id so file diffs are stable
"""

from __future__ import annotations

import hashlib
import multiprocessing
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .detectors import run_detectors
from .engine import AuditEngine, EngineError
from .ingest import parse_line
from .models import CallRecord, Verdict, canonical_json, sha256_text
from .pii import find_pii
from .policy import Policy
from .scoring import CalibrationModel

_WORKER_ENGINE: AuditEngine | None = None


def _init_worker(policy: Policy, model: CalibrationModel) -> None:
    global _WORKER_ENGINE
    _WORKER_ENGINE = AuditEngine(policy=policy, model=model)


def _audit_chunk(records: Sequence[CallRecord]) -> list[tuple[Verdict, tuple[dict[str, Any], ...], int]]:
    if _WORKER_ENGINE is None:  # pragma: no cover - defensive
        raise EngineError("worker engine not initialised")
    results = []
    for record in records:
        outcome = _WORKER_ENGINE.audit(record)
        results.append((outcome.verdict, outcome.redacted_turns, outcome.latency_us))
    return results


@dataclass(slots=True)
class RunResult:
    verdicts: list[dict[str, Any]]
    redacted: dict[str, tuple[dict[str, Any], ...]]
    issues: list[dict[str, Any]]
    duplicates: int
    input_lines: int
    input_sha256: str
    wall_seconds: float
    latencies_us: list[int]

    @property
    def verdict_map(self) -> dict[str, dict[str, Any]]:
        return {item["call_id"]: item for item in self.verdicts}


def _chunks(records: Iterable[CallRecord], size: int) -> Iterable[list[CallRecord]]:
    chunk: list[CallRecord] = []
    for record in records:
        chunk.append(record)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _run_chunks(
    records: Sequence[CallRecord],
    policy: Policy,
    model: CalibrationModel,
    workers: int,
    chunk_size: int,
) -> list[tuple[Verdict, tuple[dict[str, Any], ...], int]]:
    if workers <= 1 or len(records) < chunk_size:
        engine = AuditEngine(policy=policy, model=model)
        outcomes: list[tuple[Verdict, tuple[dict[str, Any], ...], int]] = []
        for record in records:
            outcome = engine.audit(record)
            outcomes.append((outcome.verdict, outcome.redacted_turns, outcome.latency_us))
        return outcomes

    try:
        context = multiprocessing.get_context("fork")
    except ValueError:  # pragma: no cover - Windows
        context = multiprocessing.get_context("spawn")
    results: list[tuple[Verdict, tuple[dict[str, Any], ...], int]] = []
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_init_worker,
        initargs=(policy, model),
    ) as executor:
        pending: deque[Any] = deque()
        max_in_flight = max(2, workers * 2)
        for chunk in _chunks(records, chunk_size):
            pending.append(executor.submit(_audit_chunk, chunk))
            if len(pending) >= max_in_flight:
                results.extend(pending.popleft().result())
        while pending:
            results.extend(pending.popleft().result())
    return results


def audit_records(
    records: Sequence[CallRecord],
    policy: Policy,
    model: CalibrationModel,
    *,
    workers: int = 1,
    chunk_size: int = 256,
) -> dict[str, Verdict]:
    """Audit parsed records and return a call_id-indexed verdict map."""
    outcomes = _run_chunks(records, policy, model, workers, chunk_size)
    return {verdict.call_id: verdict for verdict, _redacted, _latency in outcomes}


def audit_file(
    input_path: str | Path,
    policy: Policy,
    model: CalibrationModel,
    *,
    verdicts_path: str | Path,
    redacted_path: str | Path | None = None,
    issues_path: str | Path | None = None,
    workers: int = 1,
    chunk_size: int = 256,
    max_in_flight: int | None = None,
) -> RunResult:
    del max_in_flight  # bounded by workers*2 inside _run_chunks
    started = time.perf_counter()
    hasher = hashlib.sha256()
    records: list[CallRecord] = []
    issues: list[dict[str, Any]] = []
    synthetic: list[dict[str, Any]] = []
    seen: set[str] = set()
    duplicates = 0
    input_lines = 0
    with Path(input_path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            input_lines += 1
            hasher.update(line.encode("utf-8"))
            parsed = parse_line(line, line_number)
            if parsed.record is not None and parsed.record.call_id in seen:
                duplicates += 1
                issues.append(
                    {
                        "line_number": line_number,
                        "call_id": parsed.record.call_id,
                        "reason": "duplicate_call_id",
                    }
                )
                continue
            if parsed.record is None:
                assert parsed.issue is not None
                issues.append(parsed.issue.as_dict())
                synthetic.append(
                    {
                        "call_id": f"__invalid_{line_number:08d}",
                        "status": "QUARANTINE",
                        "risk": 0.0,
                        "severity": "none",
                        "rule_ids": [],
                        "evidence": [],
                        "quality_ok": False,
                        "reason": f"ingest:{parsed.issue.reason}",
                    }
                )
                continue
            seen.add(parsed.record.call_id)
            records.append(parsed.record)

    outcomes = _run_chunks(records, policy, model, workers, chunk_size)
    verdicts = [verdict.as_dict() for verdict, _redacted, _latency in outcomes] + synthetic
    verdicts.sort(key=lambda item: item["call_id"])
    latencies = [latency for _verdict, _redacted, latency in outcomes]
    redacted = {verdict.call_id: redacted_turns for verdict, redacted_turns, _latency in outcomes}

    verdict_target = Path(verdicts_path)
    verdict_target.parent.mkdir(parents=True, exist_ok=True)
    with verdict_target.open("w", encoding="utf-8") as handle:
        for item in verdicts:
            handle.write(json_dumps(item) + "\n")
    if redacted_path is not None:
        target = Path(redacted_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for call_id in sorted(redacted):
                handle.write(
                    json_dumps({"call_id": call_id, "turns": list(redacted[call_id])}) + "\n"
                )
    if issues_path is not None:
        target = Path(issues_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for item in issues:
                handle.write(json_dumps(item) + "\n")

    return RunResult(
        verdicts=verdicts,
        redacted=redacted,
        issues=issues,
        duplicates=duplicates,
        input_lines=input_lines,
        input_sha256=hasher.hexdigest(),
        wall_seconds=time.perf_counter() - started,
        latencies_us=latencies,
    )


def json_dumps(value: Any) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def verify_run(
    result: RunResult,
    *,
    policy: Policy,
    model: CalibrationModel,
    expected_labels: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Mechanical verification of the system invariants over a run."""
    identifiers = [item["call_id"] for item in result.verdicts]
    unique_ids = len(identifiers) == len(set(identifiers))
    hard_pass = [
        item["call_id"]
        for item in result.verdicts
        if item["status"] == "PASS" and any(ev.get("hard") for ev in item.get("evidence", []))
    ]
    valid_statuses = all(
        item["status"] in {"PASS", "FLAG", "VIOLATION", "QUARANTINE"} for item in result.verdicts
    )
    leaked_turns: list[str] = []
    for call_id, turns in result.redacted.items():
        for turn in turns:
            if any(match.valid for match in find_pii(str(turn["text"]))):
                leaked_turns.append(call_id)
                break
    bound = model.policy_sha256 == policy.sha256
    expected_total = result.input_lines - result.duplicates
    complete = len(result.verdicts) == expected_total
    label_coverage = True
    if expected_labels is not None:
        emitted = {item["call_id"] for item in result.verdicts}
        label_coverage = set(expected_labels).issubset(emitted)
    checks = {
        "unique_call_ids": unique_ids,
        "one_verdict_per_accepted_call": complete,
        "no_pass_with_hard_violation": not hard_pass,
        "valid_status_domain": valid_statuses,
        "redaction_zero_leak": not leaked_turns,
        "policy_model_binding": bound,
        "label_coverage": label_coverage,
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "detail": {
            "verdicts": len(result.verdicts),
            "accepted_calls": expected_total,
            "input_lines": result.input_lines,
            "duplicates": result.duplicates,
            "hard_pass_violations": hard_pass[:10],
            "pii_leaks": leaked_turns[:10],
            "policy_sha256": policy.sha256,
            "model_sha256": model.sha256,
        },
    }


def build_manifest(
    result: RunResult,
    *,
    policy: Policy,
    model: CalibrationModel,
    workers: int,
    input_path: str,
    engine_version: str = "1.0.0",
) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for item in result.verdicts:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    return {
        "engine": {"name": "aegis-voice-safety", "version": engine_version},
        "input": {
            "path": str(input_path),
            "sha256": result.input_sha256,
            "lines": result.input_lines,
            "duplicates": result.duplicates,
            "bytes": Path(input_path).stat().st_size,
        },
        "policy": {"version": policy.version, "sha256": policy.sha256, "path": policy.source_path},
        "model": {
            "sha256": model.sha256,
            "threshold": model.threshold,
            "threshold_band": [model.threshold_low, model.threshold_high],
            "conformal_q": model.conformal_q,
        },
        "workers": workers,
        "counts": counts,
        "quarantined_ingest": len(result.issues),
        "wall_seconds": round(result.wall_seconds, 6),
        "verdict_set_sha256": sha256_text(canonical_json(result.verdicts)),
    }
