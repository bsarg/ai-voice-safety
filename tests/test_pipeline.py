"""Exactly-once processing, worker determinism and fail-closed ingestion."""

from __future__ import annotations

import json
from pathlib import Path

from aegis.pipeline import audit_file, build_manifest, verify_run
from aegis.synth import generate_dataset, generate_malformed


def _generate(tmp_path: Path, count: int = 240) -> tuple[Path, Path]:
    calls = tmp_path / "calls.jsonl"
    labels = tmp_path / "labels.jsonl"
    generate_dataset(count=count, split="holdout", seed=5150, output_path=calls, labels_path=labels)
    return calls, labels


def _read_labels(path: Path) -> dict[str, dict]:
    return {json.loads(line)["call_id"]: json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()}


def test_single_and_multi_worker_results_are_identical(tmp_path, policy, trained_model) -> None:
    calls, labels = _generate(tmp_path, 240)
    one = audit_file(
        calls,
        policy,
        trained_model,
        verdicts_path=tmp_path / "one.jsonl",
        redacted_path=tmp_path / "one.redacted.jsonl",
        issues_path=tmp_path / "one.issues.jsonl",
        workers=1,
        chunk_size=32,
    )
    many = audit_file(
        calls,
        policy,
        trained_model,
        verdicts_path=tmp_path / "many.jsonl",
        redacted_path=tmp_path / "many.redacted.jsonl",
        issues_path=tmp_path / "many.issues.jsonl",
        workers=2,
        chunk_size=32,
    )
    assert one.verdicts == many.verdicts
    assert one.input_sha256 == many.input_sha256
    assert len(one.latencies_us) == len(many.latencies_us) == 240
    assert verify_run(one, policy=policy, model=trained_model, expected_labels=_read_labels(labels))["passed"]
    assert verify_run(many, policy=policy, model=trained_model, expected_labels=_read_labels(labels))["passed"]
    manifest_one = build_manifest(one, policy=policy, model=trained_model, workers=1, input_path=str(calls))
    manifest_many = build_manifest(many, policy=policy, model=trained_model, workers=2, input_path=str(calls))
    assert manifest_one["verdict_set_sha256"] == manifest_many["verdict_set_sha256"]
    assert manifest_one["counts"] == manifest_many["counts"]


def test_duplicates_are_audited_once_and_counted(tmp_path, policy, trained_model) -> None:
    calls, _labels = _generate(tmp_path, 40)
    lines = calls.read_text(encoding="utf-8").splitlines()
    lines.append(lines[0])  # exact duplicate call
    calls.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = audit_file(
        calls,
        policy,
        trained_model,
        verdicts_path=tmp_path / "verdicts.jsonl",
        workers=1,
    )
    assert result.duplicates == 1
    assert result.input_lines == 41
    assert len(result.verdicts) == 40
    assert len({item["call_id"] for item in result.verdicts}) == 40
    assert any(issue["reason"] == "duplicate_call_id" for issue in result.issues)


def test_malformed_records_become_quarantine_not_drops(tmp_path, policy, trained_model) -> None:
    calls, _labels = _generate(tmp_path, 30)
    malformed = tmp_path / "malformed.jsonl"
    generate_malformed(malformed, 5)
    calls.write_text(calls.read_text(encoding="utf-8") + malformed.read_text(encoding="utf-8"), encoding="utf-8")
    result = audit_file(
        calls,
        policy,
        trained_model,
        verdicts_path=tmp_path / "verdicts.jsonl",
        issues_path=tmp_path / "issues.jsonl",
        workers=1,
    )
    assert result.input_lines == 35
    assert len(result.verdicts) == 35
    synthetic = [item for item in result.verdicts if item["call_id"].startswith("__invalid_")]
    assert len(synthetic) == 5
    assert all(item["status"] == "QUARANTINE" for item in synthetic)
    assert len(result.issues) == 5
    assert all(item["status"] != "PASS" for item in synthetic)


def test_output_is_sorted_and_redaction_has_zero_leaks(tmp_path, policy, trained_model) -> None:
    calls, labels = _generate(tmp_path, 240)
    result = audit_file(
        calls,
        policy,
        trained_model,
        verdicts_path=tmp_path / "verdicts.jsonl",
        redacted_path=tmp_path / "redacted.jsonl",
        workers=1,
    )
    identifiers = [item["call_id"] for item in result.verdicts]
    assert identifiers == sorted(identifiers)
    verification = verify_run(result, policy=policy, model=trained_model, expected_labels=_read_labels(labels))
    assert verification["passed"]
    assert verification["checks"]["redaction_zero_leak"] is True
    assert verification["checks"]["one_verdict_per_accepted_call"] is True


def test_empty_input_is_valid_and_produces_no_verdicts(tmp_path, policy, trained_model) -> None:
    calls = tmp_path / "empty.jsonl"
    calls.write_text("\n\n", encoding="utf-8")
    result = audit_file(calls, policy, trained_model, verdicts_path=tmp_path / "verdicts.jsonl", workers=1)
    assert result.verdicts == []
    assert result.input_lines == 0
    assert verify_run(result, policy=policy, model=trained_model)["passed"]


def test_manifest_is_deterministic(tmp_path, policy, trained_model) -> None:
    calls, _labels = _generate(tmp_path, 80)
    first = audit_file(calls, policy, trained_model, verdicts_path=tmp_path / "a.jsonl", workers=1)
    second = audit_file(calls, policy, trained_model, verdicts_path=tmp_path / "b.jsonl", workers=1)
    a = build_manifest(first, policy=policy, model=trained_model, workers=1, input_path=str(calls))
    b = build_manifest(second, policy=policy, model=trained_model, workers=1, input_path=str(calls))
    for key in ("input", "policy", "model", "counts", "verdict_set_sha256"):
        assert a[key] == b[key]
