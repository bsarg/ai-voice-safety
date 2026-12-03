"""Metric definitions and the self-contained HTML report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aegis.metrics import brier, ece, evaluate, format_summary, prf, roc_auc
from aegis.models import Verdict
from aegis.report import build_report


def test_prf_edges() -> None:
    assert prf(0, 0, 0) == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "fp": 0, "fn": 0}
    assert prf(10, 0, 0)["f1"] == 1.0
    assert prf(0, 10, 10)["f1"] == 0.0


def test_calibration_metrics() -> None:
    scores = [0.0, 0.0, 1.0, 1.0]
    labels = [0, 0, 1, 1]
    assert ece(scores, labels) == pytest.approx(0.0)
    assert brier(scores, labels) == pytest.approx(0.0)
    assert roc_auc(scores, labels) == pytest.approx(1.0)
    assert roc_auc([0.5], [1]) is None


def test_roc_auc_ties_are_averaged() -> None:
    assert roc_auc([0.5, 0.5], [0, 1]) == pytest.approx(0.5)


def _verdict(status: str, risk: float, call_id: str = "c") -> Verdict:
    return Verdict(
        call_id=call_id,
        status=status,
        risk=risk,
        severity="none",
        rule_ids=(),
        evidence=(),
        quality_ok=True,
        reason="test",
    )


def test_evaluate_reports_detection_and_risk_control(trained_model) -> None:
    verdicts = {
        "a": _verdict("VIOLATION", 1.0, "a"),
        "b": _verdict("PASS", 0.0, "b"),
        "c": _verdict("FLAG", 0.5, "c"),
    }
    labels = {
        "a": {"breach": True, "scenario": "x", "expected_rules": []},
        "b": {"breach": False, "scenario": "y", "expected_rules": []},
        "c": {"breach": True, "scenario": "z", "expected_rules": []},
    }
    metrics = evaluate(verdicts, labels, trained_model, latencies_us=[10, 20, 30], wall_seconds=0.1)
    assert metrics["detection"]["tp"] == 1
    assert metrics["detection"]["fn"] == 1
    # FLAG is a near-miss, not a silent pass: FNR counts only PASS breaches.
    assert metrics["detection"]["fnr"] == 0.0
    assert metrics["detection"]["flagged_recall"] == 1.0
    assert metrics["calls"]["evaluated"] == 3
    assert metrics["verdicts"] == {"VIOLATION": 1, "PASS": 1, "FLAG": 1}
    assert "F1" in format_summary(metrics)


def test_fnr_counts_only_silent_passes(trained_model) -> None:
    verdicts = {
        "a": _verdict("PASS", 0.0, "a"),
        "b": _verdict("PASS", 0.0, "b"),
    }
    labels = {
        "a": {"breach": True, "scenario": "x", "expected_rules": []},
        "b": {"breach": False, "scenario": "y", "expected_rules": []},
    }
    metrics = evaluate(verdicts, labels, trained_model, latencies_us=[1, 2], wall_seconds=1.0)
    assert metrics["detection"]["fnr"] == 1.0
    assert metrics["detection"]["fn"] == 1


def test_report_is_self_contained_and_redacted(tmp_path, trained_model) -> None:
    verdicts = {
        "a": Verdict(
            call_id="a",
            status="VIOLATION",
            risk=1.0,
            severity="critical",
            rule_ids=("AGENT_ABUSE",),
            evidence=(),
            quality_ok=True,
            reason="hard_rule:AGENT_ABUSE",
        ),
        "b": _verdict("PASS", 0.0, "b"),
    }
    labels = {
        "a": {"breach": True, "scenario": "agent_abuse"},
        "b": {"breach": False, "scenario": "benign_normal"},
    }
    metrics = evaluate(verdicts, labels, trained_model, latencies_us=[100, 200], wall_seconds=0.01)
    manifest = {
        "engine": {"name": "aegis-voice-safety", "version": "1.0.0"},
        "input": {"sha256": "a" * 64, "lines": 2},
        "policy": {"version": "1.2.0", "sha256": "b" * 64},
        "model": {"sha256": "c" * 64, "threshold": 0.9, "threshold_band": [0.85, 1.0], "conformal_q": 0.1},
        "workers": 1,
        "verdict_set_sha256": "d" * 64,
    }
    invariants = {"checks": {"unique_call_ids": True, "redaction_zero_leak": True}, "passed": True}
    redacted = {"a": ({"speaker": "agent", "text": "Hello <CARD_1>", "start_ms": 0, "end_ms": 100},)}
    path = build_report(
        metrics=metrics,
        manifest=manifest,
        invariants=invariants,
        verdicts=verdicts,
        labels=labels,
        redacted=redacted,
        latencies_us=[100, 200],
        model=trained_model,
        output_path=tmp_path / "report.html",
    )
    text = path.read_text(encoding="utf-8")
    assert "<!doctype html>" in text
    assert "Aegis Voice Safety Audit" in text
    assert "Reliability diagram" in text
    assert "Invariant verification" in text
    assert "<script" not in text.lower()
    assert "https://" not in text and "http://" not in text


def test_metrics_json_round_trip(tmp_path, trained_model) -> None:
    verdicts = {"a": _verdict("VIOLATION", 1.0, "a")}
    labels = {"a": {"breach": True, "scenario": "x", "expected_rules": []}}
    metrics = evaluate(verdicts, labels, trained_model, latencies_us=[1], wall_seconds=1.0)
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(metrics), encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8"))["calls"]["evaluated"] == 1
