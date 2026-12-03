"""End-to-end CLI behaviour and one-command demo artefacts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _run(args: list[str], cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "aegis", *args],
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )


def test_version() -> None:
    result = _run(["--version"])
    assert result.returncode == 0
    assert "aegis 1.0.0" in result.stdout


def test_demo_end_to_end(tmp_path) -> None:
    result = _run(["demo", "--calls", "120", "--workers", "1", "--out", str(tmp_path)])
    assert result.returncode == 0, result.stderr
    for name in ("verdicts.jsonl", "metrics.json", "manifest.json", "invariants.json", "report.html", "issues.jsonl"):
        assert (tmp_path / name).exists(), name
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    invariants = json.loads((tmp_path / "invariants.json").read_text(encoding="utf-8"))
    assert metrics["calls"]["evaluated"] == 120
    assert metrics["detection"]["recall"] >= 0.95
    assert manifest["workers"] == 1
    assert invariants["passed"] is True
    verdicts = [json.loads(line) for line in (tmp_path / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(verdicts) == 120
    assert [item["call_id"] for item in verdicts] == sorted(item["call_id"] for item in verdicts)
    assert all(item["status"] in {"PASS", "FLAG", "VIOLATION", "QUARANTINE"} for item in verdicts)


def test_audit_rejects_tampered_model(tmp_path) -> None:
    tampered = tmp_path / "model.json"
    payload = json.loads((ROOT / "models" / "model.json").read_text(encoding="utf-8"))
    payload["threshold"] = 0.01
    tampered.write_text(json.dumps(payload), encoding="utf-8")
    calls = tmp_path / "calls.jsonl"
    calls.write_text("", encoding="utf-8")
    result = _run(["audit", "--input", str(calls), "--model", str(tampered), "--out", str(tmp_path / "out")])
    assert result.returncode == 2
    assert "hash mismatch" in result.stderr


def test_audit_rejects_policy_mismatch(tmp_path) -> None:
    policy = (ROOT / "policies" / "default.toml").read_text(encoding="utf-8").replace(
        'version = "1.2.0"', 'version = "9.9.9"'
    )
    altered = tmp_path / "policy.toml"
    altered.write_text(policy, encoding="utf-8")
    calls = tmp_path / "calls.jsonl"
    calls.write_text("", encoding="utf-8")
    result = _run(
        ["audit", "--input", str(calls), "--policy", str(altered), "--model", str(ROOT / "models" / "model.json"), "--out", str(tmp_path / "out")]
    )
    assert result.returncode == 2
    assert "different policy pack" in result.stderr
