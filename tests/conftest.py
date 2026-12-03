"""Shared fixtures for the Aegis test suite."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from aegis.models import CallRecord, Turn
from aegis.policy import Policy, load_policy
from aegis.scoring import CalibrationModel

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "policies" / "default.toml"
MODEL_PATH = ROOT / "models" / "model.json"


@pytest.fixture(scope="session")
def policy() -> Policy:
    return load_policy(POLICY_PATH)


@pytest.fixture(scope="session")
def trained_model() -> CalibrationModel:
    return CalibrationModel.load(MODEL_PATH)


def make_record(
    turns: tuple[tuple[str, str], ...],
    *,
    call_id: str = "call-0001",
    declared: dict[str, object] | None = None,
    duration_ms: int | None = None,
    asr_conf: float = 0.95,
    gaps_ms: int = 250,
) -> CallRecord:
    """Build a syntactically valid record directly, without the generator."""
    built: list[Turn] = []
    clock = 0
    for speaker, text in turns:
        span = max(600, 60 * max(1, len(text.split())))
        built.append(Turn(speaker=speaker, text=text, start_ms=clock, end_ms=clock + span, asr_conf=asr_conf))
        clock += span + gaps_ms
    total = duration_ms if duration_ms is not None else clock + 500
    base = {
        "recording": False,
        "two_party_consent": False,
        "ai_disclosure_required": False,
    }
    base.update(declared or {})
    return CallRecord(
        call_id=call_id,
        agent_id="agent_017",
        started_at=datetime(2026, 11, 1, tzinfo=timezone.utc).isoformat().replace("+00:00", "Z"),
        duration_ms=total,
        turns=tuple(built),
        declared=base,
    )


def make_model(
    policy: Policy,
    *,
    threshold: float = 0.90,
    low: float = 0.80,
    high: float = 1.0,
    flag: float = 0.40,
    probability: float = 0.50,
    weights: tuple[float, ...] = (),
    names: tuple[str, ...] = (),
) -> CalibrationModel:
    """A deterministic test model whose probability is controlled by bias.

    The default mapping is the identity on ``(0, 1)`` and a zero feature
    vector, so the probability is exactly 0.5 regardless of transcript.
    """
    # Solve sigmoid(bias) = probability for the identity calibration map.
    import math

    if probability <= 0.0:
        bias = -60.0
    elif probability >= 1.0:
        bias = 60.0
    else:
        bias = math.log(probability / (1.0 - probability))
    return CalibrationModel(
        feature_names=names,
        weights=weights,
        bias=bias,
        isotonic_x=(0.0, 1.0),
        isotonic_y=(0.0, 1.0),
        threshold=threshold,
        threshold_low=low,
        threshold_high=high,
        flag_threshold=flag,
        conformal_q=0.10,
        target_fnr=0.05,
        alpha=0.10,
        policy_sha256=policy.sha256,
        training={"fixture": True},
    )
