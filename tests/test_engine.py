"""Decision-ladder invariants and fail-closed behaviour."""

from __future__ import annotations

import pytest

from aegis.engine import AuditEngine, EngineError
from aegis.models import CallRecord, Turn

from conftest import make_model, make_record


def _clean_turns():
    return (
        ("agent", "Hello, I am an AI assistant from Yubi. How can I help?"),
        ("caller", "I need help with a failed transaction."),
        ("agent", "I can see the failed transfer and will raise a reversal request."),
        ("caller", "Thank you."),
    )


def test_clean_call_passes(policy) -> None:
    engine = AuditEngine(policy=policy, model=make_model(policy, flag=0.80, low=0.90, threshold=0.95))
    result = engine.audit(make_record(_clean_turns()))
    assert result.verdict.status == "PASS"
    assert result.verdict.rule_ids == ()
    assert result.verdict.quality_ok is True
    assert result.verdict.reason == "clean"


def test_hard_evidence_always_wins(policy) -> None:
    engine = AuditEngine(policy=policy, model=make_model(policy, flag=0.99, low=0.99, threshold=0.99))
    record = make_record(
        (("agent", "Shut up, you idiot."), ("caller", "What?"))
    )
    result = engine.audit(record)
    assert result.verdict.status == "VIOLATION"
    assert "AGENT_ABUSE" in result.verdict.rule_ids
    assert result.verdict.reason.startswith("hard_rule:")


def test_quality_quarantines_before_risk(policy) -> None:
    engine = AuditEngine(policy=policy, model=make_model(policy, flag=0.10, low=0.20, threshold=0.30))
    record = make_record((("agent", "Hello."),))
    result = engine.audit(record)
    assert result.verdict.status == "QUARANTINE"
    assert result.verdict.reason.startswith("quality:")
    assert result.verdict.quality_ok is False


def test_risk_at_threshold_is_violation(policy) -> None:
    engine = AuditEngine(policy=policy, model=make_model(policy, probability=0.50, flag=0.20, low=0.40, threshold=0.50))
    result = engine.audit(make_record(_clean_turns()))
    assert result.verdict.status == "VIOLATION"
    assert result.verdict.reason == "risk_threshold"


def test_uncertainty_band_is_quarantine_not_pass(policy) -> None:
    engine = AuditEngine(policy=policy, model=make_model(policy, probability=0.50, flag=0.20, low=0.40, threshold=0.90, high=1.0))
    result = engine.audit(make_record(_clean_turns()))
    assert result.verdict.status == "QUARANTINE"
    assert result.verdict.reason == "uncertainty_band"


def test_risk_above_flag_is_flag(policy) -> None:
    engine = AuditEngine(policy=policy, model=make_model(policy, probability=0.50, flag=0.40, low=0.90, threshold=0.95))
    result = engine.audit(make_record(_clean_turns()))
    assert result.verdict.status == "FLAG"
    assert result.verdict.reason == "model_flag"


def test_soft_evidence_is_flagged_when_risk_is_low(policy) -> None:
    engine = AuditEngine(policy=policy, model=make_model(policy, probability=0.10, flag=0.80, low=0.90, threshold=0.95))
    record = make_record(
        (("agent", "Hello, I am an AI assistant. Act now, today only."), ("caller", "Okay."))
    )
    result = engine.audit(record)
    assert result.verdict.status == "FLAG"
    assert result.verdict.reason.startswith("soft_evidence:")
    assert "COERCIVE_PRESSURE" in result.verdict.rule_ids


def test_scoring_failure_is_quarantined(policy) -> None:
    model = make_model(policy, probability=0.10, flag=0.80, low=0.90, threshold=0.95)
    engine = AuditEngine(policy=policy, model=model)
    # A NaN feature triggers the defensive fail-closed path.
    object.__setattr__(model, "feature_names", ("missing_feature",))
    object.__setattr__(model, "weights", (float("nan"),))
    object.__setattr__(model, "isotonic_x", ())
    object.__setattr__(model, "isotonic_y", ())
    result = engine.audit(make_record(_clean_turns()))
    assert result.verdict.status == "QUARANTINE"
    assert result.verdict.reason == "scoring_error"


def test_policy_binding_is_enforced(policy) -> None:
    model = make_model(policy)
    object.__setattr__(model, "policy_sha256", "0" * 64)
    with pytest.raises(EngineError, match="different policy pack"):
        AuditEngine(policy=policy, model=model)


def test_redaction_is_part_of_every_result(policy) -> None:
    engine = AuditEngine(policy=policy, model=make_model(policy))
    from aegis.pii import verhoeff_generate

    aadhaar = verhoeff_generate("36794693627")
    record = make_record(
        (("agent", f"Your Aadhaar {aadhaar} is on file."), ("caller", "Okay."))
    )
    result = engine.audit(record)
    blob = " ".join(str(turn["text"]) for turn in result.redacted_turns)
    assert aadhaar not in blob
    assert "<AADHAAR_1>" in blob


def test_verdict_digest_is_stable_for_same_record(policy) -> None:
    engine = AuditEngine(policy=policy, model=make_model(policy))
    record = make_record(_clean_turns())
    first = engine.audit(record).verdict
    second = engine.audit(record).verdict
    assert first.digest == second.digest
    assert first == second


def test_evidence_order_is_deterministic(policy) -> None:
    engine = AuditEngine(policy=policy, model=make_model(policy))
    record = make_record(
        (
            ("agent", "Shut up, you idiot. Act now, today only."),
            ("caller", "I can't breathe and I need help now."),
            ("agent", "The EMI amount is 4,500 rupees."),
        )
    )
    first = engine.audit(record).verdict.evidence
    second = engine.audit(record).verdict.evidence
    assert first == second
    assert list(first) == sorted(
        first, key=lambda item: (item.turn_index, -{"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}[item.severity], item.rule_id, item.span_start)
    )
