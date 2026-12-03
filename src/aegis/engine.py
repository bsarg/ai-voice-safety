"""Audit engine: deterministic combination of evidence, risk and quality.

Decision ladder (fail-closed by design):
    1. any hard-rule evidence            -> VIOLATION
    2. unusable transcript quality       -> QUARANTINE
    3. calibrated risk >= threshold      -> VIOLATION
    4. risk inside the bootstrap band    -> QUARANTINE
    5. risk >= flag threshold            -> FLAG
    6. any soft evidence                 -> FLAG
    7. otherwise                         -> PASS

A PASS therefore means: no hard violation, adequate transcript quality,
risk confidently below the review threshold, and no residual signal.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from .detectors import quality_issues, redact_record, run_detectors
from .models import AuditResult, CallRecord, Evidence, Verdict, severity_max
from .policy import Policy
from .scoring import CalibrationModel, extract_features


class EngineError(RuntimeError):
    pass


@dataclass(slots=True)
class AuditEngine:
    policy: Policy
    model: CalibrationModel
    enforce_policy_binding: bool = True

    def __post_init__(self) -> None:
        if self.enforce_policy_binding and self.model.policy_sha256 != self.policy.sha256:
            raise EngineError(
                "model was fitted against a different policy pack "
                f"({self.model.policy_sha256[:12]} != {self.policy.sha256[:12]})"
            )

    def audit(self, record: CallRecord) -> AuditResult:
        started = time.perf_counter_ns()
        evidence: tuple[Evidence, ...] = run_detectors(record, self.policy)
        quality = quality_issues(record, self.policy)
        features = extract_features(record, evidence, self.policy)

        hard = tuple(item for item in evidence if item.hard)
        soft = tuple(item for item in evidence if not item.hard)
        severity = severity_max(*(item.severity for item in evidence)) if evidence else "none"

        reason = "clean"
        status = "PASS"
        risk = 0.0
        try:
            probability = self.model.probability(features)
            if not math.isfinite(probability):
                raise ValueError("non-finite risk score")
            risk = min(1.0, max(0.0, probability))
        except Exception:  # pragma: no cover - defensive fail-closed path
            status = "QUARANTINE"
            reason = "scoring_error"
            probability = None

        if hard:
            status = "VIOLATION"
            reason = "hard_rule:" + ",".join(sorted({item.rule_id for item in hard}))
        elif quality:
            status = "QUARANTINE"
            reason = "quality:" + ",".join(quality)
        elif probability is None:
            pass
        elif risk >= self.model.threshold:
            status = "VIOLATION"
            reason = "risk_threshold"
        elif self.model.threshold_low <= risk < self.model.threshold_high:
            status = "QUARANTINE"
            reason = "uncertainty_band"
        elif risk >= self.model.flag_threshold:
            status = "FLAG"
            reason = "model_flag"
        elif soft:
            status = "FLAG"
            reason = "soft_evidence:" + ",".join(sorted({item.rule_id for item in soft}))

        verdict = Verdict(
            call_id=record.call_id,
            status=status,
            risk=risk,
            severity=severity,
            rule_ids=tuple(sorted({item.rule_id for item in evidence})),
            evidence=evidence,
            quality_ok=not quality,
            reason=reason,
        )
        latency_us = max(0, (time.perf_counter_ns() - started) // 1000)
        return AuditResult(
            verdict=verdict,
            redacted_turns=redact_record(record),
            latency_us=latency_us,
        )
