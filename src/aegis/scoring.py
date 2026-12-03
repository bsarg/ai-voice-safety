"""Feature extraction, calibrated risk scoring and uncertainty reporting.

Runtime has zero third-party dependencies: the model is a JSON artifact
with non-negative logistic weights and a monotone isotonic calibration
map, both fitted offline by ``aegis train``.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .detectors import PreparedCall
from .models import CallRecord, Evidence, canonical_json, severity_rank, sha256_text
from .policy import Policy

CONTEXT_FEATURES: tuple[str, ...] = (
    "ctx_turn_volume",
    "ctx_duration",
    "ctx_asr_deficit",
    "ctx_caller_turns",
    "ctx_agent_turns",
    "ctx_severity_load",
    "ctx_distinct_categories",
    "ctx_pii_types",
    "ctx_hard_findings",
)


def feature_names(policy: Policy) -> tuple[str, ...]:
    return tuple(f"rule_{rule.id}" for rule in sorted(policy.rules, key=lambda item: item.id)) + CONTEXT_FEATURES


def _cap(value: float, ceiling: float) -> float:
    return min(value, ceiling)


def extract_features(record: CallRecord, evidence: Sequence[Evidence], policy: Policy) -> dict[str, float]:
    """All features are non-negative evidence burdens, so scoring is monotone."""
    prepared = PreparedCall.build(record)
    counts: dict[str, int] = {}
    categories: set[str] = set()
    pii_types: set[str] = set()
    severity_load = 0
    hard_findings = 0
    for item in evidence:
        counts[item.rule_id] = counts.get(item.rule_id, 0) + 1
        categories.add(item.category)
        severity_load += severity_rank(item.severity)
        if item.hard and severity_rank(item.severity) >= severity_rank("high"):
            hard_findings += 1
        if item.rule_id and "PII" in item.rule_id:
            for part in item.detail.split(":")[-1].split(","):
                token = part.strip()
                if token:
                    pii_types.add(token)

    features: dict[str, float] = {}
    for rule in policy.rules:
        features[f"rule_{rule.id}"] = _cap(counts.get(rule.id, 0), 6) / 3.0
    features["ctx_turn_volume"] = _cap(len(record.turns) / 50.0, 2.0)
    features["ctx_duration"] = _cap(record.duration_ms / 600_000.0, 2.0)
    features["ctx_asr_deficit"] = _cap(1.0 - prepared.mean_asr, 1.0)
    features["ctx_caller_turns"] = _cap(len(prepared.caller_indices) / 20.0, 2.0)
    features["ctx_agent_turns"] = _cap(len(prepared.agent_indices) / 20.0, 2.0)
    features["ctx_severity_load"] = _cap(severity_load / 20.0, 2.0)
    features["ctx_distinct_categories"] = _cap(len(categories) / 5.0, 2.0)
    features["ctx_pii_types"] = _cap(len(pii_types) / 4.0, 2.0)
    features["ctx_hard_findings"] = _cap(hard_findings / 3.0, 2.0)
    return features


def vectorize(features: Mapping[str, float], names: Sequence[str]) -> tuple[float, ...]:
    return tuple(float(features.get(name, 0.0)) for name in names)


def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def quantile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if q <= 0:
        return sorted_values[0]
    if q >= 1:
        return sorted_values[-1]
    position = q * (len(sorted_values) - 1)
    low = int(math.floor(position))
    high = min(low + 1, len(sorted_values) - 1)
    weight = position - low
    return sorted_values[low] * (1 - weight) + sorted_values[high] * weight


def wilson_upper_bound(successes: int, total: int, z: float = 1.6448536269514722) -> float:
    """One-sided 95% Wilson score upper bound for a binomial rate."""
    if total <= 0:
        return 1.0
    p_hat = successes / total
    denominator = 1.0 + z * z / total
    centre = p_hat + z * z / (2.0 * total)
    margin = z * math.sqrt(p_hat * (1.0 - p_hat) / total + z * z / (4.0 * total * total))
    return min(1.0, (centre + margin) / denominator)


def select_threshold(
    points: Sequence[tuple[float, int]],
    target_fnr: float = 0.05,
) -> float:
    """Lowest threshold whose 95% upper-bound FNR stays within target.

    ``points`` is (calibrated probability, label) for the calibration split.
    Higher threshold => more missed positives, so the *lowest* feasible
    candidate maximises recall while still satisfying the risk-control
    guarantee.  Ties are broken toward the smallest positive score, and the
    empty-positive case falls back to a conservative 0.5.
    """
    positives = sorted(score for score, label in points if label == 1)
    if not positives:
        return 0.5
    for candidate in sorted(set(positives)):
        missed = sum(1 for score in positives if score < candidate)
        if wilson_upper_bound(missed, len(positives)) <= target_fnr:
            return candidate
    # No candidate satisfies the bound (possible only with a handful of
    # positives); fall back to flagging every positive.
    return positives[0]


def bootstrap_threshold_band(
    points: Sequence[tuple[float, int]],
    target_fnr: float = 0.05,
    iterations: int = 200,
    seed: int = 20261203,
) -> tuple[float, float]:
    """Non-parametric bootstrap of the operating threshold (deterministic RNG)."""
    import random

    rng = random.Random(seed)
    count = len(points)
    if count == 0:
        return 0.0, 0.0
    samples: list[float] = []
    for _ in range(iterations):
        resampled = [points[rng.randrange(count)] for _ in range(count)]
        samples.append(select_threshold(resampled, target_fnr))
    samples.sort()
    return quantile(samples, 0.05), quantile(samples, 0.95)


def conformal_quantile(
    points: Sequence[tuple[float, int]],
    alpha: float = 0.10,
) -> float:
    """Split-conformal quantile with the finite-sample correction."""
    if not points:
        return 1.0
    scores = sorted((1.0 - score) if label == 1 else score for score, label in points)
    n = len(scores)
    rank = min(n, max(1, math.ceil((n + 1) * (1.0 - alpha))))
    return scores[rank - 1]


@dataclass(frozen=True, slots=True)
class CalibrationModel:
    feature_names: tuple[str, ...]
    weights: tuple[float, ...]
    bias: float
    isotonic_x: tuple[float, ...]
    isotonic_y: tuple[float, ...]
    threshold: float
    threshold_low: float
    threshold_high: float
    flag_threshold: float
    conformal_q: float
    target_fnr: float
    alpha: float
    policy_sha256: str
    training: Mapping[str, Any]
    sha256: str = ""

    def probability(self, features: Mapping[str, float]) -> float:
        vector = vectorize(features, self.feature_names)
        raw = self.bias + sum(weight * value for weight, value in zip(self.weights, vector))
        return isotonic_predict(self.isotonic_x, self.isotonic_y, sigmoid(raw))

    def conformal_labels(self, probability: float) -> tuple[str, ...]:
        labels: list[str] = []
        if probability <= self.conformal_q:
            labels.append("SAFE")
        if 1.0 - probability <= self.conformal_q:
            labels.append("BREACH")
        return tuple(labels)

    def as_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "weights": [round(value, 10) for value in self.weights],
            "bias": round(self.bias, 10),
            "isotonic_x": [round(value, 10) for value in self.isotonic_x],
            "isotonic_y": [round(value, 10) for value in self.isotonic_y],
            "threshold": round(self.threshold, 10),
            "threshold_low": round(self.threshold_low, 10),
            "threshold_high": round(self.threshold_high, 10),
            "flag_threshold": round(self.flag_threshold, 10),
            "conformal_q": round(self.conformal_q, 10),
            "target_fnr": self.target_fnr,
            "alpha": self.alpha,
            "policy_sha256": self.policy_sha256,
            "training": dict(self.training),
        }

    def to_json(self) -> str:
        payload = self.as_dict()
        payload["sha256"] = sha256_text(canonical_json(payload))
        return json.dumps(payload, indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CalibrationModel":
        body = dict(payload)
        recorded = body.pop("sha256", "")
        computed = sha256_text(canonical_json(body))
        if recorded and recorded != computed:
            raise ValueError("model artifact hash mismatch; refusing to load a tampered model")
        names = tuple(body["feature_names"])
        weights = tuple(float(value) for value in body["weights"])
        if len(names) != len(weights):
            raise ValueError("model artifact feature/weight length mismatch")
        if any(not math.isfinite(value) or value < 0.0 for value in weights):
            raise ValueError("model weights must be finite and non-negative")
        if not math.isfinite(float(body["bias"])):
            raise ValueError("model bias must be finite")
        iso_x = tuple(float(value) for value in body["isotonic_x"])
        iso_y = tuple(float(value) for value in body["isotonic_y"])
        if len(iso_x) != len(iso_y) or not iso_x:
            raise ValueError("isotonic calibration table is malformed")
        if any(not math.isfinite(value) for value in iso_x + iso_y):
            raise ValueError("isotonic calibration values must be finite")
        if any(right < left for left, right in zip(iso_x, iso_x[1:])):
            raise ValueError("isotonic scores must be non-decreasing")
        if any(right < left for left, right in zip(iso_y, iso_y[1:])):
            raise ValueError("isotonic calibration must be monotone")
        if any(not 0.0 <= value <= 1.0 for value in iso_y):
            raise ValueError("isotonic calibration must stay in [0, 1]")
        threshold = float(body["threshold"])
        low = float(body["threshold_low"])
        high = float(body["threshold_high"])
        flag = float(body["flag_threshold"])
        if not 0.0 <= flag <= low <= threshold <= high <= 1.0:
            raise ValueError("model thresholds violate the ordering invariant")
        conformal = float(body["conformal_q"])
        if not 0.0 <= conformal <= 1.0:
            raise ValueError("conformal quantile must be in [0, 1]")
        return cls(
            feature_names=names,
            weights=weights,
            bias=float(body["bias"]),
            isotonic_x=iso_x,
            isotonic_y=iso_y,
            threshold=threshold,
            threshold_low=low,
            threshold_high=high,
            flag_threshold=flag,
            conformal_q=conformal,
            target_fnr=float(body["target_fnr"]),
            alpha=float(body["alpha"]),
            policy_sha256=str(body.get("policy_sha256", "")),
            training=body.get("training", {}),
            sha256=computed,
        )

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)


def isotonic_predict(xs: Sequence[float], ys: Sequence[float], value: float) -> float:
    if not xs:
        return value
    if value <= xs[0]:
        return ys[0]
    if value >= xs[-1]:
        return ys[-1]
    position = bisect_left(xs, value)
    if xs[position] == value:
        return ys[position]
    x0, x1 = xs[position - 1], xs[position]
    y0, y1 = ys[position - 1], ys[position]
    if x1 <= x0:
        return y1
    weight = (value - x0) / (x1 - x0)
    return y0 + weight * (y1 - y0)


def isotonic_fit(scores: Sequence[float], labels: Sequence[int]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Pool-adjacent-violators calibration of predicted probabilities.

    Duplicate scores are merged first so the fitted map is a function.
    """
    if not scores:
        return (0.0, 1.0), (0.0, 1.0)
    grouped: dict[float, list[float]] = {}
    for score, label in zip(scores, labels):
        bucket = grouped.setdefault(round(float(score), 10), [0.0, 0.0])
        bucket[0] += float(label)
        bucket[1] += 1.0
    points = sorted(grouped.items())
    xs = [x for x, _ in points]
    blocks: list[list[float]] = []  # [sum_y, sample_count, unique_x_count]
    for _x, (sum_y, count) in points:
        blocks.append([sum_y, count, 1.0])
        while len(blocks) >= 2 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            right = blocks.pop()
            left = blocks.pop()
            blocks.append([left[0] + right[0], left[1] + right[1], left[2] + right[2]])
    ys: list[float] = []
    for sum_y, weight, unique_count in blocks:
        ys.extend([sum_y / weight] * int(unique_count))
    if len(ys) != len(xs):  # pragma: no cover - structural guard
        raise ValueError("isotonic calibration produced a malformed step function")
    # Isotonic output is monotone by construction; clip for numerical safety.
    ys = [min(1.0, max(0.0, value)) for value in ys]
    return tuple(xs), tuple(ys)
