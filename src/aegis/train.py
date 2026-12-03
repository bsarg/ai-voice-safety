"""Offline model fitting: non-negative logistic risk + isotonic calibration.

Fitting is full-batch and order-independent (examples sorted by call_id),
so ``make train`` reproduces the same artifact on any machine with the
same Python implementation.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .detectors import run_detectors
from .ingest import iter_calls, read_labels
from .models import CallRecord, severity_rank
from .policy import Policy
from .scoring import (
    CalibrationModel,
    bootstrap_threshold_band,
    conformal_quantile,
    extract_features,
    feature_names,
    isotonic_fit,
    select_threshold,
    sigmoid,
    vectorize,
    wilson_upper_bound,
)


@dataclass(frozen=True, slots=True)
class Example:
    call_id: str
    features: dict[str, float]
    label: int
    severity: str


def load_examples(calls_path: str | Path, labels_path: str | Path, policy: Policy) -> tuple[list[Example], int]:
    labels = read_labels(labels_path)
    examples: list[Example] = []
    skipped = 0
    for parsed in iter_calls(calls_path):
        if parsed.record is None:
            skipped += 1
            continue
        label = labels.get(parsed.record.call_id)
        if label is None:
            skipped += 1
            continue
        evidence = run_detectors(parsed.record, policy)
        features = extract_features(parsed.record, evidence, policy)
        severity = "none"
        for item in evidence:
            if severity_rank(item.severity) > severity_rank(severity):
                severity = item.severity
        examples.append(
            Example(
                call_id=parsed.record.call_id,
                features=features,
                label=1 if label.get("breach") else 0,
                severity=severity,
            )
        )
    examples.sort(key=lambda item: item.call_id)
    return examples, skipped


def fit_logistic(
    examples: Sequence[Example],
    names: Sequence[str],
    *,
    epochs: int = 320,
    learning_rate: float = 1.2,
    l2: float = 0.01,
) -> tuple[tuple[float, ...], float]:
    """Full-batch logistic regression with a non-negativity projection.

    Non-negative weights are the formal basis of the monotonicity
    invariant: adding evidence can only raise the risk score.
    """
    dimension = len(names)
    weights = [0.0] * dimension
    bias = 0.0
    if not examples:
        return tuple(weights), bias
    matrix = [vectorize(example.features, names) for example in examples]
    targets = [float(example.label) for example in examples]
    count = len(examples)
    for _epoch in range(epochs):
        grad_bias = 0.0
        grads = [0.0] * dimension
        for row, target in zip(matrix, targets):
            linear = bias + sum(weight * value for weight, value in zip(weights, row))
            error = sigmoid(linear) - target
            grad_bias += error
            for index, value in enumerate(row):
                if value:
                    grads[index] += error * value
        bias -= learning_rate * grad_bias / count
        for index in range(dimension):
            updated = weights[index] - learning_rate * (grads[index] / count + l2 * weights[index])
            weights[index] = updated if updated > 0.0 else 0.0
    return tuple(weights), bias


def _raw_scores(examples: Sequence[Example], names: Sequence[str], weights: Sequence[float], bias: float) -> list[float]:
    scores: list[float] = []
    for example in examples:
        row = vectorize(example.features, names)
        scores.append(sigmoid(bias + sum(weight * value for weight, value in zip(weights, row))))
    return scores


def train_model(
    train_examples: Sequence[Example],
    calibration_examples: Sequence[Example],
    policy: Policy,
    *,
    target_fnr: float = 0.05,
    alpha: float = 0.10,
    bootstrap_iterations: int = 200,
    seed: int = 20261203,
) -> CalibrationModel:
    names = feature_names(policy)
    weights, bias = fit_logistic(train_examples, names)
    calibration_raw = _raw_scores(calibration_examples, names, weights, bias)
    cal_labels = [example.label for example in calibration_examples]
    iso_x, iso_y = isotonic_fit(calibration_raw, cal_labels)

    from .scoring import isotonic_predict

    calibrated = [isotonic_predict(iso_x, iso_y, score) for score in calibration_raw]
    points = list(zip(calibrated, cal_labels))
    threshold = select_threshold(points, target_fnr)
    low, high = bootstrap_threshold_band(points, target_fnr, bootstrap_iterations, seed)
    low = min(low, threshold)
    high = max(high, threshold)
    if high - low > 0.20:
        low = max(0.0, threshold - 0.05)
        high = min(1.0, threshold + 0.05)
    elif high - low < 0.02:
        # Perfectly separated calibration folds collapse the bootstrap band.
        # Keep a minimum epistemic buffer so near-threshold risk is quarantined
        # for human review rather than silently passed.
        low = max(0.0, threshold - 0.05)
        high = min(1.0, threshold + 0.05)
    flag_threshold = min(float(policy.thresholds["flag"]), low)
    flag_threshold = max(0.0, flag_threshold)
    q = conformal_quantile(points, alpha)

    positives = sum(cal_labels)
    missed = sum(1 for score, label in points if label == 1 and score < threshold)
    metadata = {
        "algorithm": "non-negative logistic regression + isotonic calibration",
        "train_examples": len(train_examples),
        "calibration_examples": len(calibration_examples),
        "train_breach_rate": _rate([example.label for example in train_examples]),
        "calibration_breach_rate": _rate(cal_labels),
        "calibration_positives": positives,
        "calibration_missed_at_threshold": missed,
        "calibration_fnr_upper_95": wilson_upper_bound(missed, positives),
        "bootstrap_iterations": bootstrap_iterations,
        "bootstrap_seed": seed,
        "isotonic_knots": len(iso_x),
        "engine_version": "1.0.0",
        "policy_version": policy.version,
    }
    return CalibrationModel(
        feature_names=names,
        weights=weights,
        bias=bias,
        isotonic_x=iso_x,
        isotonic_y=iso_y,
        threshold=threshold,
        threshold_low=low,
        threshold_high=high,
        flag_threshold=flag_threshold,
        conformal_q=q,
        target_fnr=target_fnr,
        alpha=alpha,
        policy_sha256=policy.sha256,
        training=metadata,
    )


def _rate(values: Sequence[int]) -> float:
    return sum(values) / len(values) if values else 0.0


def train_and_save(
    *,
    train_calls: str | Path,
    train_labels: str | Path,
    calibration_calls: str | Path,
    calibration_labels: str | Path,
    policy: Policy,
    output_path: str | Path,
    target_fnr: float = 0.05,
    alpha: float = 0.10,
) -> CalibrationModel:
    train_examples, train_skipped = load_examples(train_calls, train_labels, policy)
    calibration_examples, calibration_skipped = load_examples(
        calibration_calls, calibration_labels, policy
    )
    if not train_examples:
        raise ValueError("training split produced no usable examples")
    if not calibration_examples:
        raise ValueError("calibration split produced no usable examples")
    model = train_model(train_examples, calibration_examples, policy, target_fnr=target_fnr, alpha=alpha)
    training = dict(model.training)
    training["skipped_train_records"] = train_skipped
    training["skipped_calibration_records"] = calibration_skipped
    model = CalibrationModel(
        feature_names=model.feature_names,
        weights=model.weights,
        bias=model.bias,
        isotonic_x=model.isotonic_x,
        isotonic_y=model.isotonic_y,
        threshold=model.threshold,
        threshold_low=model.threshold_low,
        threshold_high=model.threshold_high,
        flag_threshold=model.flag_threshold,
        conformal_q=model.conformal_q,
        target_fnr=model.target_fnr,
        alpha=model.alpha,
        policy_sha256=model.policy_sha256,
        training=training,
    )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(model.to_json(), encoding="utf-8")
    return model


def model_summary(model: CalibrationModel, policy: Policy) -> dict[str, Any]:
    ordered = sorted(zip(model.feature_names, model.weights), key=lambda item: item[1], reverse=True)
    return {
        "policy_version": policy.version,
        "feature_count": len(model.feature_names),
        "top_weights": ordered[:8],
        "threshold": model.threshold,
        "threshold_band": [model.threshold_low, model.threshold_high],
        "flag_threshold": model.flag_threshold,
        "conformal_q": model.conformal_q,
        "training": dict(model.training),
    }
