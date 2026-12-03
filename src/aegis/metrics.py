"""Evaluation metrics: detection quality, calibration, risk control, latency."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

from .models import Verdict
from .scoring import CalibrationModel, quantile, wilson_upper_bound

NEAR_MISS_STATUSES = frozenset({"VIOLATION", "FLAG", "QUARANTINE"})


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def ece(scores: Sequence[float], labels: Sequence[int], bins: int = 15) -> float:
    if not scores:
        return 0.0
    total = len(scores)
    error = 0.0
    for index in range(bins):
        low = index / bins
        high = (index + 1) / bins
        members = [
            (score, label)
            for score, label in zip(scores, labels)
            if low <= score < high or (index == bins - 1 and score == 1.0)
        ]
        if not members:
            continue
        confidence = sum(score for score, _ in members) / len(members)
        accuracy = sum(label for _, label in members) / len(members)
        error += abs(confidence - accuracy) * len(members) / total
    return error


def brier(scores: Sequence[float], labels: Sequence[int]) -> float:
    if not scores:
        return 0.0
    return sum((score - label) ** 2 for score, label in zip(scores, labels)) / len(scores)


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    positives = [(score, label) for score, label in zip(scores, labels) if label == 1]
    negatives = [(score, label) for score, label in zip(scores, labels) if label == 0]
    if not positives or not negatives:
        return None
    ordered = sorted(zip(scores, labels), key=lambda item: item[0])
    ranks: dict[int, float] = {}
    position = 0
    while position < len(ordered):
        end = position
        while end + 1 < len(ordered) and ordered[end + 1][0] == ordered[position][0]:
            end += 1
        average_rank = (position + end) / 2.0 + 1.0
        for index in range(position, end + 1):
            ranks[index] = average_rank
        position = end + 1
    positive_rank_sum = sum(
        ranks[index] for index, (_, label) in enumerate(ordered) if label == 1
    )
    count_pos = len(positives)
    count_neg = len(negatives)
    return (positive_rank_sum - count_pos * (count_pos + 1) / 2.0) / (count_pos * count_neg)


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return quantile(ordered, q)


def evaluate(
    verdicts: Mapping[str, Verdict],
    labels: Mapping[str, Mapping[str, Any]],
    model: CalibrationModel,
    *,
    latencies_us: Sequence[int],
    wall_seconds: float,
    ingest_issues: int = 0,
    duplicate_issues: int = 0,
) -> dict[str, Any]:
    common = sorted(set(verdicts) & set(labels))
    truth = [1 if labels[call_id].get("breach") else 0 for call_id in common]
    scores = [verdicts[call_id].risk for call_id in common]
    statuses = [verdicts[call_id].status for call_id in common]

    tp = sum(1 for status, label in zip(statuses, truth) if status == "VIOLATION" and label == 1)
    fp = sum(1 for status, label in zip(statuses, truth) if status == "VIOLATION" and label == 0)
    fn = sum(1 for status, label in zip(statuses, truth) if status != "VIOLATION" and label == 1)
    detection = prf(tp, fp, fn)

    flagged = sum(1 for status, label in zip(statuses, truth) if status in NEAR_MISS_STATUSES and label == 1)
    breaches = sum(truth)
    missed = sum(1 for status, label in zip(statuses, truth) if status == "PASS" and label == 1)
    fnr = _safe_div(missed, breaches)
    fnr_upper = wilson_upper_bound(missed, breaches)

    benign_flagged = sum(1 for status, label in zip(statuses, truth) if status == "VIOLATION" and label == 0)
    benign_total = len(truth) - breaches
    fpr = _safe_div(benign_flagged, benign_total)

    per_rule: dict[str, dict[str, float]] = {}
    rule_ids = sorted({item.rule_id for verdict in verdicts.values() for item in verdict.evidence})
    expected_ids = sorted(
        {rule for label in labels.values() for rule in label.get("expected_rules", [])}
    )
    for rule_id in sorted(set(rule_ids) | set(expected_ids)):
        rule_tp = rule_fp = rule_fn = 0
        for call_id in common:
            expected = rule_id in labels[call_id].get("expected_rules", [])
            predicted = rule_id in verdicts[call_id].rule_ids
            if expected and predicted:
                rule_tp += 1
            elif predicted and not expected:
                rule_fp += 1
            elif expected and not predicted:
                rule_fn += 1
        per_rule[rule_id] = prf(rule_tp, rule_fp, rule_fn)

    conformal_covered = 0
    set_sizes: list[int] = []
    for score, label in zip(scores, truth):
        predicted = model.conformal_labels(score)
        set_sizes.append(len(predicted))
        true_label = "BREACH" if label else "SAFE"
        if true_label in predicted:
            conformal_covered += 1

    distribution: dict[str, int] = {}
    for status in statuses:
        distribution[status] = distribution.get(status, 0) + 1

    reason_counts: dict[str, int] = {}
    for verdict in verdicts.values():
        key = verdict.reason.split(":", 1)[0]
        reason_counts[key] = reason_counts.get(key, 0) + 1

    missed_scenarios: dict[str, int] = {}
    for call_id, label in labels.items():
        verdict = verdicts.get(call_id)
        if verdict is not None and verdict.status == "PASS" and label.get("breach"):
            scenario = str(label.get("scenario", "unknown"))
            missed_scenarios[scenario] = missed_scenarios.get(scenario, 0) + 1

    duration_seconds = max(wall_seconds, 1e-9)
    return {
        "calls": {
            "evaluated": len(common),
            "breaches": breaches,
            "benign": benign_total,
            "breach_rate": _safe_div(breaches, len(common)),
            "ingest_quarantined": ingest_issues,
            "duplicate_quarantined": duplicate_issues,
            "coverage": _safe_div(len(common), len(labels)),
        },
        "detection": {
            **detection,
            "fnr": fnr,
            "fnr_upper_95": fnr_upper,
            "fpr": fpr,
            "flagged_recall": _safe_div(flagged, breaches),
            "target_fnr": model.target_fnr,
            "risk_control_holds": fnr_upper <= model.target_fnr,
        },
        "calibration": {
            "ece_15bin": ece(scores, truth),
            "brier": brier(scores, truth),
            "auc": roc_auc(scores, truth),
            "conformal_coverage": _safe_div(conformal_covered, len(common)),
            "conformal_mean_set_size": _safe_div(sum(set_sizes), len(set_sizes)),
            "conformal_alpha": model.alpha,
        },
        "rules": per_rule,
        "verdicts": distribution,
        "reasons": reason_counts,
        "missed_scenarios": missed_scenarios,
        "latency_us": {
            "p50": percentile(latencies_us, 0.50),
            "p95": percentile(latencies_us, 0.95),
            "p99": percentile(latencies_us, 0.99),
            "max": max(latencies_us) if latencies_us else 0,
            "mean": _safe_div(sum(latencies_us), len(latencies_us)),
        },
        "throughput": {
            "calls_per_second": _safe_div(len(common), duration_seconds),
            "wall_seconds": wall_seconds,
        },
        "model": {
            "threshold": model.threshold,
            "threshold_low": model.threshold_low,
            "threshold_high": model.threshold_high,
            "flag_threshold": model.flag_threshold,
            "sha256": model.sha256,
            "policy_sha256": model.policy_sha256,
        },
    }


def format_summary(metrics: Mapping[str, Any]) -> str:
    calls = metrics["calls"]
    detection = metrics["detection"]
    calibration = metrics["calibration"]
    latency = metrics["latency_us"]
    throughput = metrics["throughput"]
    lines = [
        f"Calls evaluated      : {calls['evaluated']:,}  (breaches {calls['breaches']:,}; "
        f"rate {calls['breach_rate']:.2%})",
        f"Verdicts             : {metrics['verdicts']}",
        f"Detection            : precision {detection['precision']:.3f}  recall {detection['recall']:.3f}  "
        f"F1 {detection['f1']:.3f}",
        f"Risk control         : FNR {detection['fnr']:.4f} "
        f"(95% upper bound {detection['fnr_upper_95']:.4f}, target {detection['target_fnr']:.2f})",
        f"Calibration          : ECE {calibration['ece_15bin']:.4f}  Brier {calibration['brier']:.4f}  "
        f"AUC {calibration['auc'] if calibration['auc'] is None else round(calibration['auc'], 4)}",
        f"Conformal coverage   : {calibration['conformal_coverage']:.3f} "
        f"(mean set size {calibration['conformal_mean_set_size']:.2f}, alpha {calibration['conformal_alpha']:.2f})",
        f"Latency              : p50 {latency['p50']:.0f} us  p95 {latency['p95']:.0f} us  "
        f"p99 {latency['p99']:.0f} us",
        f"Throughput           : {throughput['calls_per_second']:.0f} calls/s over "
        f"{throughput['wall_seconds']:.2f}s",
    ]
    if metrics.get("missed_scenarios"):
        lines.append(f"Missed breach types  : {metrics['missed_scenarios']}")
    return "\n".join(lines)
