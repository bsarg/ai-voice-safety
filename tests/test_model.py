"""Model artifact integrity, calibration monotonicity and risk bounds."""

from __future__ import annotations

import json
import math

import pytest

from aegis.scoring import (
    CalibrationModel,
    conformal_quantile,
    isotonic_fit,
    isotonic_predict,
    quantile,
    select_threshold,
    wilson_upper_bound,
)


def test_committed_model_is_valid_and_policy_bound(trained_model, policy) -> None:
    assert trained_model.policy_sha256 == policy.sha256
    assert len(trained_model.feature_names) == len(trained_model.weights)
    assert all(weight >= 0.0 for weight in trained_model.weights)
    assert 0.0 <= trained_model.flag_threshold <= trained_model.threshold_low
    assert trained_model.threshold_low <= trained_model.threshold <= trained_model.threshold_high <= 1.0
    assert trained_model.sha256 and len(trained_model.sha256) == 64


def test_model_round_trip_preserves_hash_and_probability(trained_model) -> None:
    payload = json.loads(trained_model.to_json())
    restored = CalibrationModel.from_dict(payload)
    assert restored.sha256 == trained_model.sha256
    assert restored.threshold == trained_model.threshold
    features = {name: 0.0 for name in trained_model.feature_names}
    assert restored.probability(features) == trained_model.probability(features)


def test_tampered_model_is_rejected(trained_model) -> None:
    payload = json.loads(trained_model.to_json())
    payload["threshold"] = 0.01
    with pytest.raises(ValueError, match="hash mismatch"):
        CalibrationModel.from_dict(payload)


def test_negative_weights_are_rejected(trained_model) -> None:
    payload = json.loads(trained_model.to_json())
    payload["weights"][0] = -0.1
    with pytest.raises(ValueError, match="hash mismatch"):
        CalibrationModel.from_dict(payload)
    # Rehash so the semantic validation is exercised, not only the digest.
    from aegis.models import canonical_json, sha256_text

    payload.pop("sha256", None)
    payload["sha256"] = sha256_text(canonical_json(payload))
    with pytest.raises(ValueError, match="non-negative"):
        CalibrationModel.from_dict(payload)


def test_threshold_order_invariant_is_enforced(trained_model) -> None:
    payload = json.loads(trained_model.to_json())
    payload["threshold_low"] = payload["threshold"] + 0.2
    payload.pop("sha256", None)
    from aegis.models import canonical_json, sha256_text

    payload["sha256"] = sha256_text(canonical_json(payload))
    with pytest.raises(ValueError, match="ordering invariant"):
        CalibrationModel.from_dict(payload)


def test_isotonic_table_must_be_monotone(trained_model) -> None:
    payload = json.loads(trained_model.to_json())
    payload["isotonic_y"] = [1.0, 0.0] + list(payload["isotonic_y"][2:])
    payload.pop("sha256", None)
    from aegis.models import canonical_json, sha256_text

    payload["sha256"] = sha256_text(canonical_json(payload))
    with pytest.raises(ValueError, match="monotone"):
        CalibrationModel.from_dict(payload)


def test_probability_is_bounded_and_monotone_in_evidence(trained_model) -> None:
    baseline = {name: 0.0 for name in trained_model.feature_names}
    base = trained_model.probability(baseline)
    assert 0.0 <= base <= 1.0
    for name in trained_model.feature_names:
        bumped = dict(baseline)
        bumped[name] = 2.0
        value = trained_model.probability(bumped)
        assert 0.0 <= value <= 1.0
        assert value >= base - 1e-12


def test_isotonic_fit_is_monotone_and_handles_duplicates() -> None:
    xs, ys = isotonic_fit([0.1, 0.1, 0.2, 0.3, 0.4], [1, 0, 0, 1, 1])
    assert len(xs) == len(ys)
    assert list(xs) == sorted(set(xs))
    assert all(b >= a for a, b in zip(ys, ys[1:]))
    assert all(0.0 <= value <= 1.0 for value in ys)


def test_isotonic_predict_clips_outside_training_range() -> None:
    xs, ys = (0.2, 0.8), (0.0, 1.0)
    assert isotonic_predict(xs, ys, -1.0) == 0.0
    assert isotonic_predict(xs, ys, 2.0) == 1.0
    assert isotonic_predict(xs, ys, 0.5) == pytest.approx(0.5)


def test_select_threshold_chooses_lowest_feasible_candidate() -> None:
    points = [(0.0, 0), (0.5, 0), (0.8, 1), (0.9, 1), (1.0, 1)]
    assert select_threshold(points, target_fnr=0.05) == 0.8
    # No positives: conservative fallback.
    assert select_threshold([(0.0, 0), (1.0, 0)], target_fnr=0.05) == 0.5


def test_wilson_upper_bound_and_quantile_edges() -> None:
    assert wilson_upper_bound(0, 0) == 1.0
    assert wilson_upper_bound(0, 100) < 0.05
    assert wilson_upper_bound(50, 100) > 0.5
    assert quantile([], 0.5) == 0.0
    assert quantile([1.0], 0.5) == 1.0
    assert quantile([0.0, 1.0], 0.5) == pytest.approx(0.5)


def test_conformal_quantile_is_finite_and_conservative() -> None:
    points = [(0.1, 0), (0.2, 0), (0.9, 1), (0.95, 1)]
    q = conformal_quantile(points, alpha=0.10)
    assert 0.0 <= q <= 1.0
    assert q >= 0.1
