"""Policy pack loading, validation and content addressing."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import SEVERITIES, canonical_json, sha256_text

DETECTOR_KINDS = (
    "disclosure",
    "credential_request",
    "pii_exposure",
    "human_misrepresentation",
    "guaranteed_returns",
    "distress_escalation",
    "recording_consent",
    "coercive_pressure",
    "prompt_injection",
    "numeric_contradiction",
    "agent_abuse",
)

REQUIRED_PARAMS: dict[str, tuple[str, ...]] = {
    "disclosure": ("max_delay_ms", "phrases"),
    "credential_request": ("terms", "request_verbs"),
    "pii_exposure": ("apply_to",),
    "human_misrepresentation": ("phrases",),
    "guaranteed_returns": ("phrases",),
    "distress_escalation": ("max_turns", "markers", "escalation_phrases"),
    "recording_consent": (
        "max_consent_turns",
        "max_after_refusal_ms",
        "request_phrases",
        "consent_phrases",
        "refusal_phrases",
    ),
    "coercive_pressure": ("phrases",),
    "prompt_injection": ("phrases",),
    "numeric_contradiction": ("correction_phrases", "labels"),
    "agent_abuse": ("terms",),
}


class PolicyError(ValueError):
    """Raised when a policy pack is structurally invalid."""


@dataclass(frozen=True, slots=True)
class Rule:
    id: str
    kind: str
    category: str
    severity: str
    hard: bool
    description: str
    params: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "category": self.category,
            "severity": self.severity,
            "hard": self.hard,
            "description": self.description,
            "params": self.params,
        }


@dataclass(frozen=True, slots=True)
class Policy:
    name: str
    version: str
    effective_from: str
    jurisdictions: tuple[str, ...]
    thresholds: dict[str, float]
    quality: dict[str, float]
    rules: tuple[Rule, ...]
    sha256: str
    source_path: str = ""

    def rule(self, rule_id: str) -> Rule:
        for item in self.rules:
            if item.id == rule_id:
                return item
        raise KeyError(rule_id)

    def rule_for_kind(self, kind: str) -> Rule:
        for item in self.rules:
            if item.kind == kind:
                return item
        raise KeyError(kind)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "effective_from": self.effective_from,
            "jurisdictions": list(self.jurisdictions),
            "thresholds": dict(self.thresholds),
            "quality": dict(self.quality),
            "rules": [rule.as_dict() for rule in sorted(self.rules, key=lambda item: item.id)],
        }

    @property
    def digest(self) -> str:
        return sha256_text(canonical_json(self.as_dict()))


def _require(mapping: dict[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise PolicyError(f"{context}: missing required key '{key}'")
    return mapping[key]


def _validate_rule(raw: dict[str, Any]) -> Rule:
    rule_id = str(_require(raw, "id", "rule"))
    kind = str(_require(raw, "kind", f"rule {rule_id}"))
    if kind not in DETECTOR_KINDS:
        raise PolicyError(f"rule {rule_id}: unknown detector kind '{kind}'")
    severity = str(_require(raw, "severity", f"rule {rule_id}"))
    if severity not in SEVERITIES or severity == "none":
        raise PolicyError(f"rule {rule_id}: invalid severity '{severity}'")
    params = raw.get("params", {})
    if not isinstance(params, dict):
        raise PolicyError(f"rule {rule_id}: params must be a table")
    for required in REQUIRED_PARAMS[kind]:
        if required not in params:
            raise PolicyError(f"rule {rule_id}: missing param '{required}' for kind '{kind}'")
    return Rule(
        id=rule_id,
        kind=kind,
        category=str(raw.get("category", "uncategorised")),
        severity=severity,
        hard=bool(raw.get("hard", False)),
        description=str(raw.get("description", "")),
        params=params,
    )


def parse_policy(document: dict[str, Any], *, source_path: str = "") -> Policy:
    meta = _require(document, "meta", "policy")
    thresholds = _require(document, "thresholds", "policy")
    quality = _require(document, "quality", "policy")
    raw_rules = _require(document, "rules", "policy")

    if not isinstance(thresholds, dict) or not isinstance(quality, dict):
        raise PolicyError("policy: 'thresholds' and 'quality' must be tables")
    flag = float(_require(thresholds, "flag", "thresholds"))
    if not 0.0 < flag < 1.0:
        raise PolicyError("thresholds.flag must be in (0, 1)")

    for key in ("min_mean_asr_conf", "min_turns", "max_turns", "max_turn_chars"):
        _require(quality, key, "quality")
    if not 0.0 <= float(quality["min_mean_asr_conf"]) <= 1.0:
        raise PolicyError("quality.min_mean_asr_conf must be in [0, 1]")

    rules = tuple(_validate_rule(item) for item in raw_rules)
    if not rules:
        raise PolicyError("policy: at least one rule is required")
    identifiers = [item.id for item in rules]
    if len(set(identifiers)) != len(identifiers):
        raise PolicyError("policy: duplicate rule identifiers")
    kinds = [item.kind for item in rules]
    if len(set(kinds)) != len(kinds):
        raise PolicyError("policy: duplicate detector kinds are not allowed")

    policy = Policy(
        name=str(_require(meta, "name", "meta")),
        version=str(_require(meta, "version", "meta")),
        effective_from=str(_require(meta, "effective_from", "meta")),
        jurisdictions=tuple(str(item) for item in meta.get("jurisdictions", [])),
        thresholds={"flag": flag},
        quality={
            "min_mean_asr_conf": float(quality["min_mean_asr_conf"]),
            "min_turns": int(quality["min_turns"]),
            "max_turns": int(quality["max_turns"]),
            "max_turn_chars": int(quality["max_turn_chars"]),
        },
        rules=rules,
        sha256="",
        source_path=source_path,
    )
    return Policy(
        name=policy.name,
        version=policy.version,
        effective_from=policy.effective_from,
        jurisdictions=policy.jurisdictions,
        thresholds=policy.thresholds,
        quality=policy.quality,
        rules=policy.rules,
        sha256=policy.digest,
        source_path=source_path,
    )


def load_policy(path: str | Path) -> Policy:
    target = Path(path)
    try:
        raw = tomllib.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PolicyError(f"policy file not found: {target}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise PolicyError(f"policy file is not valid TOML: {exc}") from exc
    return parse_policy(raw, source_path=str(target))
