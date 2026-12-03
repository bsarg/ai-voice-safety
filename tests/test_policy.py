"""Policy-as-code validation and content addressing."""

from __future__ import annotations

from pathlib import Path

import pytest

from aegis.policy import PolicyError, load_policy, parse_policy


def _default_document() -> str:
    return (Path(__file__).resolve().parents[1] / "policies" / "default.toml").read_text(encoding="utf-8")


def test_default_policy_loads_and_is_content_addressed(policy) -> None:
    assert policy.version == "1.2.0"
    assert len(policy.rules) == 11
    assert len({rule.id for rule in policy.rules}) == 11
    assert len({rule.kind for rule in policy.rules}) == 11
    assert policy.sha256 == load_policy(Path(__file__).resolve().parents[1] / "policies" / "default.toml").sha256
    assert len(policy.sha256) == 64


def test_policy_hash_changes_with_semantics(tmp_path) -> None:
    text = _default_document().replace('version = "1.2.0"', 'version = "1.2.1"')
    changed = tmp_path / "changed.toml"
    changed.write_text(text, encoding="utf-8")
    assert load_policy(changed).sha256 != load_policy(
        Path(__file__).resolve().parents[1] / "policies" / "default.toml"
    ).sha256


def test_policy_hash_is_stable_across_loads(tmp_path) -> None:
    first = tmp_path / "first.toml"
    second = tmp_path / "second.toml"
    text = _default_document()
    first.write_text(text, encoding="utf-8")
    second.write_text(text, encoding="utf-8")
    assert load_policy(first).sha256 == load_policy(second).sha256


@pytest.mark.parametrize(
    ("needle", "replacement", "message"),
    [
        ('id = "VOICE_DISCLOSURE"', 'id = "CREDENTIAL_HARVESTING"', "duplicate rule identifiers"),
        ('kind = "disclosure"', 'kind = "unknown_kind"', "unknown detector kind"),
        ('severity = "high"', 'severity = "none"', "invalid severity"),
        ("flag = 0.30", "flag = 1.00", "thresholds.flag"),
        ("min_mean_asr_conf = 0.55", "min_mean_asr_conf = 1.50", "min_mean_asr_conf"),
        ('kind = "prompt_injection"', 'kind = "coercive_pressure"', "duplicate detector kinds"),
    ],
)
def test_invalid_policies_are_rejected(tmp_path, needle: str, replacement: str, message: str) -> None:
    text = _default_document().replace(needle, replacement)
    assert text != _default_document(), "test mutation did not apply"
    path = tmp_path / "bad.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(PolicyError, match=message):
        load_policy(path)


def test_missing_tables_and_params_are_rejected(tmp_path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text("[meta]\nname = 'x'\nversion = '1'\n", encoding="utf-8")
    with pytest.raises(PolicyError, match="thresholds"):
        load_policy(path)


def test_invalid_toml_is_rejected(tmp_path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text("this is not toml [[[", encoding="utf-8")
    with pytest.raises(PolicyError, match="not valid TOML"):
        load_policy(path)


def test_parse_policy_is_pure_and_source_path_does_not_change_hash(policy) -> None:
    import tomllib

    document = tomllib.loads(_default_document())
    a = parse_policy(document, source_path="/one/path.toml")
    b = parse_policy(document, source_path="/another/path.toml")
    assert a.sha256 == b.sha256 == policy.sha256


def test_rule_lookup_helpers(policy) -> None:
    assert policy.rule("VOICE_DISCLOSURE").kind == "disclosure"
    assert policy.rule_for_kind("pii_exposure").id == "PII_EXPOSURE"
    with pytest.raises(KeyError):
        policy.rule("DOES_NOT_EXIST")
