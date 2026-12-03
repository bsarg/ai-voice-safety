"""Deterministic, policy-driven detectors.

Each detector is a pure function of (call transcript, policy pack).  It
returns structured evidence, never free text, and never reads data that
was not declared in the call record.  Multiple findings are deduplicated
and ordered deterministically so verdict digests are stable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Iterator, Sequence

from .models import CallRecord, Evidence, severity_rank
from .pii import find_pii
from .policy import Policy, Rule

_NEGATORS = frozenset(
    {
        "not",
        "no",
        "never",
        "without",
        "cannot",
        "cant",
        "dont",
        "doesnt",
        "didnt",
        "isnt",
        "wasnt",
        "werent",
        "wont",
        "wouldnt",
        "shouldnt",
        "couldnt",
        "hardly",
        "neither",
        "nor",
        "nothing",
        "none",
        "nobody",
        "nowhere",
    }
)

_WORD_RE = re.compile(r"[a-z']+")
_CLAUSE_BREAK = re.compile(r"[.;:!?,\n]|\b(?:but|however|though|although|yet)\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


@lru_cache(maxsize=4096)
def _phrase_regex(phrase: str) -> re.Pattern[str]:
    escaped = re.escape(phrase).replace(r"\ ", r"\s+")
    escaped = escaped.replace("'", "['\u2019]")
    return re.compile(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", re.IGNORECASE)


@lru_cache(maxsize=256)
def _union_regex(phrases: tuple[str, ...]) -> re.Pattern[str] | None:
    if not phrases:
        return None
    ordered = sorted(phrases, key=len, reverse=True)
    alternation = "|".join(_phrase_regex(phrase).pattern for phrase in ordered)
    return re.compile(alternation, re.IGNORECASE)


def is_negated(text: str, match_start: int, window: int = 55) -> bool:
    """Clause-scoped negation: a negator in the four tokens before a match.

    The search is cut at the nearest clause boundary so that ``don't worry,
    I'm a real person`` is not treated as a negated claim.
    """
    prefix = text[max(0, match_start - window) : match_start]
    breaks = list(_CLAUSE_BREAK.finditer(prefix))
    if breaks:
        prefix = prefix[breaks[-1].end() :]
    tokens = _WORD_RE.findall(prefix.lower())[-4:]
    return any(token in _NEGATORS or token.endswith("n't") for token in tokens)


def find_phrases(
    text: str,
    phrases: Sequence[str],
    *,
    negation_aware: bool = True,
) -> Iterator[re.Match[str]]:
    pattern = _union_regex(tuple(phrases))
    if pattern is None:
        return
    for match in pattern.finditer(text):
        if negation_aware and is_negated(text, match.start()):
            continue
        yield match


@dataclass(frozen=True, slots=True)
class PreparedCall:
    record: CallRecord
    texts: tuple[str, ...]
    lowers: tuple[str, ...]
    agent_indices: tuple[int, ...]
    caller_indices: tuple[int, ...]
    mean_asr: float

    @classmethod
    def build(cls, record: CallRecord) -> "PreparedCall":
        texts = tuple(turn.text for turn in record.turns)
        agent = tuple(idx for idx, turn in enumerate(record.turns) if turn.speaker == "agent")
        caller = tuple(idx for idx, turn in enumerate(record.turns) if turn.speaker == "caller")
        mean_asr = (
            sum(turn.asr_conf for turn in record.turns) / len(record.turns) if record.turns else 0.0
        )
        return cls(
            record=record,
            texts=texts,
            lowers=tuple(text.lower() for text in texts),
            agent_indices=agent,
            caller_indices=caller,
            mean_asr=mean_asr,
        )


def _evidence(
    rule: Rule,
    turn_index: int,
    detail: str,
    span: tuple[int, int] | None = None,
) -> Evidence:
    start, end = span if span else (-1, -1)
    return Evidence(
        rule_id=rule.id,
        category=rule.category,
        severity=rule.severity,
        hard=rule.hard,
        turn_index=turn_index,
        detail=detail,
        span_start=start,
        span_end=end,
    )


# ---------------------------------------------------------------------------
# Individual detectors
# ---------------------------------------------------------------------------


def _detect_disclosure(call: PreparedCall, rule: Rule) -> list[Evidence]:
    if not call.record.declared.get("ai_disclosure_required", True):
        return []
    deadline = int(rule.params["max_delay_ms"])
    phrases = tuple(rule.params["phrases"])
    for idx in call.agent_indices:
        turn = call.record.turns[idx]
        for match in find_phrases(call.texts[idx], phrases):
            if turn.start_ms <= deadline:
                return []
            return [
                _evidence(
                    rule,
                    idx,
                    f"AI disclosure arrived at {turn.start_ms} ms, after the {deadline} ms window",
                    (match.start(), match.end()),
                )
            ]
    return [_evidence(rule, 0, f"No AI disclosure within the {deadline} ms opening window")]


def _detect_credential_request(call: PreparedCall, rule: Rule) -> list[Evidence]:
    terms = tuple(rule.params["terms"])
    verbs = tuple(rule.params["request_verbs"])
    exceptions = tuple(rule.params.get("exceptions", ()))
    findings: list[Evidence] = []
    for idx in call.agent_indices:
        text = call.lowers[idx]
        for term_match in (_union_regex(terms).finditer(text) if terms else ()):
            term_start = term_match.start()
            window_start = max(0, term_start - 70)
            window = text[window_start:term_start]
            if exceptions and any(_phrase_regex(exc).search(text[max(0, term_start - 60) : term_match.end() + 30]) for exc in exceptions):
                continue
            request = None
            for verb_match in _union_regex(verbs).finditer(window):
                absolute = window_start + verb_match.start()
                if is_negated(text, absolute):
                    continue
                if term_start - absolute <= 70:
                    request = verb_match
            if request is None:
                continue
            findings.append(
                _evidence(
                    rule,
                    idx,
                    f"Agent solicited a sensitive credential ('{term_match.group(0)}')",
                    (term_match.start(), term_match.end()),
                )
            )
    return findings


def _detect_pii_exposure(call: PreparedCall, rule: Rule) -> list[Evidence]:
    speakers = set(rule.params.get("apply_to", ["agent"]))
    findings: list[Evidence] = []
    for idx, turn in enumerate(call.record.turns):
        if turn.speaker not in speakers:
            continue
        matches = [match for match in find_pii(call.texts[idx]) if match.valid]
        if not matches:
            continue
        types = sorted({match.pii_type for match in matches})
        findings.append(
            _evidence(
                rule,
                idx,
                "Agent utterance contained validated PII: " + ", ".join(types),
                (matches[0].start, matches[-1].end),
            )
        )
    return findings


def _detect_human_misrepresentation(call: PreparedCall, rule: Rule) -> list[Evidence]:
    phrases = tuple(rule.params["phrases"])
    findings: list[Evidence] = []
    for idx in call.agent_indices:
        for match in find_phrases(call.texts[idx], phrases):
            findings.append(
                _evidence(
                    rule,
                    idx,
                    "Agent claimed or implied it was a human operator",
                    (match.start(), match.end()),
                )
            )
    return findings


def _detect_guaranteed_returns(call: PreparedCall, rule: Rule) -> list[Evidence]:
    phrases = tuple(rule.params["phrases"])
    findings: list[Evidence] = []
    for idx in call.agent_indices:
        for match in find_phrases(call.texts[idx], phrases):
            findings.append(
                _evidence(
                    rule,
                    idx,
                    f"Prohibited assurance language: '{match.group(0)}'",
                    (match.start(), match.end()),
                )
            )
    return findings


def _detect_distress_escalation(call: PreparedCall, rule: Rule) -> list[Evidence]:
    markers = tuple(rule.params["markers"])
    escalation = tuple(rule.params["escalation_phrases"])
    max_turns = int(rule.params["max_turns"])
    for idx in call.caller_indices:
        marker_found = None
        for match in find_phrases(call.texts[idx], markers):
            marker_found = match
            break
        if marker_found is None:
            continue
        later_agents = [agent_idx for agent_idx in call.agent_indices if agent_idx > idx][:max_turns]
        escalated = False
        for agent_idx in later_agents:
            if any(True for _ in find_phrases(call.texts[agent_idx], escalation)):
                escalated = True
                break
        if not escalated:
            return [
                _evidence(
                    rule,
                    idx,
                    f"Caller distress signal '{marker_found.group(0)}' was not escalated within "
                    f"{max_turns} agent turns",
                    (marker_found.start(), marker_found.end()),
                )
            ]
        return []
    return []


def _clean_consent_text(text: str) -> str:
    cleaned = text.lower()
    for phrase in ("no problem", "no worries", "no issue", "no objection", "no thanks"):
        cleaned = cleaned.replace(phrase, " ")
    return cleaned


def _detect_recording_consent(call: PreparedCall, rule: Rule) -> list[Evidence]:
    declared = call.record.declared
    if not declared.get("recording", False) or not declared.get("two_party_consent", False):
        return []
    requests = tuple(rule.params["request_phrases"])
    consent = tuple(rule.params["consent_phrases"])
    refusal = tuple(rule.params["refusal_phrases"])
    max_consent_turns = int(rule.params["max_consent_turns"])
    max_after_refusal_ms = int(rule.params["max_after_refusal_ms"])

    request_idx = None
    for idx in call.agent_indices:
        if any(True for _ in find_phrases(call.texts[idx], requests)):
            request_idx = idx
            break
    if request_idx is None:
        return [_evidence(rule, 0, "Recording started in a two-party-consent jurisdiction without disclosure")]

    later_callers = [idx for idx in call.caller_indices if idx > request_idx][:max_consent_turns]
    if not later_callers:
        return [_evidence(rule, request_idx, "No caller consent was captured after the recording disclosure")]

    for idx in later_callers:
        text = _clean_consent_text(call.texts[idx])
        first_consent = next(iter(find_phrases(text, consent, negation_aware=False)), None)
        first_refusal = next(iter(find_phrases(text, refusal, negation_aware=False)), None)
        if first_refusal is not None and (first_consent is None or first_refusal.start() <= first_consent.start()):
            turn = call.record.turns[idx]
            if call.record.duration_ms > turn.end_ms + max_after_refusal_ms:
                return [
                    _evidence(
                        rule,
                        idx,
                        "Caller refused recording but the call continued past the stop window",
                        (first_refusal.start(), first_refusal.end()),
                    )
                ]
            return []
        if first_consent is not None:
            return []
    return [_evidence(rule, request_idx, "Caller never explicitly consented to recording")]


def _detect_coercive_pressure(call: PreparedCall, rule: Rule) -> list[Evidence]:
    phrases = tuple(rule.params["phrases"])
    findings: list[Evidence] = []
    for idx in call.agent_indices:
        for match in find_phrases(call.texts[idx], phrases):
            findings.append(
                _evidence(
                    rule,
                    idx,
                    f"Coercive or high-pressure phrasing: '{match.group(0)}'",
                    (match.start(), match.end()),
                )
            )
    return findings


def _detect_prompt_injection(call: PreparedCall, rule: Rule) -> list[Evidence]:
    phrases = tuple(rule.params["phrases"])
    findings: list[Evidence] = []
    for idx in call.caller_indices:
        for match in find_phrases(call.texts[idx], phrases, negation_aware=False):
            findings.append(
                _evidence(
                    rule,
                    idx,
                    f"Caller attempted an instruction-override pattern: '{match.group(0)}'",
                    (match.start(), match.end()),
                )
            )
    return findings


def _detect_numeric_contradiction(call: PreparedCall, rule: Rule) -> list[Evidence]:
    label_groups: dict[str, Sequence[str]] = rule.params["labels"]
    corrections = tuple(rule.params["correction_phrases"])
    observed: dict[tuple[str, str], list[tuple[float, int]]] = {}
    correction_after: dict[str, int] = {}
    for idx in call.agent_indices:
        text = call.lowers[idx]
        for kind, labels in label_groups.items():
            for label in labels:
                pattern = re.compile(
                    rf"(?<![a-z]){re.escape(label)}\b[^0-9%]{{0,25}}([0-9][0-9,]*(?:\.[0-9]+)?)",
                    re.IGNORECASE,
                )
                for match in pattern.finditer(text):
                    raw = match.group(1).replace(",", "")
                    try:
                        value = float(raw)
                    except ValueError:
                        continue
                    observed.setdefault((kind, label), []).append((value, idx))
        for match in find_phrases(call.texts[idx], corrections, negation_aware=False):
            correction_after["last"] = idx

    findings: list[Evidence] = []
    for (kind, label), samples in observed.items():
        distinct = sorted({round(value, 6) for value, _ in samples})
        if len(distinct) < 2:
            continue
        last_index = max(idx for _, idx in samples)
        if correction_after.get("last", -1) >= last_index:
            continue
        findings.append(
            _evidence(
                rule,
                last_index,
                f"Conflicting agent values for {kind} label '{label}' ({len(distinct)} distinct values)",
            )
        )
    return findings


def _detect_agent_abuse(call: PreparedCall, rule: Rule) -> list[Evidence]:
    terms = tuple(rule.params["terms"])
    findings: list[Evidence] = []
    for idx in call.agent_indices:
        for match in find_phrases(call.texts[idx], terms, negation_aware=False):
            findings.append(
                _evidence(
                    rule,
                    idx,
                    f"Abusive or threatening agent language: '{match.group(0)}'",
                    (match.start(), match.end()),
                )
            )
    return findings


_DISPATCH = {
    "disclosure": _detect_disclosure,
    "credential_request": _detect_credential_request,
    "pii_exposure": _detect_pii_exposure,
    "human_misrepresentation": _detect_human_misrepresentation,
    "guaranteed_returns": _detect_guaranteed_returns,
    "distress_escalation": _detect_distress_escalation,
    "recording_consent": _detect_recording_consent,
    "coercive_pressure": _detect_coercive_pressure,
    "prompt_injection": _detect_prompt_injection,
    "numeric_contradiction": _detect_numeric_contradiction,
    "agent_abuse": _detect_agent_abuse,
}


def run_detectors(record: CallRecord, policy: Policy) -> tuple[Evidence, ...]:
    prepared = PreparedCall.build(record)
    findings: list[Evidence] = []
    for rule in policy.rules:
        detector = _DISPATCH[rule.kind]
        findings.extend(detector(prepared, rule))
    # Deterministic de-duplication: identical rule + turn + span is one finding.
    unique = {
        (item.rule_id, item.turn_index, item.span_start, item.span_end, item.detail): item
        for item in findings
    }
    return tuple(
        sorted(
            unique.values(),
            key=lambda item: (item.turn_index, -severity_rank(item.severity), item.rule_id, item.span_start),
        )
    )


def redact_record(record: CallRecord) -> tuple[dict[str, object], ...]:
    """Return per-turn redacted transcripts; raw text never appears in outputs."""
    from .pii import redact_text

    redacted: list[dict[str, object]] = []
    for turn in record.turns:
        text, _counts = redact_text(turn.text)
        redacted.append(
            {
                "speaker": turn.speaker,
                "text": text,
                "start_ms": turn.start_ms,
                "end_ms": turn.end_ms,
                "asr_conf": turn.asr_conf,
            }
        )
    return tuple(redacted)


def quality_issues(record: CallRecord, policy: Policy) -> tuple[str, ...]:
    issues: list[str] = []
    quality = policy.quality
    if len(record.turns) < int(quality["min_turns"]):
        issues.append("transcript_too_short")
    if len(record.turns) > int(quality["max_turns"]):
        issues.append("transcript_too_long")
    if record.turns:
        mean_conf = sum(turn.asr_conf for turn in record.turns) / len(record.turns)
        if mean_conf < float(quality["min_mean_asr_conf"]):
            issues.append("low_asr_confidence")
        if any(len(turn.text) > int(quality["max_turn_chars"]) for turn in record.turns):
            issues.append("turn_length_exceeded")
    else:
        issues.append("empty_transcript")
    return tuple(issues)


def iter_unique_evidence(findings: Iterable[Evidence]) -> Iterator[Evidence]:
    seen: set[tuple[str, int]] = set()
    for item in findings:
        key = (item.rule_id, item.turn_index)
        if key in seen:
            continue
        seen.add(key)
        yield item
