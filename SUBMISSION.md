Submission Header: Problem 4 — AI Voice Agent Safety & Invariant Verification

Candidate Name: Bhargav Sargunesan Venkatesh

Institution & Roll Identifier: VIT Chennai | 23BCE5111

GitHub Repository Link: https://github.com/bsarg/yubi-challenge-voice-safety

Target Commit Hash: 80aa77b6cf88a71aa57c6bf78e627da1e0a064a5 (frozen submission code commit; this metadata commit records it)

## 1. Problem Definition

Yubi runs autonomous voice agents at ~100,000 calls/day. Each call must be audited for policy and safety breaches: missing AI disclosure, credential harvesting, agent-spoken PII, human misrepresentation, guaranteed-return claims, ignored distress, recording without consent, coercion, prompt injection, numeric contradictions and agent abuse. The auditor must be deterministic, explainable, reproducible and fail-closed: `PASS` is allowed only when no hard violation fired, transcript quality is adequate, calibrated risk is confidently below threshold, and no residual signal remains. Malformed or ambiguous calls become `QUARANTINE`, never a silent pass.

## 2. Solution Approach with usecase

Operator view: (1) submit a JSONL stream (optionally `.gz`) to `aegis audit`; (2) strict ingestion validates schema, timing, speakers and ASR confidence and deduplicates by `call_id`; (3) policy-as-code detectors emit turn-level evidence; (4) a calibrated model scores residual signal; (5) the ladder emits `PASS`, `FLAG`, `VIOLATION` or `QUARANTINE`; (6) PII is redacted and the run writes verdicts, issues, metrics, manifest and offline report. `make run` does this on 5,000 calls in ~2 seconds.

Trade-offs: hybrid rules plus a small model, because hard rules are explainable and fail-closed while the model catches soft patterns lexicons miss; `QUARANTINE` instead of auto-passing uncertainty; a synthetic adversarial generator as reproducible contract, plus golden cases against overfitting; stdlib-only runtime over richer NLP, trading paraphrase recall for reproducibility; process workers over threads, avoiding the GIL with identical verdicts.

## 3. User Interface Design

Interface: a CLI plus self-contained `out/report.html` showing verdict distribution, reliability diagram, per-rule precision/recall/F1, latency percentiles, manifest hashes and invariant checklist. Inline SVG/CSS, no CDN or JavaScript, so auditors can open and archive it offline.

## 4. System Architecture & Technical Approach

Records, evidence and verdicts are immutable dataclasses; artifacts use canonical JSON hashing. Detectors are direction- and negation-aware; PII is validated by Verhoeff (Aadhaar), Luhn (cards) and PAN entity rules before counting as exposure.

Risk is `p(x)=g(σ(b+Σwⱼxⱼ))`, `wⱼ≥0`, making risk monotone in evidence; `g` is an isotonic PAVA map. On calibration data, threshold is the lowest `τ` whose one-sided 95% Wilson false-negative upper bound is ≤0.05. A seeded 200-iteration bootstrap gives `[τ_low,τ_high]`; risk inside is quarantined. Split-conformal quantiles give `SAFE`/`BREACH`/ambiguous sets at α=0.10. All are stdlib and reproducible. The model is a hash-verified JSON artifact bound to policy SHA-256; tamper or mismatch fails closed.

## 5. Invariants, Concurrency & Edge Conditions

Invariants: exactly one verdict per accepted call; no `PASS` with hard evidence; zero validated PII in redacted output; identical verdicts for 1 versus N workers; sorted output; policy/model binding; finite non-negative weights with `flag≤low≤threshold≤high≤1`; monotone risk. Tested edges: caller-volunteered PII, negated guarantees, "last four digits", late disclosure, recording refusal, delayed distress escalation, numeric corrections, prompt injection, malformed JSON, duplicate IDs, low ASR confidence, checksum-invalid identifiers, tampered models and policy mismatch.

## 6. Empirical Benchmarks & Performance Metrics

Environment: macOS arm64, Python 3.12, 4 workers, SSD, synthetic data (seeds 7/11/404). `make run` (5,000 calls): 4,383 calls/s; p50 498 µs, p95 982 µs, p99 1,181 µs. `make bench` (20,000 calls): 1,266 calls/s with one worker, 4,093 calls/s with four, a 3.23× speedup with identical verdicts. Holdout (3,000 calls, unseen paraphrase variants 3–4): precision 1.000, recall 1.000, F1 1.000, FNR 0.0000 (95% upper bound 0.0024), ECE 0.0135, Brier 0.0030, AUC 1.0, conformal coverage 0.939. All seven invariants pass.

## 7. Trade-Off Analysis & Scalability Limits

Trade-offs: rules plus model improve precision and explainability but add two versioned artifacts; quarantine protects recall but increases review; synthetic data is reproducible but cannot cover every dialect; stdlib-only keeps deployment trivial but limits semantic matching; redaction costs CPU but guarantees zero leakage. At 10× scale (~11.6 calls/s average, 10× peaks), scoring is not the bottleneck; JSON parsing, redaction and report generation are. Remediation: stateless sharding by `call_id`, streaming ingestion, offline aggregation and optional native parsing. The engine has no shared mutable state, so consumers scale linearly.

## 8. AI Assistance Audit Log (Mandatory)

Tools: OpenCode coding agent (Big Pickle) for implementation, refactoring, tests and documentation; pypdf for PDF extraction; pytest 8.3.4, Hypothesis 6.122.3 and Docker 27.5.1 for verification and packaging.

Flawed AI logic: the first PAVA isotonic implementation emitted one calibrated value per training *sample*, not per *unique score*. Duplicate scores made `isotonic_y` longer than `isotonic_x`, so `isotonic_predict` indexed a misaligned table, silently producing wrong probabilities. Diagnosis: compared table lengths on a calibration split with ties and added a duplicate-score test. Fix: each PAVA block carries a unique-score count and repeats its pooled probability accordingly; a structural guard asserts equal lengths; monotonicity/bounds tests prevent recurrence. A second AI defect—negation scope misreading "don't worry, I'm a real person"—was fixed by scoping negation to the claim span and adding positive/negative golden cases.
