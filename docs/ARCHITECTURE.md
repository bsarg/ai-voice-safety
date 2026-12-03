# Aegis Architecture

This document is the deeper engineering companion to `README.md` and
`SUBMISSION.md`. It describes the runtime contracts, the decision semantics, the
calibration math, and the concurrency/failure model.

## 1. Module boundaries

| Module | Responsibility | Must not |
|---|---|---|
| `ingest.py` | Parse and validate JSONL, reject impossible timing/schema, preserve line numbers | Raise on bad data, drop a line, or touch policy |
| `pii.py` | Validate and redact Aadhaar/card/PAN/phone/UPI/email | Treat a checksum-invalid identifier as valid exposure |
| `policy.py` | Parse TOML, validate rules, compute canonical SHA-256 | Depend on file path or dict ordering |
| `detectors.py` | Direction/negation-aware evidence extraction, quality issues, redaction | Decide PASS/VIOLATION |
| `scoring.py` | Feature extraction, isotonic calibration, hashed model artifact, conformal math | Read policy files or data at runtime |
| `engine.py` | Apply the fail-closed decision ladder | Let `PASS` coexist with hard evidence |
| `pipeline.py` | Exactly-once streaming, bounded process pool, sorted output, invariant verification | Let worker count change a verdict |
| `metrics.py` | PRF, FNR/Wilson bound, ECE, Brier, AUC, conformal coverage, latency | Hide missed scenarios |
| `report.py` | Offline HTML report (inline SVG/CSS) | Load a CDN or execute JavaScript |
| `cli.py` | Command surface and exit codes | Swallow a policy/model integrity error |

All domain objects (`CallRecord`, `Evidence`, `Verdict`, `AuditResult`) are frozen
dataclasses. `Verdict.digest` is a canonical-JSON SHA-256, so the same record and
artifacts produce the same digest on any worker or process topology.

## 2. Decision ladder as a total function

Given a record `r`, policy `P`, and model `M`:

```
E = run_detectors(r, P)            # deterministic, sorted evidence
Q = quality_issues(r, P)           # transcript-level blockers
x = extract_features(r, E, P)      # non-negative R^20
p = M.probability(x)               # calibrated in [0, 1]
```

The verdict is the first matching branch:

| # | Condition | Status |
|---|---|---|
| 1 | any `e ∈ E` with `e.hard` | `VIOLATION` |
| 2 | `Q ≠ ∅` | `QUARANTINE` |
| 3 | `p` non-finite / scoring raised | `QUARANTINE` |
| 4 | `p ≥ M.threshold` | `VIOLATION` |
| 5 | `M.threshold_low ≤ p < M.threshold_high` | `QUARANTINE` |
| 6 | `p ≥ M.flag_threshold` | `FLAG` |
| 7 | any soft evidence | `FLAG` |
| 8 | otherwise | `PASS` |

Because the ladder is ordered and total, `PASS` implies `E` has no hard evidence,
`Q` is empty, `p` is finite, `p < threshold_low`, and `E` is empty. Malformed
records never enter the ladder; `pipeline.py` emits a synthetic `QUARANTINE`
verdict with reason `ingest:<reason>`.

## 3. Risk model and calibration

The feature map is designed so every coordinate is an evidence burden in `[0, 2]`
and non-decreasing in the number of findings. The model is:

```
p_raw = sigmoid(b + Σ_j w_j x_j),   w_j ≥ 0
p     = g(p_raw)
```

`g` is fitted by pool-adjacent-violators (PAVA) on a calibration split. Duplicate
raw scores are merged before PAVA; each block carries the number of unique scores
it covers so the output remains a function with `len(x) == len(y)`.

### Risk-controlled threshold

For candidate threshold `τ`, let `FN(τ)` be calibration positives with `p < τ`.
The selected threshold is:

```
τ* = min { τ : WilsonUpper95(FN(τ), positives) ≤ target_fnr }
```

The implementation only evaluates observed positive scores, so it is exact and
`O(n log n)`. If no candidate is feasible (tiny positive count), it falls back to
the smallest positive score rather than silently missing all positives.

A deterministic bootstrap (200 resamples, fixed seed) estimates the operating
threshold distribution. The band is the 5th–95th percentile, widened to at least
`τ* ± 0.05` when the calibration fold is perfectly separated. Risk inside the band
is `QUARANTINE`, which converts epistemic uncertainty into human review instead of
a false `PASS`.

### Conformal prediction

For calibration nonconformity scores `s_i = p_i` for negatives and `1 − p_i` for
positives, the split-conformal quantile is the `⌈(n+1)(1−α)⌉`-th smallest score.
The predicted set is:

* `SAFE` if `p ≤ q`
* `BREACH` if `1 − p ≤ q`
* both if neither bound holds
* empty only in degenerate numeric cases, which the report surfaces

## 4. Concurrency and exactly-once semantics

`audit_file` performs a single sequential streaming pass to validate and
deduplicate records. The resulting list is chunked and submitted to a bounded
`ProcessPoolExecutor` (`workers × 2` chunks in flight). Each worker owns one
`AuditEngine`; there is no shared mutable state. Results are collected in chunk
order, then the verdicts are sorted by `call_id` before hashing and writing.

Consequences:

* Worker count changes wall time and `latency_us` values, never verdict content.
* A duplicate `call_id` is audited once and counted in `issues.jsonl`; it is not a
  second verdict.
* A malformed line produces one synthetic `QUARANTINE` verdict and one issue.
* The input SHA-256 covers every non-empty input line, so the manifest binds the
  exact byte stream that was audited.

`verify_run` mechanically checks the invariants after every audit:

1. `unique_call_ids`
2. `one_verdict_per_accepted_call`
3. `no_pass_with_hard_violation`
4. `valid_status_domain`
5. `redaction_zero_leak`
6. `policy_model_binding`
7. `label_coverage` (when labels are supplied)

A failed invariant makes the CLI exit non-zero.

## 5. Failure model

| Failure | Behaviour |
|---|---|
| Bad JSON / schema | `QUARANTINE` + `issues.jsonl` entry |
| Duplicate call | One audit; duplicate counted |
| Low ASR confidence | `QUARANTINE` before risk |
| Non-finite feature/weight | Scoring error → `QUARANTINE` |
| Tampered model artifact | `ValueError`, CLI exit 2 |
| Policy/model mismatch | `EngineError`, CLI exit 2 |
| Missing policy/model file | `FileNotFoundError`, CLI exit 2 |
| Empty input | Zero verdicts, invariants pass |
| Worker crash | Exception propagates; no partial verdict file is promised |

The design prefers a visible failure over a silent pass.

## 6. Data contract and adversarial generator

`synth.py` generates 18 weighted scenarios with ground-truth `breach` and
`expected_rules`. The weights deliberately over-represent hard negatives and
near-misses. Paraphrase variants 3–4 are reserved for `holdout`, so a model or
detector over-fitted to variants 0–2 loses recall on the holdout. Valid Aadhaar,
card and PAN values are generated with the real checksums; malformed identifiers
are also emitted to test the “redact but do not label” path.

The generator is not a claim about real-world priors. It is a reproducible
adversarial contract, and `tests/test_generalisation.py` adds hand-authored
dialogues whose wording is not generated by `synth.py`.

## 7. Scaling model

At 100,000 calls/day the mean load is ~1.16 calls/s; a 10× burst is ~11.6 calls/s.
The single-process engine sustains thousands of calls/s, so scoring has large
headroom. At 1M calls/day, the pressure points are:

1. JSON parsing and validation (single-threaded ingest pass),
2. redaction and per-call evidence serialization,
3. single-process HTML/metrics aggregation.

Remediation is architectural, not algorithmic: shard input by `call_id` hash,
run stateless audit workers behind a queue, stream chunks instead of materializing
the full list, and aggregate metrics/report generation in a separate batch stage.
The model and policy are immutable content-addressed artifacts, so every shard
can verify the same hashes independently.
