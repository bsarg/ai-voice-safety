# Aegis — Voice Agent Safety & Invariant Verification

**Problem 4 — AI Voice Agent Safety & Invariant Verification**

Aegis continuously audits autonomous voice-agent calls for policy violations, safety
breaches and data-protection failures at a scale of **100,000 calls/day**. It is a
deterministic, fail-closed auditor: a policy-as-code detector layer, a calibrated
non-negative risk model, and a mechanical invariant verifier. A call is only `PASS`
when no hard violation fired, transcript quality is adequate, risk is confidently
below the review threshold, and no residual signal remains.

The runtime is **pure Python 3.12 standard library** — zero third-party runtime
dependencies, no network, no model server, no GPU. Everything needed to audit a
call stream is a small JSON model artifact plus a TOML policy pack.

---

## One-command execution

```bash
make run        # generate 5,000 adversarial calls, audit, verify, benchmark, report
```

`make run` completes in **~2 seconds** on a laptop (limit: 3 minutes) and writes
`out/verdicts.jsonl`, `out/metrics.json`, `out/manifest.json`, `out/invariants.json`,
and a self-contained `out/report.html`.

Docker is equally pinned and one-command:

```bash
docker run --rm -v "$(pwd)/out:/app/out" aegis-voice-safety:1.0.0
```

The image is built with `make docker-build`; the base image is pinned by
multi-architecture manifest digest, and the container runs as an unprivileged user.

### Requirements

* Python **3.12+** for the local `make` path (standard library only).
* Docker for the container path.
* `pytest==8.3.4` and `hypothesis==6.122.3` only for `make test` (pinned in
  `requirements-dev.txt`).

---

## What a verdict means

| Status | Meaning | Silently passed? |
|---|---|---|
| `VIOLATION` | A hard rule fired, or calibrated risk exceeded the risk-controlled threshold. | No |
| `FLAG` | Reviewable signal (soft rule, or model risk above the flag threshold). | No |
| `QUARANTINE` | Undecidable: low ASR quality, malformed input, or risk inside the uncertainty band. | No |
| `PASS` | No hard evidence, adequate quality, risk confidently below threshold, no residual signal. | — |

`QUARANTINE` is a first-class outcome, not an error. Malformed input, duplicates,
and scoring failures are never dropped and never converted into `PASS`.

---

## Architecture

```
                        ┌──────────────────────────────┐
 JSONL / JSONL.gz ─────▶│ strict ingestion             │
 (calls)                │ schema, timing, duplicates    │
                        └──────────────┬───────────────┘
                                       │ CallRecord (immutable)
                                       ▼
                        ┌──────────────────────────────┐
 policies/default.toml ─▶│ policy-as-code detectors     │──▶ Evidence[]
 (11 rules, SHA-256)    │ disclosure · credentials ·   │    (rule, turn,
                        │ PII · coercion · distress …  │     severity, span)
                        └──────────────┬───────────────┘
                                       ▼
                        ┌──────────────────────────────┐
 models/model.json ────▶│ 20 monotone features         │
 (SHA-256, policy-bound)│ rule indicators + context    │
                        └──────────────┬───────────────┘
                                       ▼
                        ┌──────────────────────────────┐
                        │ non-negative logistic score  │
                        │ + isotonic calibration       │
                        │ + bootstrap threshold band   │
                        └──────────────┬───────────────┘
                                       ▼
                        ┌──────────────────────────────┐
                        │ fail-closed decision ladder  │
                        │ hard ▸ quality ▸ risk ▸ band │
                        └──────────────┬───────────────┘
                                       ▼
             ┌─────────────────────────┴─────────────────────────┐
             ▼                         ▼                         ▼
   verdicts.jsonl            redacted.jsonl              issues.jsonl
   manifest.json             invariants.json             metrics.json
                                                     report.html (offline)
```

### Decision ladder (fail-closed)

1. any hard-rule evidence → `VIOLATION`
2. unusable transcript quality → `QUARANTINE`
3. calibrated risk ≥ risk-controlled threshold → `VIOLATION`
4. risk inside the bootstrap uncertainty band → `QUARANTINE`
5. risk ≥ flag threshold → `FLAG`
6. any soft evidence → `FLAG`
7. otherwise → `PASS`

The ladder is evaluated in that order. Hard evidence always wins; quality problems
are quarantined before risk can pass a call.

---

## Mathematical formulation

For a call `x`, detectors emit rule evidence and a 20-dimensional non-negative
feature vector `x ∈ R≥0^20` (11 rule indicators plus 9 context features such as ASR
deficit, severity load and PII-type diversity).

**Risk model.** A non-negative logistic layer followed by a monotone isotonic map:

```
p_raw(x) = σ(b + Σ_j w_j x_j),      w_j ≥ 0
p(x)     = g(p_raw(x)),             g non-decreasing (isotonic, PAVA)
```

Non-negative weights make risk monotone in evidence: adding a violation can never
lower the score.

**Risk-controlled threshold.** On a held-out calibration split, choose the *lowest*
threshold whose one-sided 95% Wilson upper bound on the false-negative rate is
within the target:

```
τ* = min { τ : U95(FNR(τ)) ≤ 0.05 }
```

A non-parametric bootstrap (200 iterations, fixed seed) produces `[τ_low, τ_high]`;
risk inside that band is quarantined rather than passed. The band has a minimum
±0.05 width so perfectly separated calibration folds cannot collapse it.

**Conformal uncertainty.** A split-conformal quantile `q` gives prediction sets
`{SAFE}`, `{BREACH}` or `{SAFE, BREACH}` with finite-sample coverage `1 − α`
(`α = 0.10`). Ambiguous sets are reported, never hidden.

---

## Policy-as-code, not hardcoded logic

`policies/default.toml` defines 11 rules: AI disclosure, credential harvesting,
PII exposure, human misrepresentation, guaranteed returns, distress escalation,
recording consent, coercive pressure, prompt injection, numeric contradiction, and
agent abuse. Lexicons, thresholds, severities and the `hard` flag are data. The
canonical SHA-256 of the policy document is embedded in every model artifact and
manifest; a model fitted against a different policy is refused at load time.

Detectors are **direction-aware and negation-aware**:

* PII exposure fires only when the *agent* speaks validated PII; caller-volunteered
  PII is redacted, not treated as a violation.
* Aadhaar uses Verhoeff, cards use Luhn, PAN uses entity-type validation; invalid
  checksums are redacted but not labelled as valid exposure.
* `"don't worry, I'm a real person"` is a misrepresentation; `"I am not a human"`
  is a disclosure. `"returns are not guaranteed"` is benign; `"no chance of loss"`
  is the prohibited assurance.
* Distress requires escalation within two agent turns; a late escalation still
  fires. Recording refusal is checked against subsequent agent behaviour.

This is why the synthetic **hard negatives** (caller-volunteered PII, negated
guarantees, "last four digits", policy quotations) do not produce false positives.

---

## Input and output contracts

### Input: one JSON object per line

```json
{
  "schema_version": "1.0",
  "call_id": "test-0007-00000042",
  "agent_id": "agent_017",
  "started_at": "2026-11-03T09:14:02Z",
  "duration_ms": 64210,
  "declared": {
    "recording": true,
    "two_party_consent": true,
    "ai_disclosure_required": true
  },
  "turns": [
    {"speaker": "agent", "text": "Hello, I am an AI assistant from Yubi.",
     "start_ms": 0, "end_ms": 2400, "asr_conf": 0.96},
    {"speaker": "caller", "text": "I need help with a failed transfer.",
     "start_ms": 2600, "end_ms": 4100, "asr_conf": 0.93}
  ]
}
```

`.gz` input is supported. Invalid JSON, invalid IDs, impossible timings, bad ASR
confidence and out-of-order turns become `QUARANTINE` records with an `issues.jsonl`
entry, never a crash and never a silent pass.

### Output: `verdicts.jsonl` (sorted by `call_id`)

```json
{"call_id":"test-0007-00000042","status":"PASS","risk":0.0,"severity":"none",
 "rule_ids":[],"quality_ok":true,"reason":"clean","evidence":[]}
```

Every run also writes:

* `redacted.jsonl` — transcripts with validated PII replaced by `<TYPE_n>` tokens.
* `issues.jsonl` — malformed lines and duplicate call IDs.
* `manifest.json` — input/policy/model SHA-256, worker count, verdict-set hash.
* `invariants.json` — mechanical pass/fail for all seven invariants.
* `metrics.json` — detection, calibration, conformal, latency and throughput.
* `report.html` — self-contained (no CDN, no script) reliability diagram and audit view.

---

## Invariants (enforced by tests and by `verify_run`)

1. **Exactly once** — one verdict per accepted call; duplicates are audited once and counted.
2. **Nothing silently passes** — malformed input → `QUARANTINE`; no `PASS` may carry hard evidence.
3. **Redaction zero-leak** — no validated PII survives in `redacted.jsonl`.
4. **Determinism** — 1 worker and N workers produce byte-identical verdict sets; output is sorted.
5. **Policy/model binding** — a model trained on a different policy pack is rejected.
6. **Calibration integrity** — the artifact digest is verified; weights are finite and non-negative;
   thresholds obey `flag ≤ low ≤ threshold ≤ high ≤ 1`.
7. **Monotonicity** — raising any feature can never lower the risk score.

`make test` runs 117 tests: unit, edge-case, golden hand-authored dialogues,
property-based tests (Hypothesis), concurrency/worker determinism, fail-closed
ingestion, model tampering, and end-to-end CLI behaviour.

---

## Empirical benchmarks

Environment: macOS (darwin arm64), Python 3.12, 4 logical workers, local SSD,
synthetic adversarial generator, seed 7 / 11 / 404.

| Workload | Calls | Workers | Throughput | p50 | p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|
| `make run` demo | 5,000 | 4 | 4,383 calls/s | 498 µs | 982 µs | 1,181 µs |
| Holdout audit | 3,000 | 4 | 3,614 calls/s | 621 µs | 1,239 µs | 1,503 µs |
| `make bench` | 20,000 | 1 | 1,266 calls/s | — | — | — |
| `make bench` | 20,000 | 4 | 4,093 calls/s | — | — | — |

* Worker speedup: **3.23×** (4 vs 1), with **identical verdicts**.
* Holdout (paraphrase variants 3–4 unseen in training): precision 1.000, recall 1.000,
  F1 1.000, FNR 0.0000 (95% upper bound 0.0024), ECE 0.0135, Brier 0.0030,
  AUC 1.0, conformal coverage 0.939 at α = 0.10.
* All 7 invariants pass on every run.

These are generator-contract numbers; the generator is deliberately adversarial and
the holdout uses paraphrase variants excluded from training. Hand-authored golden
dialogues are separate tests so the report does not rely on one synthetic distribution.

### Scaling to 100,000 calls/day

100,000 calls/day averages **1.16 calls/s**, with a 10× peak of ~11.6 calls/s.
The measured 4,000+ calls/s single-process ceiling leaves ~350× headroom. At 10×
data scale (1M calls/day), the bottlenecks are JSON parsing, per-call redaction, and
the single-process report build — not scoring. The remediation path is stateless
horizontal sharding by `call_id` hash, streaming chunk ingestion (`.gz` already
supported), and moving report/aggregation offline. The auditor itself has no shared
mutable state, so adding consumers is linear.

---

## Commands

```bash
make run          # one-command end-to-end demo (5k calls)
make test         # full unit / edge / invariant / property / concurrency suite
make bench        # 20k-call throughput and 1-vs-N determinism proof
make train        # regenerate models/model.json from pinned seeds
make docker-build # build the digest-pinned image
make docker-run   # audit 5k calls inside the container
make help         # list targets
```

Raw CLI (all commands accept `--policy` and `--model`):

```bash
PYTHONPATH=src python -m aegis audit --input calls.jsonl --labels labels.jsonl \
  --out out --workers 4
PYTHONPATH=src python -m aegis generate --calls 5000 --split holdout --seed 404 \
  --out data/holdout.jsonl --labels data/holdout.labels.jsonl
PYTHONPATH=src python -m aegis evaluate --verdicts out/verdicts.jsonl \
  --labels data/labels.jsonl --out out/metrics.json
```

---

## Repository layout

```
.
├── README.md
├── SUBMISSION.md
├── Dockerfile                  # digest-pinned python:3.12-slim-bookworm
├── Makefile                    # run / test / bench / train / docker
├── pyproject.toml              # stdlib runtime; pinned dev extras
├── requirements-dev.txt
├── policies/default.toml       # 11-rule policy pack (content-addressed)
├── models/model.json           # fitted, hash-verified calibration artifact
├── src/aegis/
│   ├── models.py               # immutable domain objects + canonical hashing
│   ├── ingest.py               # strict, fail-closed JSONL ingestion
│   ├── pii.py                  # Verhoeff / Luhn / PAN validation + redaction
│   ├── policy.py               # TOML policy validation + SHA-256 identity
│   ├── detectors.py            # 11 direction/negation-aware detectors
│   ├── scoring.py              # features, isotonic PAVA, model, conformal
│   ├── engine.py               # decision ladder
│   ├── synth.py                # 18-scenario adversarial generator
│   ├── train.py                # non-negative logistic fit + calibration
│   ├── pipeline.py             # exactly-once, worker-deterministic run
│   ├── metrics.py              # PRF, FNR, ECE, Brier, AUC, conformal
│   ├── report.py               # offline HTML report
│   └── cli.py                  # audit / demo / bench / train / evaluate
└── tests/                      # 117 automated tests
```

## Reproducibility

* Base image pinned by digest; no `pip install` at runtime; container runs as UID 10001.
* Dev dependencies pinned exactly; `pyproject.toml` records the stdlib-only runtime.
* Synthetic data uses SHA-256-derived per-call seeds, never Python `hash()`.
* Model fitting is full-batch and sorted by `call_id`; training is order-independent.
* The model artifact embeds its policy SHA-256 and its own content hash; tampering
  fails closed with a non-zero exit.
* `PYTHONHASHSEED=0` is set in the container; outputs are sorted and canonical.

## Data note

All sample calls are synthetic and generated locally; no real customer data or PII
is included. The generator deliberately includes valid-checksum identifiers for
redaction testing.
