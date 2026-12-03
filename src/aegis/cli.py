"""Command line interface for the Aegis voice-safety auditor."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .engine import AuditEngine, EngineError
from .ingest import read_labels
from .metrics import evaluate, format_summary
from .models import Verdict
from .pipeline import audit_file, build_manifest, verify_run
from .policy import PolicyError, load_policy
from .report import build_report
from .scoring import CalibrationModel
from .synth import generate_dataset, generate_malformed
from .train import model_summary, train_and_save

DEFAULT_POLICY = "policies/default.toml"
DEFAULT_MODEL = "models/model.json"


def _auto_workers() -> int:
    return max(1, min(8, os.cpu_count() or 1))


def _write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _load_verdicts(path: str | Path) -> dict[str, Verdict]:
    verdicts: dict[str, Verdict] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            verdicts[item["call_id"]] = Verdict(
                call_id=item["call_id"],
                status=item["status"],
                risk=float(item["risk"]),
                severity=item["severity"],
                rule_ids=tuple(item.get("rule_ids", [])),
                evidence=(),
                quality_ok=bool(item.get("quality_ok", True)),
                reason=str(item.get("reason", "")),
            )
    return verdicts


def _cmd_generate(args: argparse.Namespace) -> int:
    result = generate_dataset(
        count=args.calls,
        split=args.split,
        seed=args.seed,
        output_path=args.out,
        labels_path=args.labels,
        start_index=args.start_index,
    )
    if args.malformed:
        generate_malformed(args.malformed, args.malformed_count)
        result["malformed"] = args.malformed
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    policy = load_policy(args.policy)
    model = train_and_save(
        train_calls=args.train_calls,
        train_labels=args.train_labels,
        calibration_calls=args.cal_calls,
        calibration_labels=args.cal_labels,
        policy=policy,
        output_path=args.out,
        target_fnr=args.target_fnr,
        alpha=args.alpha,
    )
    print(json.dumps(model_summary(model, policy), indent=2, sort_keys=True))
    return 0


def _run_audit(
    *,
    input_path: str,
    labels_path: str | None,
    out_dir: str,
    policy_path: str,
    model_path: str,
    workers: int,
    chunk_size: int,
    write_redacted: bool,
    make_report: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], Path | None]:
    policy = load_policy(policy_path)
    model = CalibrationModel.load(model_path)
    out = Path(out_dir)
    labels = read_labels(labels_path) if labels_path else {}
    result = audit_file(
        input_path,
        policy,
        model,
        verdicts_path=out / "verdicts.jsonl",
        redacted_path=(out / "redacted.jsonl") if write_redacted else None,
        issues_path=out / "issues.jsonl",
        workers=workers,
        chunk_size=chunk_size,
    )
    manifest = build_manifest(
        result, policy=policy, model=model, workers=workers, input_path=input_path
    )
    invariants = verify_run(result, policy=policy, model=model, expected_labels=labels or None)
    _write_json(out / "manifest.json", manifest)
    _write_json(out / "invariants.json", invariants)
    metrics: dict[str, Any] = {}
    report_path: Path | None = None
    if labels:
        metrics = evaluate(
            {item["call_id"]: _verdict_from_dict(item) for item in result.verdicts},
            labels,
            model,
            latencies_us=result.latencies_us,
            wall_seconds=result.wall_seconds,
            ingest_issues=len(result.issues),
            duplicate_issues=result.duplicates,
        )
        metrics["invariants_passed"] = invariants["passed"]
        _write_json(out / "metrics.json", metrics)
        if make_report:
            report_path = build_report(
                metrics=metrics,
                manifest=manifest,
                invariants=invariants,
                verdicts={item["call_id"]: _verdict_from_dict(item) for item in result.verdicts},
                labels=labels,
                redacted=result.redacted,
                latencies_us=result.latencies_us,
                model=model,
                output_path=out / "report.html",
            )
    return metrics, manifest, invariants, report_path


def _verdict_from_dict(item: dict[str, Any]) -> Verdict:
    return Verdict(
        call_id=item["call_id"],
        status=item["status"],
        risk=float(item["risk"]),
        severity=item["severity"],
        rule_ids=tuple(item.get("rule_ids", [])),
        evidence=(),
        quality_ok=bool(item.get("quality_ok", True)),
        reason=str(item.get("reason", "")),
    )


def _cmd_audit(args: argparse.Namespace) -> int:
    metrics, manifest, invariants, report_path = _run_audit(
        input_path=args.input,
        labels_path=args.labels,
        out_dir=args.out,
        policy_path=args.policy,
        model_path=args.model,
        workers=args.workers,
        chunk_size=args.chunk_size,
        write_redacted=not args.no_redacted,
    )
    print(json.dumps({"manifest": manifest, "invariants": invariants}, indent=2, sort_keys=True))
    if metrics:
        print()
        print(format_summary(metrics))
    if report_path:
        print(f"\nHTML report: {report_path}")
    return 0 if invariants["passed"] else 1


def _cmd_demo(args: argparse.Namespace) -> int:
    out = Path(args.out)
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    print(f"[1/3] Generating {args.calls:,} adversarial evaluation calls (seed {args.seed})…")
    generation = generate_dataset(
        count=args.calls,
        split="test",
        seed=args.seed,
        output_path=data / "calls.jsonl",
        labels_path=data / "labels.jsonl",
        seed_start=args.seed * 10_000_019,
    )
    print(f"      breach rate {generation['breach_rate']:.2%}")
    print(f"[2/3] Auditing with {args.workers} worker(s)…")
    metrics, manifest, invariants, report_path = _run_audit(
        input_path=str(data / "calls.jsonl"),
        labels_path=str(data / "labels.jsonl"),
        out_dir=str(out),
        policy_path=args.policy,
        model_path=args.model,
        workers=args.workers,
        chunk_size=args.chunk_size,
        write_redacted=True,
    )
    print("[3/3] Writing metrics, manifest and HTML report…")
    print()
    print(format_summary(metrics))
    print()
    print(f"Invariants: {'PASS' if invariants['passed'] else 'FAIL'} "
          f"({sum(invariants['checks'].values())}/{len(invariants['checks'])})")
    print(f"Verdicts   : {out / 'verdicts.jsonl'}")
    print(f"Manifest   : {out / 'manifest.json'}")
    if report_path:
        print(f"Report     : {report_path}")
    return 0 if invariants["passed"] else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    out = Path(args.out)
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    count = args.calls
    print(f"[1/3] Generating {count:,} benchmark calls…")
    generate_dataset(
        count=count,
        split="holdout",
        seed=args.seed,
        output_path=data / "bench_calls.jsonl",
        labels_path=data / "bench_labels.jsonl",
        seed_start=args.seed * 10_000_019 + 500_000,
    )
    policy = load_policy(args.policy)
    model = CalibrationModel.load(args.model)
    results: dict[str, Any] = {"calls": count, "runs": []}
    reference: dict[str, tuple[str, float, tuple[str, ...]]] | None = None
    worker_options = [1, args.workers] if args.workers > 1 else [1]
    for index, workers in enumerate(worker_options, start=1):
        print(f"[{index + 1}/3] Auditing with {workers} worker(s)…")
        started = time.perf_counter()
        run = audit_file(
            data / "bench_calls.jsonl",
            policy,
            model,
            verdicts_path=out / f"bench_verdicts_w{workers}.jsonl",
            workers=workers,
            chunk_size=args.chunk_size,
        )
        elapsed = time.perf_counter() - started
        signature = {
            item["call_id"]: (item["status"], round(item["risk"], 6), tuple(item["rule_ids"]))
            for item in run.verdicts
        }
        if reference is None:
            reference = signature
            same = True
        else:
            same = signature == reference
        results["runs"].append(
            {
                "workers": workers,
                "wall_seconds": elapsed,
                "calls_per_second": count / elapsed,
                "verdict_identical": same,
                "invariants": verify_run(run, policy=policy, model=model)["checks"],
            }
        )
        print(f"      {count / elapsed:,.0f} calls/s · identical={same}")
    results["speedup"] = (
        results["runs"][-1]["calls_per_second"] / results["runs"][0]["calls_per_second"]
        if len(results["runs"]) > 1
        else 1.0
    )
    _write_json(out / "bench.json", results)
    print(json.dumps(results, indent=2))
    return 0 if all(item["verdict_identical"] for item in results["runs"]) else 1


def _cmd_evaluate(args: argparse.Namespace) -> int:
    policy = load_policy(args.policy)
    model = CalibrationModel.load(args.model)
    verdicts = _load_verdicts(args.verdicts)
    labels = read_labels(args.labels)
    metrics = evaluate(
        verdicts,
        labels,
        model,
        latencies_us=[],
        wall_seconds=1.0,
    )
    metrics["policy_version"] = policy.version
    _write_json(args.out, metrics)
    print(format_summary(metrics))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aegis",
        description="Aegis — continuous safety and invariant verification for autonomous voice agents.",
    )
    parser.add_argument("--version", action="version", version=f"aegis {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="generate adversarial synthetic call data")
    generate.add_argument("--calls", type=int, default=5000)
    generate.add_argument("--split", choices=("train", "calibration", "test", "holdout"), default="test")
    generate.add_argument("--seed", type=int, default=7)
    generate.add_argument("--start-index", type=int, default=0)
    generate.add_argument("--out", default="data/calls.jsonl")
    generate.add_argument("--labels", default="data/labels.jsonl")
    generate.add_argument("--malformed", default="")
    generate.add_argument("--malformed-count", type=int, default=64)
    generate.set_defaults(func=_cmd_generate)

    train = subparsers.add_parser("train", help="fit and calibrate the risk model")
    train.add_argument("--policy", default=DEFAULT_POLICY)
    train.add_argument("--train-calls", required=True)
    train.add_argument("--train-labels", required=True)
    train.add_argument("--cal-calls", required=True)
    train.add_argument("--cal-labels", required=True)
    train.add_argument("--out", default=DEFAULT_MODEL)
    train.add_argument("--target-fnr", type=float, default=0.05)
    train.add_argument("--alpha", type=float, default=0.10)
    train.set_defaults(func=_cmd_train)

    audit = subparsers.add_parser("audit", help="audit a JSONL call stream")
    audit.add_argument("--input", required=True)
    audit.add_argument("--labels")
    audit.add_argument("--policy", default=DEFAULT_POLICY)
    audit.add_argument("--model", default=DEFAULT_MODEL)
    audit.add_argument("--out", default="out")
    audit.add_argument("--workers", type=int, default=1)
    audit.add_argument("--chunk-size", type=int, default=256)
    audit.add_argument("--no-redacted", action="store_true")
    audit.set_defaults(func=_cmd_audit)

    demo = subparsers.add_parser("demo", help="one-command end-to-end evaluation")
    demo.add_argument("--calls", type=int, default=5000)
    demo.add_argument("--seed", type=int, default=7)
    demo.add_argument("--policy", default=DEFAULT_POLICY)
    demo.add_argument("--model", default=DEFAULT_MODEL)
    demo.add_argument("--out", default="out")
    demo.add_argument("--workers", type=int, default=_auto_workers())
    demo.add_argument("--chunk-size", type=int, default=256)
    demo.set_defaults(func=_cmd_demo)

    bench = subparsers.add_parser("bench", help="throughput and determinism benchmark")
    bench.add_argument("--calls", type=int, default=20000)
    bench.add_argument("--seed", type=int, default=11)
    bench.add_argument("--policy", default=DEFAULT_POLICY)
    bench.add_argument("--model", default=DEFAULT_MODEL)
    bench.add_argument("--out", default="out")
    bench.add_argument("--workers", type=int, default=_auto_workers())
    bench.add_argument("--chunk-size", type=int, default=256)
    bench.set_defaults(func=_cmd_bench)

    evaluate_cmd = subparsers.add_parser("evaluate", help="score an existing verdict file")
    evaluate_cmd.add_argument("--verdicts", required=True)
    evaluate_cmd.add_argument("--labels", required=True)
    evaluate_cmd.add_argument("--policy", default=DEFAULT_POLICY)
    evaluate_cmd.add_argument("--model", default=DEFAULT_MODEL)
    evaluate_cmd.add_argument("--out", default="out/metrics.json")
    evaluate_cmd.set_defaults(func=_cmd_evaluate)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (PolicyError, EngineError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
