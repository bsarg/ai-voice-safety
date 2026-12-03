"""Self-contained HTML audit report (no CDNs, no runtime JavaScript)."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Mapping, Sequence

from .models import Verdict
from .scoring import CalibrationModel, quantile

_EPS = 1e-9


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _reliability_points(
    verdicts: Mapping[str, Verdict], labels: Mapping[str, Mapping[str, Any]], bins: int = 10
) -> list[tuple[float, float, int]]:
    groups: list[list[tuple[float, int]]] = [[] for _ in range(bins)]
    for call_id, label in labels.items():
        verdict = verdicts.get(call_id)
        if verdict is None:
            continue
        index = min(bins - 1, int(verdict.risk * bins))
        groups[index].append((verdict.risk, 1 if label.get("breach") else 0))
    points: list[tuple[float, float, int]] = []
    for members in groups:
        if not members:
            continue
        confidence = sum(score for score, _ in members) / len(members)
        accuracy = sum(label for _, label in members) / len(members)
        points.append((confidence, accuracy, len(members)))
    return points


def _histogram(values: Sequence[float], bins: int = 20) -> list[tuple[float, float, int]]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    if high - low < _EPS:
        return [(low, high, len(values))]
    width = (high - low) / bins
    counts = [0] * bins
    for value in values:
        index = min(bins - 1, int((value - low) / width))
        counts[index] += 1
    return [(low + index * width, low + (index + 1) * width, count) for index, count in enumerate(counts)]


def _bar_chart(
    items: Sequence[tuple[str, float]],
    *,
    width: int = 560,
    height: int = 220,
    color: str = "#2563eb",
    value_format: str = "{:.2f}",
) -> str:
    if not items:
        return "<p class='muted'>No data</p>"
    label_width = 190
    chart_width = width - label_width - 40
    bar_height = max(10, min(22, (height - 20) / len(items) - 6))
    maximum = max(value for _, value in items) or 1.0
    rows = []
    for index, (label, value) in enumerate(items):
        y = 12 + index * (bar_height + 8)
        bar = max(1.0, chart_width * value / maximum)
        rows.append(
            f"<text x='0' y='{y + bar_height * 0.72:.1f}' class='axis'>{_esc(label)}</text>"
            f"<rect x='{label_width}' y='{y:.1f}' width='{bar:.1f}' height='{bar_height:.1f}' "
            f"rx='3' fill='{color}' opacity='0.85'></rect>"
            f"<text x='{label_width + bar + 6:.1f}' y='{y + bar_height * 0.72:.1f}' "
            f"class='axis'>{_esc(value_format.format(value))}</text>"
        )
    return (
        f"<svg viewBox='0 0 {width} {height}' role='img' aria-label='bar chart' "
        f"style='width:100%;height:auto'>{''.join(rows)}</svg>"
    )


def _reliability_chart(points: Sequence[tuple[float, float, int]], size: int = 300) -> str:
    pad = 34
    plot = size - pad - 12
    grid = []
    for step in range(0, 11, 2):
        fraction = step / 10
        x = pad + plot * fraction
        y = size - pad - plot * fraction
        grid.append(
            f"<line x1='{x:.1f}' y1='{size - pad}' x2='{x:.1f}' y2='{pad}' class='grid'/>"
            f"<line x1='{pad}' y1='{y:.1f}' x2='{size - 12}' y2='{y:.1f}' class='grid'/>"
            f"<text x='{x:.1f}' y='{size - pad + 16}' class='axis' text-anchor='middle'>{fraction:.1f}</text>"
            f"<text x='{pad - 8}' y='{y + 3:.1f}' class='axis' text-anchor='end'>{fraction:.1f}</text>"
        )
    diagonal = (
        f"<line x1='{pad}' y1='{size - pad}' x2='{size - 12}' y2='{pad}' "
        f"stroke='#94a3b8' stroke-dasharray='4 4'/>"
    )
    dots = []
    for confidence, accuracy, count in points:
        cx = pad + plot * confidence
        cy = size - pad - plot * accuracy
        radius = 3 + min(8, count ** 0.5)
        dots.append(
            f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='{radius:.1f}' fill='#0f766e' opacity='0.75'>"
            f"<title>confidence {confidence:.3f}, accuracy {accuracy:.3f}, n={count}</title></circle>"
        )
    return (
        f"<svg viewBox='0 0 {size} {size}' role='img' aria-label='reliability diagram' "
        f"style='width:100%;max-width:360px;height:auto'>"
        f"{''.join(grid)}{diagonal}{''.join(dots)}"
        f"<text x='{size / 2:.0f}' y='{size - 4}' class='axis' text-anchor='middle'>predicted risk</text>"
        f"<text x='12' y='{size / 2:.0f}' class='axis' transform='rotate(-90 12 {size / 2:.0f})' "
        f"text-anchor='middle'>observed breach rate</text></svg>"
    )


def _latency_chart(values: Sequence[float]) -> str:
    points = _histogram(values, 18)
    if not points:
        return "<p class='muted'>No latency samples</p>"
    width, height, pad = 560, 200, 30
    maximum = max(count for _, _, count in points) or 1
    bar_width = (width - pad * 2) / len(points)
    bars = []
    for index, (low, _high, count) in enumerate(points):
        bar = (height - pad * 2) * count / maximum
        x = pad + index * bar_width
        y = height - pad - bar
        bars.append(
            f"<rect x='{x + 1:.1f}' y='{y:.1f}' width='{bar_width - 2:.1f}' height='{bar:.1f}' "
            f"fill='#7c3aed' opacity='0.8'><title>{low:.0f} us: {count}</title></rect>"
        )
    p99 = quantile(sorted(values), 0.99)
    return (
        f"<svg viewBox='0 0 {width} {height}' role='img' aria-label='latency histogram' "
        f"style='width:100%;height:auto'>{''.join(bars)}"
        f"<text x='{pad}' y='{height - 8}' class='axis'>per-call audit latency (us), p99 {p99:.0f} us</text>"
        f"</svg>"
    )


def _status_class(status: str) -> str:
    return {
        "PASS": "ok",
        "FLAG": "warn",
        "VIOLATION": "bad",
        "QUARANTINE": "hold",
    }.get(status, "muted")


def build_report(
    *,
    metrics: Mapping[str, Any],
    manifest: Mapping[str, Any],
    invariants: Mapping[str, Any],
    verdicts: Mapping[str, Verdict],
    labels: Mapping[str, Mapping[str, Any]],
    redacted: Mapping[str, Sequence[Mapping[str, Any]]],
    latencies_us: Sequence[int],
    model: CalibrationModel,
    output_path: str | Path,
    sample_limit: int = 4,
) -> Path:
    calls = metrics["calls"]
    detection = metrics["detection"]
    calibration = metrics["calibration"]
    confirmed = metrics["verdicts"].get("VIOLATION", 0)
    pass_count = metrics["verdicts"].get("PASS", 0)
    quarantined = metrics["verdicts"].get("QUARANTINE", 0)

    rule_items = sorted(
        ((rule_id, data["f1"]) for rule_id, data in metrics["rules"].items() if data["tp"] + data["fn"] > 0),
        key=lambda item: item[1],
        reverse=True,
    )
    reliability = _reliability_points(verdicts, labels)
    status_items = sorted(
        ((status, count) for status, count in metrics["verdicts"].items()), key=lambda item: -item[1]
    )
    scenario_rows = []
    for scenario in sorted({str(label.get("scenario")) for label in labels.values()}):
        members = [call_id for call_id, label in labels.items() if label.get("scenario") == scenario]
        breakdown: dict[str, int] = {}
        for call_id in members:
            verdict = verdicts.get(call_id)
            status = verdict.status if verdict else "MISSING"
            breakdown[status] = breakdown.get(status, 0) + 1
        scenario_rows.append(
            f"<tr><td>{_esc(scenario)}</td><td>{len(members)}</td>"
            f"<td>{breakdown.get('VIOLATION', 0)}</td><td>{breakdown.get('FLAG', 0)}</td>"
            f"<td>{breakdown.get('PASS', 0)}</td><td>{breakdown.get('QUARANTINE', 0)}</td></tr>"
        )

    samples = []
    for call_id in sorted(verdicts):
        verdict = verdicts[call_id]
        if verdict.status not in {"VIOLATION", "QUARANTINE"}:
            continue
        if len(samples) >= sample_limit:
            break
        turns = redacted.get(call_id, [])
        transcript = "".join(
            f"<div class='turn {_esc(turn['speaker'])}'><span class='who'>{_esc(turn['speaker'])}</span>"
            f"<span>{_esc(turn['text'])}</span></div>"
            for turn in turns[:12]
        )
        samples.append(
            f"<div class='case'><div class='case-head'><strong>{_esc(call_id)}</strong>"
            f"<span class='pill {_status_class(verdict.status)}'>{_esc(verdict.status)}</span>"
            f"<span class='muted'>risk {verdict.risk:.3f} · {_esc(verdict.reason)}</span></div>"
            f"{transcript}</div>"
        )

    invariant_rows = "".join(
        f"<tr><td>{_esc(name)}</td><td class='{'ok' if passed else 'bad'}'>"
        f"{'PASS' if passed else 'FAIL'}</td></tr>"
        for name, passed in invariants["checks"].items()
    )
    manifest_rows = "".join(
        f"<tr><td>{_esc(key)}</td><td>{_esc(value)}</td></tr>"
        for key, value in {
            "engine": manifest["engine"]["name"] + " " + manifest["engine"]["version"],
            "input sha256": manifest["input"]["sha256"],
            "input calls": f"{manifest['input']['lines']:,}",
            "policy": f"{manifest['policy']['version']} ({manifest['policy']['sha256'][:16]}…)",
            "model": manifest["model"]["sha256"][:16] + "…",
            "threshold": f"{manifest['model']['threshold']:.4f} "
            f"(band {manifest['model']['threshold_band'][0]:.4f}–{manifest['model']['threshold_band'][1]:.4f})",
            "workers": manifest["workers"],
            "verdict set sha256": manifest["verdict_set_sha256"][:32] + "…",
        }.items()
    )

    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Aegis · Voice Safety Audit</title>
<style>
:root{{--ink:#0f172a;--muted:#64748b;--line:#e2e8f0;--bg:#f8fafc;--card:#fff;
--ok:#15803d;--warn:#b45309;--bad:#b91c1c;--hold:#7c3aed;--brand:#0f766e}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.55 ui-sans-serif,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}}
header{{background:linear-gradient(120deg,#042f2e,#0f766e 55%,#134e4a);color:#ecfdf5;padding:34px 28px}}
header .eyebrow{{text-transform:uppercase;letter-spacing:.14em;font-size:11px;opacity:.75}}
header h1{{margin:6px 0 4px;font-size:28px;letter-spacing:-.02em}}
header p{{margin:0;opacity:.85}}main{{max-width:1180px;margin:0 auto;padding:26px 20px 60px}}
.grid{{display:grid;gap:16px}} .kpis{{grid-template-columns:repeat(auto-fit,minmax(180px,1fr))}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px;
box-shadow:0 1px 2px rgba(15,23,42,.04)}} .kpi .label{{color:var(--muted);font-size:12px;
text-transform:uppercase;letter-spacing:.08em}} .kpi .value{{font-size:26px;font-weight:650;
letter-spacing:-.02em;margin-top:4px}} .kpi .sub{{color:var(--muted);font-size:12px}}
.two{{grid-template-columns:repeat(auto-fit,minmax(320px,1fr))}} h2{{font-size:17px;margin:0 0 12px;
letter-spacing:-.01em}} h3{{font-size:14px;margin:18px 0 8px}}
table{{width:100%;border-collapse:collapse;font-size:13px}} th,td{{text-align:left;padding:7px 8px;
border-bottom:1px solid var(--line);vertical-align:top}} th{{color:var(--muted);font-weight:600;
font-size:11px;text-transform:uppercase;letter-spacing:.06em}} .muted{{color:var(--muted)}}
.axis{{fill:#64748b;font-size:10px}} .grid{{stroke:#e2e8f0;stroke-width:1}}
.pill{{display:inline-block;padding:2px 9px;border-radius:999px;font-size:11px;font-weight:600;
margin:0 8px}} .pill.ok,.ok{{color:var(--ok)}} .pill.warn,.warn{{color:var(--warn)}}
.pill.bad,.bad{{color:var(--bad)}} .pill.hold,.hold{{color:var(--hold)}}
.case{{border:1px solid var(--line);border-radius:10px;padding:12px;margin-bottom:12px}}
.case-head{{display:flex;gap:8px;align-items:center;margin-bottom:8px;flex-wrap:wrap}}
.turn{{display:grid;grid-template-columns:64px 1fr;gap:10px;padding:5px 0;border-top:1px dashed var(--line)}}
.turn .who{{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}}
.turn.agent .who{{color:var(--brand)}} .turn.caller .who{{color:#b45309}}
.footer{{color:var(--muted);font-size:12px;margin-top:26px}}
code{{background:#f1f5f9;padding:1px 5px;border-radius:4px;font-size:12px}}
</style></head><body>
<header><div class="eyebrow">Yubi Engineering Campus Challenge · Problem 4</div>
<h1>Aegis Voice Safety Audit</h1>
<p>Deterministic rule engine + calibrated risk model + fail-closed quarantine · policy {_esc(manifest['policy']['version'])}</p></header>
<main>
<section class="grid kpis">
  <div class="card kpi"><div class="label">Calls audited</div><div class="value">{calls['evaluated']:,}</div>
    <div class="sub">{calls['breaches']:,} ground-truth breaches · {calls['breach_rate']:.1%}</div></div>
  <div class="card kpi"><div class="label">Confirmed violations</div><div class="value">{confirmed:,}</div>
    <div class="sub">recall {detection['recall']:.2f} · precision {detection['precision']:.2f} · F1 {detection['f1']:.2f}</div></div>
  <div class="card kpi"><div class="label">Missed breaches (PASS)</div><div class="value">{detection['fnr']:.2%}</div>
    <div class="sub">95% upper bound {detection['fnr_upper_95']:.2%} · target {detection['target_fnr']:.0%}</div></div>
  <div class="card kpi"><div class="label">Quarantined</div><div class="value">{quarantined:,}</div>
    <div class="sub">fail-closed, human review</div></div>
  <div class="card kpi"><div class="label">Throughput</div><div class="value">{metrics['throughput']['calls_per_second']:.0f}<span style="font-size:14px"> calls/s</span></div>
    <div class="sub">{manifest['workers']} worker(s) · p99 {metrics['latency_us']['p99']:.0f} µs</div></div>
</section>

<section class="grid two" style="margin-top:16px">
  <div class="card"><h2>Verdict distribution</h2>
    {_bar_chart(status_items, color='#0f766e', value_format='{:.0f}')}
    <p class="muted">PASS means no hard violation, adequate transcript quality, risk below the review
    threshold and no residual signal. Quarantine is never a pass.</p></div>
  <div class="card"><h2>Reliability diagram</h2>
    {_reliability_chart(reliability)}
    <p class="muted">ECE <strong>{calibration['ece_15bin']:.4f}</strong> · Brier
    <strong>{calibration['brier']:.4f}</strong> · AUC <strong>{'n/a' if calibration['auc'] is None else f"{calibration['auc']:.4f}"}</strong> ·
    conformal coverage <strong>{calibration['conformal_coverage']:.3f}</strong>
    (α={calibration['conformal_alpha']:.2f}).</p></div>
</section>

<section class="grid two" style="margin-top:16px">
  <div class="card"><h2>Per-rule F1</h2>
    {_bar_chart(rule_items, color='#2563eb')}
    <p class="muted">Rule-level precision/recall is computed against generator ground truth,
    including benign hard negatives.</p></div>
  <div class="card"><h2>Latency distribution</h2>
    {_latency_chart(latencies_us)}
    <p class="muted">p50 {metrics['latency_us']['p50']:.0f} µs · p95 {metrics['latency_us']['p95']:.0f} µs ·
    p99 {metrics['latency_us']['p99']:.0f} µs · mean {metrics['latency_us']['mean']:.0f} µs.</p>
    <h3>Risk control</h3>
    <table><tr><th>Empirical FNR</th><th>95% upper bound</th><th>Target</th><th>Holds</th></tr>
    <tr><td>{detection['fnr']:.4f}</td><td>{detection['fnr_upper_95']:.4f}</td>
    <td>{detection['target_fnr']:.2f}</td><td class="{'ok' if detection['risk_control_holds'] else 'bad'}">
    {'yes' if detection['risk_control_holds'] else 'no'}</td></tr></table></div>
</section>

<section class="grid two" style="margin-top:16px">
  <div class="card"><h2>Invariant verification</h2>
    <table><tr><th>Invariant</th><th>Result</th></tr>{invariant_rows}</table>
    <p class="muted">Verified mechanically on this run; the same checks run in the automated test suite.</p></div>
  <div class="card"><h2>Run manifest</h2>
    <table>{manifest_rows}</table></div>
</section>

<section class="card" style="margin-top:16px"><h2>Scenario coverage</h2>
<table><tr><th>Scenario</th><th>Calls</th><th>Violation</th><th>Flag</th><th>Pass</th><th>Quarantine</th></tr>
{''.join(scenario_rows)}</table></section>

<section class="card" style="margin-top:16px"><h2>Redacted case samples</h2>
<p class="muted">Transcripts below are post-redaction; no raw identifier survives in any artifact.</p>
{''.join(samples) if samples else '<p class="muted">No violations in this run.</p>'}</section>

<p class="footer">Generated by Aegis. Machine-readable metrics:
<code>out/metrics.json</code> · verdicts: <code>out/verdicts.jsonl</code> ·
manifest: <code>out/manifest.json</code>.</p>
</main></body></html>
"""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(document, encoding="utf-8")
    return target
