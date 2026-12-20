"""Self-contained HTML report generated from a :class:`~probly_segbench.results.BenchmarkResult`.

The report needs no server: CSS is inline and figures are embedded as base64 PNGs. It only reads stored results
(``results.json`` and ``visuals/data.npz``), so it can be regenerated without re-running the benchmark.
"""

from __future__ import annotations

from html import escape
import json
from typing import TYPE_CHECKING, Any

from probly_segbench.reporting import plots
from probly_segbench.results import metric

if TYPE_CHECKING:
    from pathlib import Path

    from probly_segbench.results import BenchmarkResult
    from probly_segbench.values import MetricValue

# (key, label, preferred direction) of the comparison metrics; direction "+" = higher preferred.
COMPARISON_METRICS: list[tuple[str, str, str]] = [
    ("pq", "PQ", "+"),
    ("sq", "SQ", "+"),
    ("rq", "RQ", "+"),
    ("error_auroc", "Error AUROC", "+"),
    ("error_auprc", "Error AUPRC", "+"),
    ("aurc", "AURC", "-"),
    ("brier", "Brier", "-"),
    ("ece", "ECE", "-"),
    ("latency_median", "Latency [s]", "-"),
]

CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;color:#1d1d1f;background:#f7f7f8}
main{max-width:1200px;margin:0 auto;padding:24px}
h1{margin-bottom:4px}h2{border-bottom:2px solid #1b6ca8;padding-bottom:4px;margin-top:40px}
table{border-collapse:collapse;margin:12px 0;font-size:13px;background:#fff}
th,td{border:1px solid #d5d5da;padding:4px 8px;text-align:right}th{background:#eef1f5}
td.l,th.l{text-align:left}.na{color:#8a8a8f;font-style:italic}
.unsupported{background:#fff4e5}.failed{background:#fde8e8}
.box{background:#fff;border:1px solid #d5d5da;padding:12px 16px;border-radius:6px;margin:12px 0}
.warn{border-left:4px solid #edae49}.lim{border-left:4px solid #d1495b}
img{max-width:100%;background:#fff;border:1px solid #e0e0e4;margin:8px 0}
.small{font-size:12px;color:#55555a}nav a{margin-right:12px}
pre{white-space:pre-wrap;font-size:12px;background:#fff;border:1px solid #d5d5da;padding:8px}
"""


def _fmt(value: MetricValue, digits: int = 3) -> str:
    if value.is_ok:
        return escape(value.format(digits))
    title = escape(value.reason or value.status)
    return f'<span class="na" title="{title}">{escape(value.format(digits))}</span>'


def _table(headers: list[str], rows: list[list[str]], left: int = 1, row_classes: list[str] | None = None) -> str:
    head = "".join(f'<th class="{"l" if i < left else ""}">{escape(h)}</th>' for i, h in enumerate(headers))
    body = []
    for r, row in enumerate(rows):
        cls = f' class="{row_classes[r]}"' if row_classes and row_classes[r] else ""
        cells = "".join(f'<td class="{"l" if i < left else ""}">{c}</td>' for i, c in enumerate(row))
        body.append(f"<tr{cls}>{cells}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def _overview(result: BenchmarkResult) -> str:
    env = result.environment
    models = sorted({r.model for r in result.runs})
    methods = sorted({r.method for r in result.runs})
    completed = sum(r.status == "completed" for r in result.runs)
    hardware = env.get("gpu") or env.get("processor") or "unknown"
    rows = [
        ["Benchmark", escape(result.name)],
        ["Run date (UTC)", escape(result.created_at)],
        ["Dataset", escape(str(result.dataset.get("name")))],
        ["Evaluation split", escape(str(result.dataset.get("evaluation_split")))],
        ["Evaluated images", str(len(result.dataset.get("evaluated_sample_ids", [])))],
        ["Models", f"{len(models)}: {escape(', '.join(models))}"],
        ["Methods", f"{len(methods)}: {escape(', '.join(methods))}"],
        ["Combinations executed", f"{completed} of {len(result.runs)}"],
        ["Hardware", escape(f"{hardware} (CUDA: {env.get('cuda_available')})")],
        [
            "Software",
            escape(
                ", ".join(f"{k.removesuffix('_version')} {v}" for k, v in env.items() if k.endswith("_version") and v)
            ),
        ],
        ["Git commit", escape(str(env.get("git_commit")))],
    ]
    warnings = "".join(f"<li>{escape(w)}</li>" for w in result.warnings)
    config = escape(json.dumps(result.config, indent=1))
    return (
        '<h2 id="overview">1. Benchmark overview</h2>'
        + _table(["Item", "Value"], rows, left=2)
        + (f'<div class="box warn"><b>Warnings</b><ul>{warnings}</ul></div>' if warnings else "")
        + f"<details><summary>Benchmark configuration</summary><pre>{config}</pre></details>"
    )


def _comparison(result: BenchmarkResult) -> str:
    headers = ["Model", "Method", "Status", *[label for _, label, _ in COMPARISON_METRICS], "Segments", "Errors"]
    rows, classes = [], []
    for run in result.runs:
        head = run.headline()
        counts = run.uncertainty.get("counts", {})
        rows.append(
            [escape(run.model), escape(run.method), escape(run.status)]
            + [_fmt(head[k], 3 if k != "latency_median" else 2) for k, _, _ in COMPARISON_METRICS]
            + [_fmt(metric(counts.get("num_segments")), 0), _fmt(metric(counts.get("num_errors")), 0)]
        )
        classes.append("" if run.status == "completed" else run.status)
    legend = (
        "Preferred direction: higher PQ/SQ/RQ/AUROC/AUPRC, lower AURC/Brier/ECE/latency. Error AUROC/AUPRC treat "
        "erroneous segments (false positives) as the positive class and the method's primary uncertainty as score. "
        "Grey italic entries are not available/undefined (hover for the reason)."
    )
    return (
        '<h2 id="comparison">2. Overall comparison</h2>'
        + _table(headers, rows, left=3, row_classes=classes)
        + f'<p class="small">{escape(legend)}</p>'
    )


def _baseline_vs_methods(result: BenchmarkResult) -> str:
    parts = ['<h2 id="baseline">3. Native baseline vs. probly methods</h2>']
    parts.append(
        '<p class="small">Absolute values, absolute and relative difference to the native baseline of the same model, '
        "and the sign of the change. No method is labeled 'better' automatically: confidence and uncertainty scores "
        "of different methods have different definitions, and methods that keep the native mask have identical "
        "segmentation metrics by construction.</p>"
    )
    for model in dict.fromkeys(r.model for r in result.runs):
        runs = [r for r in result.runs if r.model == model]
        native = next((r for r in runs if r.method_name == "native" and r.status == "completed"), None)
        headers = ["Metric", "Preferred"] + [r.method for r in runs]
        rows = []
        for key, label, direction in COMPARISON_METRICS:
            row = [escape(label), "higher" if direction == "+" else "lower"]
            base = native.headline()[key] if native else None
            for run in runs:
                value = run.headline()[key]
                cell = _fmt(value, 3 if key != "latency_median" else 2)
                if base is not None and base.is_ok and value.is_ok and run is not native:
                    delta = value.value - base.value  # ty: ignore[unsupported-operator]
                    rel = f", {delta / abs(base.value) * 100:+.1f}%" if base.value else ""
                    arrow = "&#9650;" if delta > 0 else ("&#9660;" if delta < 0 else "=")
                    cell += f' <span class="small">({delta:+.3f}{rel} {arrow})</span>'
                row.append(cell)
            rows.append(row)
        same_mask = [r.method for r in runs if "native deterministic" in str(r.method_info.get("evaluated_mask", ""))]
        parts.append(f"<h3>{escape(model)}</h3>" + _table(headers, rows, left=2))
        if same_mask:
            parts.append(
                f'<p class="small">Methods evaluating the native mask (PQ/SQ/RQ identical by construction): '
                f"{escape(', '.join(same_mask))}.</p>"
            )
        for run in runs:
            info = run.method_info
            if info:
                details = "".join(
                    f"<li><b>{escape(k)}</b>: {escape(json.dumps(v) if not isinstance(v, str) else v)}</li>"
                    for k, v in info.items()
                    if k != "name"
                )
                parts.append(
                    f"<details><summary>{escape(run.method)}: definition</summary><ul>{details}</ul></details>"
                )
    return "".join(parts)


def _visualizations(result: BenchmarkResult, visual: dict[str, Any]) -> str:
    parts = ['<h2 id="visual">4. Segmentation visualization</h2>']
    if not visual:
        parts.append("<p>No visualization data stored.</p>")
        return "".join(parts)
    colors = {c["id"]: tuple(c["color"]) for c in result.dataset.get("categories", [])}
    parts.append(
        '<p class="small">Per run: prediction (category colors, instances separated by brightness and white '
        "borders), correctness of predicted segments from the panoptic matching, and uncertainty. A pixel-wise map "
        "is only shown if the method computes pixel-wise uncertainty; otherwise the segment-level score is painted "
        "over each segment and labeled as such.</p>"
    )
    runs = [r for r in result.runs if r.status == "completed"]
    parts.extend(
        plots.to_img_tag(plots.sample_panels(sample_id, visual, runs, colors), sample_id)
        for sample_id in result.visualized_samples
    )
    return "".join(parts)


def _segmentation(result: BenchmarkResult) -> str:
    parts = ['<h2 id="segmentation">5. Segmentation metrics</h2>']
    headers = [
        "Model",
        "Method",
        "PQ",
        "PQ things",
        "PQ stuff",
        "SQ",
        "RQ",
        "TP",
        "FP (false alarms)",
        "FN (missed)",
        "Precision",
        "Recall",
        "Miss rate",
        "FDR",
    ]
    rows = []
    for run in result.runs:
        if run.status != "completed":
            continue
        p = run.panoptic
        d = p["detection"]
        rows.append(
            [escape(run.model), escape(run.method)]
            + [_fmt(metric(p[g]["pq"])) for g in ("overall", "things", "stuff")]
            + [_fmt(metric(p["overall"]["sq"])), _fmt(metric(p["overall"]["rq"]))]
            + [_fmt(metric(d[k]), 0) for k in ("tp", "fp", "fn")]
            + [_fmt(metric(d[k])) for k in ("precision", "recall", "miss_rate", "false_discovery_rate")]
        )
    parts.append(_table(headers, rows, left=2))
    parts.append(
        '<p class="small">PQ/SQ/RQ follow the official COCO/Cityscapes panoptic rules (IoU &gt; 0.5, void and crowd '
        "handling, mean over categories with TP+FP+FN &gt; 0). Precision = TP/(TP+FP), recall = TP/(TP+FN), "
        "miss rate = 1 - recall, false discovery rate (FDR) = 1 - precision (not the false positive rate).</p>"
    )
    categories = {str(c["id"]): c["name"] for c in result.dataset.get("categories", [])}
    completed = [r for r in result.runs if r.status == "completed"]
    if completed:
        headers = ["Category", *[f"{r.model}/{r.method}" for r in completed]]
        rows = []
        for cid, name in categories.items():
            cells = []
            for run in completed:
                values = run.panoptic["per_category"].get(cid, {})
                cells.append(
                    f"{_fmt(metric(values.get('pq')))} "
                    f'<span class="small">({metric(values.get("tp")).format(0)}/{metric(values.get("fp")).format(0)}'
                    f"/{metric(values.get('fn')).format(0)})</span>"
                )
            rows.append([escape(name), *cells])
        parts.append("<h3>Per category: PQ (TP/FP/FN)</h3>" + _table(headers, rows))
    return "".join(parts)


def _calibration(result: BenchmarkResult) -> str:
    runs = [r for r in result.runs if r.status == "completed"]
    rows = []
    for run in runs:
        cal = run.uncertainty["calibration"]
        rows.append(
            [escape(run.model), escape(run.method)] + [_fmt(metric(cal.get(k))) for k in ("brier", "ece", "nll")]
        )
    bins = runs[0].uncertainty["calibration"].get("num_bins", "") if runs else ""
    return (
        '<h2 id="calibration">6. Calibration quality</h2>'
        '<p class="small">Target: is the predicted segment correct (TP)? Brier = mean((p - y)^2), '
        f"ECE with {bins} equal-width bins (same for all runs), NLL = binary negative log-likelihood. The "
        "reliability diagrams show the observed fraction of correct segments per confidence bin and the number "
        "of segments per bin.</p>"
        + _table(["Model", "Method", "Brier", "ECE", "NLL"], rows, left=2)
        + plots.to_img_tag(plots.reliability_diagrams(runs), "reliability diagrams")
    )


def _error_detection(result: BenchmarkResult) -> str:
    runs = [r for r in result.runs if r.status == "completed"]
    rows = []
    component_names = sorted({c for r in runs for c in r.uncertainty["error_detection"].get("components", {})})
    for run in runs:
        ed = run.uncertainty["error_detection"]
        counts = run.uncertainty["counts"]
        rows.append(
            [escape(run.model), escape(run.method)]
            + [_fmt(metric(counts.get(k)), 0) for k in ("num_correct", "num_errors")]
            + [
                _fmt(metric(counts.get("error_rate"))),
                _fmt(metric(ed["primary"].get("auroc"))),
                _fmt(metric(ed["primary"].get("auprc"))),
            ]
            + [_fmt(metric(ed["components"].get(c, {}).get("auroc"))) for c in component_names]
        )
    headers = [
        "Model",
        "Method",
        "Correct",
        "Errors",
        "Error rate",
        "AUROC",
        "AUPRC",
        *[f"AUROC {c}" for c in component_names],
    ]
    return (
        '<h2 id="errors">7. Error detection</h2>'
        '<p class="small">Errors (false-positive segments) are the positive class; higher uncertainty should '
        "indicate an error. The AUPRC of a random score equals the error rate. Columns 'AUROC &lt;component&gt;' "
        "evaluate each available uncertainty component separately.</p>"
        + _table(headers, rows, left=2)
        + plots.to_img_tag(plots.error_detection_curves(runs), "ROC and PR curves")
    )


def _selective(result: BenchmarkResult) -> str:
    runs = [r for r in result.runs if r.status == "completed"]
    rows = []
    for run in runs:
        sp = run.uncertainty["selective_prediction"]
        rows.append(
            [escape(run.model), escape(run.method)]
            + [
                _fmt(metric(sp.get(k)))
                for k in ("risk_at_full_coverage", "aurc", "oracle_aurc", "random_aurc", "excess_aurc")
            ]
        )
    return (
        '<h2 id="selective">8. Selective prediction</h2>'
        '<p class="small">Loss: 1 for an erroneous segment, 0 for a correct one. AURC depends on the error rate '
        "of the model (see 'risk at full coverage'); 'excess AURC' = AURC - oracle AURC isolates the ranking "
        "quality. Rejecting segments does not account for missed objects and is not a simulation of safe "
        "vehicle or robot behavior.</p>"
        + _table(
            ["Model", "Method", "Risk @ full coverage", "AURC", "Oracle AURC", "Random AURC", "Excess AURC"],
            rows,
            left=2,
        )
        + plots.to_img_tag(plots.risk_coverage_curves(runs), "risk coverage curves")
    )


def _robustness(result: BenchmarkResult) -> str:
    runs = [r for r in result.runs if r.status == "completed"]
    parts = ['<h2 id="robustness">9. Robustness and OOD</h2>']
    rows = plots.scenario_rows(runs)
    if rows:
        parts.append(
            '<p class="small">Results grouped by the scenario label of each image (e.g. city or condition). '
            "A challenging condition is not automatically out-of-distribution.</p>"
        )
        parts.append(
            _table(
                ["Run", "Scenario", "Images", "PQ", "Segments", "Error AUROC"],
                [
                    [
                        escape(r["run"]),
                        escape(r["scenario"]),
                        str(r["num_images"]),
                        _fmt(metric(r["pq"])),
                        str(r["num_segments"]),
                        _fmt(metric(r["error_auroc"])),
                    ]
                    for r in rows
                ],
                left=2,
            )
        )
    ood_runs = [r for r in runs if r.ood.get("executed")]
    if ood_runs:
        parts.append(
            _table(
                ["Model", "Method", "Level", "ID", "OOD", "AUROC", "AUPR", "FPR@95TPR"],
                [
                    [
                        escape(r.model),
                        escape(r.method),
                        escape(r.ood["level"]),
                        _fmt(metric(r.ood["num_id"]), 0),
                        _fmt(metric(r.ood["num_ood"]), 0),
                        _fmt(metric(r.ood["auroc"])),
                        _fmt(metric(r.ood["aupr"])),
                        _fmt(metric(r.ood["fpr_at_95_tpr"])),
                    ]
                    for r in ood_runs
                ],
                left=3,
            )
        )
    else:
        reason = runs[0].ood.get("reason", "") if runs else ""
        parts.append(f"<p>OOD detection not executed: {escape(reason)}.</p>")
    return "".join(parts)


def _runtime(result: BenchmarkResult) -> str:
    runs = [r for r in result.runs if r.status == "completed"]
    native = {r.model: r for r in runs if r.method_name == "native"}
    rows = []
    for run in runs:
        total = run.runtime["phases"].get("total", {})
        base = native.get(run.model)
        ratio = ""
        if base is not None and total.get("median") and base.runtime["phases"].get("total", {}).get("median"):
            ratio = f"{total['median'] / base.runtime['phases']['total']['median']:.2f}x"
        samples = run.prepare_info.get("num_samples", 1)
        rows.append(
            [escape(run.model), escape(run.method), str(samples)]
            + [f"{total.get(k, float('nan')):.3f}" for k in ("median", "mean", "std", "p95")]
            + [
                ratio,
                f"{run.runtime.get('model_load_seconds', float('nan')):.1f}",
                f"{run.runtime.get('prepare_seconds', float('nan')):.2f}",
                f"{run.runtime.get('peak_gpu_memory_mb', float('nan')):.0f}",
                escape(str(run.runtime.get("device"))),
            ]
        )
    env = result.environment
    return (
        '<h2 id="runtime">10. Runtime</h2>'
        '<p class="small">End-to-end time per image from the loaded image to the final prediction including '
        "uncertainty; batch size 1, float32, after warm-up. Model loading and method preparation are one-time "
        f"costs. Hardware: {escape(str(env.get('gpu') or env.get('processor')))}, torch "
        f"{escape(str(env.get('torch_version')))}, {escape(str(env.get('torch_threads')))} CPU threads.</p>"
        + _table(
            [
                "Model",
                "Method",
                "Passes",
                "Median [s]",
                "Mean [s]",
                "Std [s]",
                "P95 [s]",
                "vs. native",
                "Load [s]",
                "Prepare [s]",
                "Peak GPU [MB]",
                "Device",
            ],
            rows,
            left=2,
        )
        + plots.to_img_tag(plots.runtime_bars(runs), "runtime")
    )


def _limitations(result: BenchmarkResult) -> str:
    items = "".join(f"<li>{escape(x)}</li>" for x in result.limitations)
    diagnostics = []
    for run in result.runs:
        if run.diagnostics:
            diag = ", ".join(f"{k}: {json.dumps(v)}" for k, v in run.diagnostics.items())
            diagnostics.append(f"<li><b>{escape(run.model)} / {escape(run.method)}</b>: {escape(diag)}</li>")
        diagnostics.extend(
            f"<li><b>{escape(run.model)} / {escape(run.method)}</b>: {escape(w)}</li>" for w in run.warnings
        )
    return f'<h2 id="limitations">11. Scientific limitations</h2><div class="box lim"><ul>{items}</ul></div>' + (
        f"<h3>Run diagnostics and warnings</h3><ul class='small'>{''.join(diagnostics)}</ul>" if diagnostics else ""
    )


def render_report(result: BenchmarkResult, visual: dict[str, Any] | None = None) -> str:
    """Render the complete HTML document."""
    nav = "".join(
        f'<a href="#{a}">{t}</a>'
        for a, t in [
            ("overview", "Overview"),
            ("comparison", "Comparison"),
            ("baseline", "Baseline vs. probly"),
            ("visual", "Visualization"),
            ("segmentation", "Segmentation"),
            ("calibration", "Calibration"),
            ("errors", "Error detection"),
            ("selective", "Selective prediction"),
            ("robustness", "Robustness/OOD"),
            ("runtime", "Runtime"),
            ("limitations", "Limitations"),
        ]
    )
    body = "".join(
        [
            _overview(result),
            _comparison(result),
            _baseline_vs_methods(result),
            _visualizations(result, visual or {}),
            _segmentation(result),
            _calibration(result),
            _error_detection(result),
            _selective(result),
            _robustness(result),
            _runtime(result),
            _limitations(result),
        ]
    )
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{escape(result.name)} - probly segmentation benchmark</title><style>{CSS}</style></head><body><main>"
        f"<h1>{escape(result.name)}</h1><p class='small'>Uncertainty-aware panoptic segmentation benchmark "
        f"(probly_segbench)</p><nav>{nav}</nav>{body}</main></body></html>"
    )


def write_report(result: BenchmarkResult, path: Path) -> Path:
    """Render and write the report; visualization data is taken from memory or from the result directory."""
    from probly_segbench.engine import load_visual_data  # noqa: PLC0415

    visual = getattr(result, "visual_data", None)
    if not visual and result.source_dir:
        visual = load_visual_data(result.source_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(result, visual), encoding="utf-8")
    return path


__all__ = ["render_report", "write_report"]
