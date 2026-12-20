"""Matplotlib figures for the HTML report; every function returns a base64 encoded PNG."""

from __future__ import annotations

import base64
import io
from typing import TYPE_CHECKING, Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from probly_segbench.results import metric

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from probly_segbench.results import RunResult

PALETTE = ["#1b6ca8", "#d1495b", "#2e933c", "#edae49", "#7b4b94", "#00798c", "#6b6b6b", "#a05a2c"]


def _encode(fig: Figure) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _label(run: RunResult) -> str:
    return f"{run.model} / {run.method}"


def reliability_diagrams(runs: list[RunResult]) -> str | None:
    """One reliability diagram per run: accuracy vs. mean confidence per bin, counts below, ideal diagonal."""
    runs = [r for r in runs if r.uncertainty.get("calibration", {}).get("reliability")]
    if not runs:
        return None
    cols = min(3, len(runs))
    rows = (len(runs) + cols - 1) // cols
    fig, axes = plt.subplots(
        rows * 2, cols, figsize=(4.2 * cols, 4.6 * rows), squeeze=False, gridspec_kw={"height_ratios": [3, 1] * rows}
    )
    for i, run in enumerate(runs):
        ax, ax_count = axes[2 * (i // cols), i % cols], axes[2 * (i // cols) + 1, i % cols]
        bins = run.uncertainty["calibration"]["reliability"]
        centers = [(b["lower"] + b["upper"]) / 2 for b in bins]
        width = bins[0]["upper"] - bins[0]["lower"]
        acc = [b["accuracy"] if b["accuracy"] is not None else np.nan for b in bins]
        conf = [b["mean_confidence"] if b["mean_confidence"] is not None else np.nan for b in bins]
        ax.bar(centers, acc, width=width * 0.9, color="#1b6ca8", alpha=0.75, label="observed accuracy")
        ax.plot(conf, acc, "o", color="#d1495b", ms=4, label="(mean confidence, accuracy)")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="ideal")
        ece = metric(run.uncertainty["calibration"].get("ece")).format()
        ax.set(xlim=(0, 1), ylim=(0, 1), ylabel="fraction correct", title=f"{_label(run)}\nECE={ece}")
        ax.title.set_fontsize(9)
        ax_count.bar(centers, [b["count"] for b in bins], width=width * 0.9, color="#6b6b6b")
        ax_count.set(xlim=(0, 1), xlabel="segment confidence", ylabel="count")
        if i == 0:
            ax.legend(fontsize=7, loc="upper left")
    for j in range(len(runs), rows * cols):
        axes[2 * (j // cols), j % cols].axis("off")
        axes[2 * (j // cols) + 1, j % cols].axis("off")
    fig.tight_layout()
    return _encode(fig)


def error_detection_curves(runs: list[RunResult]) -> str | None:
    """ROC and precision-recall curves of the primary uncertainty (errors are the positive class)."""
    runs = [r for r in runs if "roc" in r.uncertainty.get("error_detection", {}).get("primary", {})]
    if not runs:
        return None
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(10, 4.2))
    for i, run in enumerate(runs):
        primary = run.uncertainty["error_detection"]["primary"]
        color = PALETTE[i % len(PALETTE)]
        auroc, auprc = metric(primary["auroc"]).format(), metric(primary["auprc"]).format()
        ax_roc.plot(primary["roc"]["x"], primary["roc"]["y"], color=color, label=f"{_label(run)} ({auroc})")
        ax_pr.plot(primary["pr"]["x"], primary["pr"]["y"], color=color, label=f"{_label(run)} ({auprc})")
        rate = metric(primary.get("error_rate")).value
        if rate is not None:
            ax_pr.axhline(rate, color=color, ls=":", lw=1)
    ax_roc.plot([0, 1], [0, 1], "k--", lw=1)
    ax_roc.set(xlabel="false positive rate", ylabel="true positive rate (errors found)", title="ROC (AUROC)")
    ax_pr.set(xlabel="recall (errors)", ylabel="precision (errors)", title="Precision-recall (AP); dotted: error rate")
    for ax in (ax_roc, ax_pr):
        ax.legend(fontsize=7)
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
    fig.tight_layout()
    return _encode(fig)


def risk_coverage_curves(runs: list[RunResult]) -> str | None:
    """Risk-coverage curves; dotted lines show the expected risk of random rejection."""
    runs = [r for r in runs if "curve" in r.uncertainty.get("selective_prediction", {})]
    if not runs:
        return None
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for i, run in enumerate(runs):
        sp = run.uncertainty["selective_prediction"]
        color = PALETTE[i % len(PALETTE)]
        aurc = metric(sp["aurc"]).format()
        ax.plot(sp["curve"]["coverage"], sp["curve"]["risk"], color=color, label=f"{_label(run)} (AURC {aurc})")
        full = metric(sp.get("risk_at_full_coverage")).value
        if full is not None:
            ax.axhline(full, color=color, ls=":", lw=1)
    ax.set(xlabel="coverage (fraction of segments kept)", ylabel="risk (error rate of kept segments)", xlim=(0, 1))
    ax.invert_xaxis()
    ax.legend(fontsize=7)
    ax.set_title("Risk-coverage (most uncertain segments rejected first); dotted: random rejection", fontsize=9)
    fig.tight_layout()
    return _encode(fig)


def runtime_bars(runs: list[RunResult]) -> str | None:
    """Stacked median phase durations per run."""
    runs = [r for r in runs if r.runtime.get("phases")]
    if not runs:
        return None
    phases = ["preprocess", "encode", "decode", "postprocess", "uncertainty"]
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(runs) + 1.5))
    labels = [_label(r) for r in runs]
    left = np.zeros(len(runs))
    for j, phase in enumerate(phases):
        values = np.array([r.runtime["phases"].get(phase, {}).get("median", 0.0) for r in runs])
        ax.barh(labels, values, left=left, color=PALETTE[j], label=phase)
        left += values
    ax.set_xlabel("median seconds per image")
    ax.legend(fontsize=7, ncols=len(phases), loc="lower right")
    ax.invert_yaxis()
    fig.tight_layout()
    return _encode(fig)


def _colorize(categories: np.ndarray, segments: np.ndarray, colors: dict[int, tuple[int, int, int]]) -> np.ndarray:
    out = np.zeros((*categories.shape, 3), dtype=np.float64)
    for cid, color in colors.items():
        out[categories == cid] = np.array(color) / 255.0
    # Distinguish instances: modulate brightness by segment id and draw segment borders.
    shade = 0.75 + 0.25 * ((segments.astype(np.int64) * 2654435761) % 97 / 96.0)
    out *= shade[..., None]
    border = np.zeros(segments.shape, dtype=bool)
    border[:-1] |= segments[:-1] != segments[1:]
    border[:, :-1] |= segments[:, :-1] != segments[:, 1:]
    out[border] = 1.0
    out[categories < 0] = 0.0
    return np.clip(out, 0, 1)


def sample_panels(
    sample_id: str,
    visual: dict[str, np.ndarray],
    runs: list[RunResult],
    colors: dict[int, tuple[int, int, int]],
) -> str | None:
    """Image, ground truth and, per run, prediction / correctness / uncertainty panels."""
    if f"{sample_id}/image" not in visual:
        return None
    runs = [r for r in runs if f"{sample_id}/{r.key}/segments" in visual]
    n_rows = 1 + len(runs)
    fig, axes = plt.subplots(n_rows, 3, figsize=(13, 2.9 * n_rows), squeeze=False)
    axes[0, 0].imshow(visual[f"{sample_id}/image"])
    axes[0, 0].set_title(f"{sample_id}: image", fontsize=9)
    gt = _colorize(visual[f"{sample_id}/gt_categories"], visual[f"{sample_id}/gt_segments"], colors)
    gt[visual[f"{sample_id}/gt_crowd"]] *= 0.5
    axes[0, 1].imshow(gt)
    axes[0, 1].set_title("ground truth (black: void, dark: crowd)", fontsize=9)
    axes[0, 2].axis("off")
    for i, run in enumerate(runs, start=1):
        key = f"{sample_id}/{run.key}"
        pred = _colorize(visual[f"{key}/categories"], visual[f"{key}/segments"], colors)
        axes[i, 0].imshow(pred)
        axes[i, 0].set_title(f"{_label(run)}: prediction", fontsize=9)
        status = visual[f"{key}/status"]
        overlay = np.full((*status.shape, 3), 0.15)
        overlay[status == 1] = (0.18, 0.58, 0.24)
        overlay[status == 2] = (0.82, 0.29, 0.36)
        overlay[status == 3] = (0.55, 0.55, 0.55)
        overlay[visual[f"{key}/missed"] & (status == 0)] = (0.93, 0.68, 0.29)
        overlay[visual[f"{key}/missed"] & (status != 0)] = overlay[visual[f"{key}/missed"] & (status != 0)] * 0.6 + (
            np.array([0.93, 0.68, 0.29]) * 0.4
        )
        axes[i, 1].imshow(overlay)
        axes[i, 1].set_title("green: correct (TP), red: false positive,\ngrey: ignored, orange: missed GT", fontsize=8)
        pixel_keys = [k for k in visual if k.startswith(f"{key}/pixel_")]
        preferred = [k for k in pixel_keys if k.endswith("total_entropy")] or pixel_keys
        if preferred:
            unc = visual[preferred[0]]
            title = f"pixel-wise {preferred[0].rsplit('/pixel_', 1)[1]}"
        else:
            unc = visual[f"{key}/segment_uncertainty"]
            title = "SEGMENT-level uncertainty (constant per segment)"
        im = axes[i, 2].imshow(unc, cmap="magma")
        fig.colorbar(im, ax=axes[i, 2], fraction=0.03)
        axes[i, 2].set_title(title, fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    return _encode(fig)


def to_img_tag(data: str | None, alt: str) -> str:
    """HTML ``<img>`` tag for a base64 PNG (empty string if ``data`` is ``None``)."""
    if data is None:
        return ""
    return f'<img alt="{alt}" src="data:image/png;base64,{data}">'


def scenario_rows(runs: list[RunResult]) -> list[dict[str, Any]]:
    """Flatten per-scenario results."""
    rows = []
    for run in runs:
        for scenario, values in run.scenarios.items():
            rows.append({"run": _label(run), "scenario": scenario} | values)
    return rows


__all__ = [
    "error_detection_curves",
    "reliability_diagrams",
    "risk_coverage_curves",
    "runtime_bars",
    "sample_panels",
    "scenario_rows",
    "to_img_tag",
]
