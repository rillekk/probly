"""Segment-level uncertainty evaluation.

Input is the *segment table*: one row per predicted segment that the panoptic evaluator classified as ``tp``
(correct, ``y = 1``) or ``fp`` (error, ``y = 0``). Segments the panoptic evaluator ignores (mostly on void or crowd
regions) are excluded. Missed ground-truth objects (false negatives) have no predicted segment and therefore no score;
they cannot enter this evaluation and are reported separately.

Score directions:

* ``confidence`` in ``[0, 1]``: estimated probability that the segment is correct. Used for calibration metrics.
* ``uncertainty`` (and every uncertainty component): higher = more uncertain. Used for error detection, where an
  *error* is the positive class, and for selective prediction, where the most uncertain segments are rejected first.

Probly functions used: :func:`probly.metrics.roc_auc_score`, :func:`probly.metrics.average_precision_score`,
:func:`probly.metrics.roc_curve`, :func:`probly.metrics.precision_recall_curve`, :func:`probly.metrics.brier_loss`,
:func:`probly.metrics.log_loss` and :func:`probly.evaluation.selective_prediction.selective_prediction`.

The binary ECE and the reliability diagram are computed here and not with
:func:`probly.metrics.expected_calibration_error` because the latter bins the *maximum class probability* of a
multi-class prediction. For the binary target "segment is correct" this would bin ``max(p, 1 - p)`` instead of
``p`` and mix up over- and under-confidence.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from probly.evaluation.ood import (
    out_of_distribution_detection_aupr,
    out_of_distribution_detection_auroc,
    out_of_distribution_detection_fpr_at_x_tpr,
)
from probly.evaluation.selective_prediction import selective_prediction
from probly.metrics import (
    average_precision_score,
    brier_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from probly_segbench.values import MetricValue

NLL_EPS = 1e-7
"""Confidences are clipped to ``[NLL_EPS, 1 - NLL_EPS]`` for the negative log-likelihood only."""


@dataclass(slots=True)
class SegmentScores:
    """Scores and correctness labels of the evaluated segments of one run.

    Attributes:
        correct: ``int`` array of shape ``(n,)``, ``1`` = correct (TP), ``0`` = error (FP).
        confidence: ``float`` array of shape ``(n,)`` or ``None`` if the method provides no confidences.
        uncertainty: ``float`` array of shape ``(n,)`` (primary score) or ``None``.
        components: Additional uncertainty components, each of shape ``(n,)``.
    """

    correct: np.ndarray
    confidence: np.ndarray | None
    uncertainty: np.ndarray | None
    components: dict[str, np.ndarray]


@dataclass(slots=True)
class UncertaintySummary:
    """Results of the uncertainty evaluation of one run.

    Attributes:
        counts: Number of segments, errors and the error rate at full coverage.
        calibration: Brier score, ECE, NLL and the reliability diagram bins.
        error_detection: AUROC/AUPRC per score (primary and each component) and curves of the primary score.
        selective_prediction: AURC, oracle AURC, random-rejection AURC and the risk-coverage curve.
        warnings: Data problems found (e.g. non-finite scores).
    """

    counts: dict[str, MetricValue]
    calibration: dict[str, Any]
    error_detection: dict[str, Any]
    selective_prediction: dict[str, Any]
    warnings: list[str]


def _as_float(value: Any) -> float:  # noqa: ANN401
    """Convert a scalar returned by a probly metric (typed as ``object``) to ``float``."""
    return float(value)


def _finite_mask(values: np.ndarray | None, name: str, warnings: list[str]) -> np.ndarray | None:
    if values is None:
        return None
    mask = np.isfinite(values)
    if not mask.all():
        warnings.append(f"{int((~mask).sum())} segments with non-finite {name} were excluded from its metrics.")
    return mask


def evaluate_calibration(confidence: np.ndarray | None, correct: np.ndarray, num_bins: int = 15) -> dict[str, Any]:
    """Calibration of segment confidences with respect to segment correctness.

    Args:
        confidence: Shape ``(n,)``, values in ``[0, 1]``, or ``None``.
        correct: Shape ``(n,)``, values in ``{0, 1}``.
        num_bins: Number of equal-width bins on ``[0, 1]`` for ECE and the reliability diagram.

    Returns:
        ``brier`` (binary Brier score ``mean((p - y)^2)``), ``ece``, ``nll`` as :class:`MetricValue` and
        ``reliability``: list of bins with ``lower``, ``upper``, ``count``, ``mean_confidence``, ``accuracy``.
    """
    if confidence is None:
        na = MetricValue.not_available("method provides no segment confidence")
        return {"brier": na, "ece": na, "nll": na, "reliability": []}
    if len(correct) == 0:
        undefined = MetricValue.undefined("no evaluated segments")
        return {"brier": undefined, "ece": undefined, "nll": undefined, "reliability": []}
    y = correct.astype(np.int64)
    probs = np.stack([1.0 - confidence, confidence], axis=1)
    # probly's multi-class Brier loss sums over both classes, which equals 2 * (p - y)^2 for two classes.
    brier = _as_float(brier_loss(probs, y)) / 2.0
    clipped = np.clip(confidence, NLL_EPS, 1.0 - NLL_EPS)
    nll = _as_float(log_loss(np.stack([1.0 - clipped, clipped], axis=1), y))

    edges = np.linspace(0.0, 1.0, num_bins + 1)
    bin_index = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, num_bins - 1)
    bins = []
    ece = 0.0
    for b in range(num_bins):
        in_bin = bin_index == b
        count = int(in_bin.sum())
        entry: dict[str, Any] = {"lower": float(edges[b]), "upper": float(edges[b + 1]), "count": count}
        if count:
            mean_conf = float(confidence[in_bin].mean())
            acc = float(y[in_bin].mean())
            entry |= {"mean_confidence": mean_conf, "accuracy": acc}
            ece += count / len(y) * abs(acc - mean_conf)
        else:
            entry |= {"mean_confidence": None, "accuracy": None}
        bins.append(entry)
    return {
        "brier": MetricValue.ok(brier),
        "ece": MetricValue.ok(ece),
        "nll": MetricValue.ok(nll),
        "reliability": bins,
        "num_bins": num_bins,
    }


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 200) -> dict[str, list[float]]:
    if len(x) > max_points:
        idx = np.unique(np.linspace(0, len(x) - 1, max_points).round().astype(int))
        x, y = x[idx], y[idx]
    return {"x": [float(v) for v in x], "y": [float(v) for v in y]}


def evaluate_error_detection(
    scores: np.ndarray | None,
    correct: np.ndarray,
    with_curves: bool = False,
) -> dict[str, Any]:
    """Error detection: how well does a score rank erroneous segments above correct ones.

    Args:
        scores: Uncertainty scores of shape ``(n,)`` (higher = more uncertain) or ``None``.
        correct: Shape ``(n,)``, ``1`` = correct.
        with_curves: Also return the ROC and precision-recall curves.

    Returns:
        ``auroc`` and ``auprc`` (average precision with errors as the positive class) as :class:`MetricValue`,
        ``error_rate`` (the AUPRC of a random score), and optionally ``roc`` and ``pr`` curves.
    """
    if scores is None:
        na = MetricValue.not_available("method provides no uncertainty score")
        return {"auroc": na, "auprc": na}
    errors = (1 - correct).astype(np.int64)
    n_err = int(errors.sum())
    if n_err == 0 or n_err == len(errors):
        what = "no erroneous" if n_err == 0 else "no correct"
        undefined = MetricValue.undefined(f"{what} segments; error detection is not defined")
        return {"auroc": undefined, "auprc": undefined}
    out: dict[str, Any] = {
        "auroc": MetricValue.ok(_as_float(roc_auc_score(errors, scores))),
        "auprc": MetricValue.ok(_as_float(average_precision_score(errors, scores))),
        "error_rate": MetricValue.ok(n_err / len(errors)),
    }
    if with_curves:
        fpr, tpr, _ = roc_curve(errors, scores)
        precision, recall, _ = precision_recall_curve(errors, scores)
        out["roc"] = _downsample_curve(np.asarray(fpr), np.asarray(tpr))
        out["pr"] = _downsample_curve(np.asarray(recall), np.asarray(precision))
    return out


def evaluate_selective_prediction(scores: np.ndarray | None, correct: np.ndarray, n_bins: int = 50) -> dict[str, Any]:
    """Selective prediction with the 0/1 segment loss.

    Segments are rejected in order of decreasing uncertainty. ``risk`` is the error rate of the accepted segments,
    ``coverage`` the accepted fraction. Uses :func:`probly.evaluation.selective_prediction.selective_prediction`,
    which evaluates the risk after rejecting ``i * (n // n_bins)`` segments for ``i = 0..n_bins-1`` and integrates
    over an evenly spaced rejection grid on ``[0, 1]``.

    Args:
        scores: Uncertainty scores of shape ``(n,)`` or ``None``.
        correct: Shape ``(n,)``, ``1`` = correct.
        n_bins: Maximum number of curve points; reduced to ``n`` for small tables.

    Returns:
        ``aurc``, ``oracle_aurc`` (perfect ranking), ``random_aurc`` (equals the full-coverage error rate in
        expectation), ``excess_aurc`` (``aurc - oracle_aurc``), ``risk_at_full_coverage`` and the ``curve``.
    """
    if scores is None:
        na = MetricValue.not_available("method provides no uncertainty score")
        return {"aurc": na, "oracle_aurc": na, "random_aurc": na, "excess_aurc": na}
    n = len(correct)
    if n < 2:
        undefined = MetricValue.undefined("fewer than two evaluated segments")
        return {"aurc": undefined, "oracle_aurc": undefined, "random_aurc": undefined, "excess_aurc": undefined}
    losses = (1 - correct).astype(np.float64)
    bins = min(n_bins, n)
    aurc, bin_losses = selective_prediction(scores.astype(np.float64), losses, n_bins=bins)
    oracle_aurc, _ = selective_prediction(losses, losses, n_bins=bins)
    bin_len = n // bins
    coverage = [1.0 - i * bin_len / n for i in range(bins)]
    risk_full = float(losses.mean())
    return {
        "aurc": MetricValue.ok(_as_float(aurc)),
        "oracle_aurc": MetricValue.ok(_as_float(oracle_aurc)),
        "random_aurc": MetricValue.ok(risk_full),
        "excess_aurc": MetricValue.ok(_as_float(aurc) - _as_float(oracle_aurc)),
        "risk_at_full_coverage": MetricValue.ok(risk_full),
        "curve": {"coverage": coverage, "risk": [float(v) for v in np.asarray(bin_losses)]},
    }


def evaluate_uncertainty(
    table: SegmentScores,
    calibration_bins: int = 15,
    selective_bins: int = 50,
) -> UncertaintySummary:
    """Run all segment-level uncertainty evaluations for one model/method run.

    Args:
        table: Scores of all evaluated (TP or FP) segments.
        calibration_bins: Number of bins for ECE / reliability diagram.
        selective_bins: Maximum number of points of the risk-coverage curve.

    Returns:
        The summary; metrics that cannot be computed carry a non-``ok`` status.
    """
    warnings: list[str] = []
    correct = table.correct.astype(np.int64)
    n = len(correct)
    counts = {
        "num_segments": MetricValue.ok(n),
        "num_correct": MetricValue.ok(int(correct.sum())),
        "num_errors": MetricValue.ok(int(n - correct.sum())),
        "error_rate": MetricValue.ok(float(1 - correct.mean())) if n else MetricValue.undefined("no segments"),
    }

    conf_mask = _finite_mask(table.confidence, "confidence", warnings)
    confidence = table.confidence[conf_mask] if table.confidence is not None and conf_mask is not None else None
    calibration = evaluate_calibration(
        confidence, correct[conf_mask] if conf_mask is not None else correct, calibration_bins
    )

    unc_mask = _finite_mask(table.uncertainty, "uncertainty", warnings)
    if table.uncertainty is not None and unc_mask is not None:
        primary, primary_correct = table.uncertainty[unc_mask], correct[unc_mask]
    else:
        primary, primary_correct = None, correct
    error_detection: dict[str, Any] = {"primary": evaluate_error_detection(primary, primary_correct, True)}
    components: dict[str, Any] = {}
    for name, values in sorted(table.components.items()):
        mask = _finite_mask(values, name, warnings)
        if mask is None:
            continue
        components[name] = evaluate_error_detection(values[mask], correct[mask])
    error_detection["components"] = components
    selective = evaluate_selective_prediction(primary, primary_correct, selective_bins)
    return UncertaintySummary(counts, calibration, error_detection, selective, warnings)


def evaluate_ood_detection(
    in_distribution: np.ndarray,
    out_of_distribution: np.ndarray,
    level: str,
) -> dict[str, Any]:
    """Out-of-distribution detection from aggregated uncertainty scores.

    Uses :mod:`probly.evaluation.ood`. OOD samples are the positive class; higher scores must indicate OOD.

    Args:
        in_distribution: Scores of in-distribution units, shape ``(n_id,)``.
        out_of_distribution: Scores of OOD units, shape ``(n_ood,)``.
        level: Evaluation level the scores belong to (``"image"``, ``"segment"`` or ``"pixel"``); reported as is so
            that different levels are never mixed.

    Returns:
        AUROC, AUPR and FPR@95TPR, or undefined values if either group is empty.
    """
    if len(in_distribution) == 0 or len(out_of_distribution) == 0:
        undefined = MetricValue.undefined("ID or OOD group is empty")
        return {"level": level, "auroc": undefined, "aupr": undefined, "fpr_at_95_tpr": undefined}
    ind = np.asarray(in_distribution, dtype=np.float64)
    ood = np.asarray(out_of_distribution, dtype=np.float64)
    return {
        "level": level,
        "auroc": MetricValue.ok(out_of_distribution_detection_auroc(ind, ood)),
        "aupr": MetricValue.ok(out_of_distribution_detection_aupr(ind, ood)),
        "fpr_at_95_tpr": MetricValue.ok(out_of_distribution_detection_fpr_at_x_tpr(ind, ood, 0.95)),
        "num_id": MetricValue.ok(len(ind)),
        "num_ood": MetricValue.ok(len(ood)),
    }


def is_finite_number(value: float | None) -> bool:
    """Return whether ``value`` is a finite float."""
    return value is not None and math.isfinite(value)


__all__ = [
    "SegmentScores",
    "UncertaintySummary",
    "evaluate_calibration",
    "evaluate_error_detection",
    "evaluate_ood_detection",
    "evaluate_selective_prediction",
    "evaluate_uncertainty",
]
