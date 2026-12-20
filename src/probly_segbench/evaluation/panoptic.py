"""Panoptic quality evaluation and ground-truth matching.

The matching rules reproduce ``pq_compute_single_core`` of the official COCO panoptic API
(https://github.com/cocodataset/panopticapi), which is also what the official Cityscapes panoptic evaluation
(``cityscapesscripts.evaluation.evalPanopticSemanticLabeling``) uses. The official code works on PNG/JSON files and
does not expose its matches; this module performs the same computation in memory and additionally returns the
match of every predicted segment, which the uncertainty evaluation reuses. Using a single matching implementation for
both segmentation metrics and uncertainty labels avoids two diverging definitions of "correct".

Rules (per image):

1. A ground-truth segment and a predicted segment of the *same category* are a true positive (TP) if their
   IoU is strictly greater than 0.5. Pixels of the prediction that fall on void ground truth are removed from the
   union. Because IoU > 0.5 matches are unique, no assignment problem has to be solved.
2. Ground-truth crowd segments are never matched.
3. Unmatched, non-crowd ground-truth segments are false negatives (FN).
4. An unmatched predicted segment is a false positive (FP) unless more than half of its pixels lie on void ground
   truth or on a crowd region of the same category; such segments are *ignored* (neither FP nor TP).

Aggregation follows the official code: per-category PQ/SQ/RQ, then the unweighted mean over all categories that
have at least one TP, FP or FN in the whole dataset. Following the official implementation, a category with TP=0
contributes SQ=0 to the averaged SQ; in the per-category table this SQ is reported as ``undefined`` instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np

from probly_segbench.structures import VOID_SEGMENT_ID
from probly_segbench.values import MetricValue, ratio

if TYPE_CHECKING:
    from probly_segbench.structures import CategorySet, PanopticAnnotation, PanopticPrediction

IOU_THRESHOLD = 0.5
"""Official matching threshold; a match requires IoU strictly greater than this value."""

_OFFSET = 1 << 31

type PredStatus = Literal["tp", "fp", "ignored"]
type GtStatus = Literal["tp", "fn", "crowd"]


@dataclass(slots=True)
class CategoryCounts:
    """Accumulated matching statistics of one category."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    iou_sum: float = 0.0

    def add(self, other: CategoryCounts) -> None:
        """Add the counts of ``other`` in place."""
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.iou_sum += other.iou_sum


@dataclass(slots=True)
class PredSegmentMatch:
    """Matching result of one predicted segment.

    Attributes:
        segment_id: Predicted segment id.
        category_id: Predicted category.
        status: ``tp`` (correct), ``fp`` (error) or ``ignored`` (mostly on void/crowd, excluded from evaluation).
        iou: IoU with the matched ground-truth segment for TPs, otherwise the largest IoU with any non-crowd
            ground-truth segment of the same category (``0.0`` if none overlaps).
        matched_gt_id: Id of the matched ground-truth segment, if any.
    """

    segment_id: int
    category_id: int
    status: PredStatus
    iou: float
    matched_gt_id: int | None = None


@dataclass(slots=True)
class GtSegmentMatch:
    """Matching result of one ground-truth segment."""

    segment_id: int
    category_id: int
    status: GtStatus
    area: int
    matched_pred_id: int | None = None


@dataclass(slots=True)
class ImageMatch:
    """All matching results of one image."""

    per_category: dict[int, CategoryCounts]
    predictions: list[PredSegmentMatch]
    ground_truth: list[GtSegmentMatch]


def match_image(gt: PanopticAnnotation, pred: PanopticPrediction, categories: CategorySet) -> ImageMatch:  # noqa: C901, PLR0912, PLR0915 - mirrors panopticapi step by step
    """Match the predicted segments of one image to the ground truth.

    Args:
        gt: Ground truth; ``segment_map`` of shape ``(H, W)``, ``0`` = void.
        pred: Prediction with ``segment_map`` of the same shape, ``0`` = unassigned.
        categories: Benchmark categories; only these are evaluated.

    Returns:
        Per-category counts and per-segment matching results.

    Raises:
        ValueError: If the maps have different shapes or ids are inconsistent.
    """
    if gt.segment_map.shape != pred.segment_map.shape:
        msg = f"Ground truth shape {gt.segment_map.shape} differs from prediction shape {pred.segment_map.shape}."
        raise ValueError(msg)
    gt_info = {s.segment_id: s for s in gt.segments}
    pred_info = {s.segment_id: s for s in pred.segments}

    gt_flat = gt.segment_map.astype(np.int64).ravel()
    pred_flat = pred.segment_map.astype(np.int64).ravel()
    combined = gt_flat * _OFFSET + pred_flat
    pair_ids, pair_counts = np.unique(combined, return_counts=True)
    intersections: dict[tuple[int, int], int] = {
        (int(p // _OFFSET), int(p % _OFFSET)): int(c) for p, c in zip(pair_ids, pair_counts, strict=True)
    }
    gt_areas: dict[int, int] = {}
    pred_areas: dict[int, int] = {}
    for (g, p), count in intersections.items():
        gt_areas[g] = gt_areas.get(g, 0) + count
        pred_areas[p] = pred_areas.get(p, 0) + count

    unknown_gt = set(gt_areas) - set(gt_info) - {VOID_SEGMENT_ID}
    unknown_pred = set(pred_areas) - set(pred_info) - {VOID_SEGMENT_ID}
    if unknown_gt or unknown_pred:
        msg = f"Segment ids without info: ground truth {sorted(unknown_gt)}, prediction {sorted(unknown_pred)}."
        raise ValueError(msg)

    evaluated = set(categories.ids)
    per_category = {cid: CategoryCounts() for cid in evaluated}
    crowd_by_category: dict[int, int] = {s.category_id: s.segment_id for s in gt.segments if s.is_crowd}

    matched_gt: dict[int, tuple[int, float]] = {}
    matched_pred: dict[int, tuple[int, float]] = {}
    best_iou: dict[int, float] = {}
    for (g, p), inter in intersections.items():
        if g not in gt_info or p not in pred_info:
            continue
        gs, ps = gt_info[g], pred_info[p]
        if gs.is_crowd or gs.category_id != ps.category_id:
            continue
        union = pred_areas[p] + gt_areas[g] - inter - intersections.get((VOID_SEGMENT_ID, p), 0)
        iou = inter / union
        best_iou[p] = max(best_iou.get(p, 0.0), iou)
        if iou > IOU_THRESHOLD:
            matched_gt[g] = (p, iou)
            matched_pred[p] = (g, iou)

    gt_results: list[GtSegmentMatch] = []
    for g, gs in gt_info.items():
        area = gt_areas.get(g, 0)
        if gs.category_id not in evaluated:
            continue
        if gs.is_crowd:
            gt_results.append(GtSegmentMatch(g, gs.category_id, "crowd", area))
        elif g in matched_gt:
            p, iou = matched_gt[g]
            per_category[gs.category_id].tp += 1
            per_category[gs.category_id].iou_sum += iou
            gt_results.append(GtSegmentMatch(g, gs.category_id, "tp", area, p))
        else:
            per_category[gs.category_id].fn += 1
            gt_results.append(GtSegmentMatch(g, gs.category_id, "fn", area))

    pred_results: list[PredSegmentMatch] = []
    for p, ps in pred_info.items():
        if ps.category_id not in evaluated:
            continue
        if p in matched_pred:
            g, iou = matched_pred[p]
            pred_results.append(PredSegmentMatch(p, ps.category_id, "tp", iou, g))
            continue
        ignored_pixels = intersections.get((VOID_SEGMENT_ID, p), 0)
        if ps.category_id in crowd_by_category:
            ignored_pixels += intersections.get((crowd_by_category[ps.category_id], p), 0)
        if ignored_pixels / pred_areas[p] > IOU_THRESHOLD:
            pred_results.append(PredSegmentMatch(p, ps.category_id, "ignored", best_iou.get(p, 0.0)))
            continue
        per_category[ps.category_id].fp += 1
        pred_results.append(PredSegmentMatch(p, ps.category_id, "fp", best_iou.get(p, 0.0)))

    return ImageMatch(per_category, pred_results, gt_results)


@dataclass(slots=True)
class PanopticSummary:
    """Aggregated panoptic metrics.

    Attributes:
        overall: Metrics for all categories, keys ``pq``, ``sq``, ``rq``, ``n_categories``.
        things: Same for thing categories.
        stuff: Same for stuff categories.
        per_category: Per-category metrics and counts.
        detection: Segment-level counts summed over categories and the derived precision, recall,
            miss rate (``1 - recall``) and false discovery rate (``1 - precision``).
        num_images: Number of evaluated images.
    """

    overall: dict[str, MetricValue]
    things: dict[str, MetricValue]
    stuff: dict[str, MetricValue]
    per_category: dict[int, dict[str, MetricValue]]
    detection: dict[str, MetricValue]
    num_images: int


@dataclass
class PanopticAccumulator:
    """Accumulates :class:`ImageMatch` results over a dataset and computes PQ/SQ/RQ."""

    categories: CategorySet
    counts: dict[int, CategoryCounts] = field(default_factory=dict)
    num_images: int = 0

    def __post_init__(self) -> None:
        """Initialize per-category counters."""
        if not self.counts:
            self.counts = {cid: CategoryCounts() for cid in self.categories.ids}

    def add(self, image_match: ImageMatch) -> None:
        """Add the statistics of one image."""
        for cid, counts in image_match.per_category.items():
            self.counts[cid].add(counts)
        self.num_images += 1

    def _average(self, category_ids: set[int]) -> dict[str, MetricValue]:
        pq = sq = rq = 0.0
        n = 0
        for cid in category_ids:
            c = self.counts[cid]
            denom = c.tp + 0.5 * c.fp + 0.5 * c.fn
            if denom == 0:
                continue
            n += 1
            pq += c.iou_sum / denom
            sq += c.iou_sum / c.tp if c.tp else 0.0
            rq += c.tp / denom
        if n == 0:
            reason = "no category of this group has any TP, FP or FN"
            undefined = MetricValue.undefined(reason)
            return {"pq": undefined, "sq": undefined, "rq": undefined, "n_categories": MetricValue.ok(0)}
        return {
            "pq": MetricValue.ok(pq / n),
            "sq": MetricValue.ok(sq / n),
            "rq": MetricValue.ok(rq / n),
            "n_categories": MetricValue.ok(n),
        }

    def summary(self) -> PanopticSummary:
        """Compute the aggregated metrics."""
        per_category: dict[int, dict[str, MetricValue]] = {}
        for cid, c in self.counts.items():
            denom = c.tp + 0.5 * c.fp + 0.5 * c.fn
            per_category[cid] = {
                "pq": ratio(c.iou_sum, denom, "PQ"),
                "sq": ratio(c.iou_sum, c.tp, "SQ (no true positives)"),
                "rq": ratio(c.tp, denom, "RQ"),
                "tp": MetricValue.ok(c.tp),
                "fp": MetricValue.ok(c.fp),
                "fn": MetricValue.ok(c.fn),
                "precision": ratio(c.tp, c.tp + c.fp, "precision (no predictions)"),
                "recall": ratio(c.tp, c.tp + c.fn, "recall (no ground truth)"),
            }
        tp = sum(c.tp for c in self.counts.values())
        fp = sum(c.fp for c in self.counts.values())
        fn = sum(c.fn for c in self.counts.values())
        precision = ratio(tp, tp + fp, "precision (no predictions)")
        recall = ratio(tp, tp + fn, "recall (no ground truth)")
        detection = {
            "tp": MetricValue.ok(tp),
            "fp": MetricValue.ok(fp),
            "fn": MetricValue.ok(fn),
            "precision": precision,
            "recall": recall,
            "miss_rate": MetricValue.ok(1 - recall.value) if recall.value is not None else recall,
            "false_discovery_rate": MetricValue.ok(1 - precision.value) if precision.value is not None else precision,
        }
        return PanopticSummary(
            overall=self._average(set(self.categories.ids)),
            things=self._average(self.categories.thing_ids),
            stuff=self._average(self.categories.stuff_ids),
            per_category=per_category,
            detection=detection,
            num_images=self.num_images,
        )


__all__ = [
    "IOU_THRESHOLD",
    "CategoryCounts",
    "GtSegmentMatch",
    "ImageMatch",
    "PanopticAccumulator",
    "PanopticSummary",
    "PredSegmentMatch",
    "match_image",
]
