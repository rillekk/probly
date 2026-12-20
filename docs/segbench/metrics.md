# Metric definitions

All metrics are computed on the evaluation split only. Every value is a `MetricValue` with a status:
`ok` (a number), `undefined` (mathematically undefined, e.g. AUROC without any error), `not_available` (the method
does not provide the required score) or `unsupported` (the combination was not run). Missing values are never
replaced by zero.

## Segmentation (official panoptic quality)

Matching per image and category (Kirillov et al., *Panoptic Segmentation*, CVPR 2019; implementation identical to
`panopticapi` / `cityscapesscripts`, cross-checked in `tests/probly_segbench/test_panoptic_reference.py`):

* A predicted segment `p` and a ground-truth segment `g` of the same category match if
  `IoU(p, g) = |p ∩ g| / (|p ∪ g| - |p ∩ void|) > 0.5`.
* Unmatched ground truth (not crowd) -> **FN**. Crowd ground truth is never an FN.
* Unmatched prediction -> **ignored** if more than 50 % of its pixels lie on void or on crowd regions of its own
  category, otherwise **FP**.

Per category c: `PQ_c = sum_TP IoU / (TP + FP/2 + FN/2)`, `SQ_c = sum_TP IoU / TP`, `RQ_c = TP / (TP + FP/2 + FN/2)`.
PQ, SQ and RQ are means over the categories with `TP + FP + FN > 0`, reported overall, for things and for stuff.
As in the official code, a category with `TP = 0` contributes `SQ_c = 0` to the mean; the per-category table shows
it as `undefined`.

Detection counts (all categories): precision `TP/(TP+FP)`, recall `TP/(TP+FN)`, miss rate `1 - recall`, false
discovery rate `1 - precision`. The FDR is **not** a false positive rate (there are no true negatives).

## Unit of the uncertainty evaluation

One unit = one predicted segment with status TP or FP (ignored segments are excluded). Target: `correct = 1` for
TP, `0` for FP. Each method provides per segment

* `confidence` in [0, 1]: probability that the segment is correct (used for calibration),
* `uncertainty`: the primary score, higher = more uncertain (used for error detection and selective prediction),
* `components`: further scores (e.g. `mutual_information`), each evaluated separately for error detection.

| Method | `confidence` | `uncertainty` | components |
|---|---|---|---|
| `native` | pixel-weighted mean of the source query scores | `1 - confidence` | `one_minus_confidence`, `mean_pixel_entropy` (entropy of the native pixel class distribution, segment mean) |
| `mc_dropout` | segment mean of `mean_s p_s[segment class]` | `total_entropy` (configurable) | `total_entropy`, `expected_entropy`, `mutual_information` (segment means) |

False negatives have no predicted segment and therefore no score. They are not part of the uncertainty metrics
(see [limitations.md](limitations.md)).

## Calibration

* **Brier score** `mean((confidence - correct)^2)` (computed with `probly.metrics.brier_loss` on the two-class
  form and divided by 2).
* **ECE** with `calibration_bins` equal-width bins over [0, 1]:
  `sum_b (n_b / N) * |mean confidence_b - mean correct_b|`. Implemented here for the binary target (see the
  design decision in [architecture.md](architecture.md)).
* **NLL** binary negative log-likelihood with confidences clipped to `[1e-7, 1 - 1e-7]` (`probly.metrics.log_loss`).
* **Reliability diagram**: fraction correct per bin, mean confidence per bin and the number of segments per bin.

## Error detection

Errors (FP segments) are the **positive** class, the score is the primary `uncertainty`:

* **AUROC** (`probly.metrics.roc_auc_score`): probability that a random error gets a higher uncertainty than a
  random correct segment. 0.5 = random, 1 = perfect, < 0.5 = inverted.
* **AUPRC** (`probly.metrics.average_precision_score`). A random score has an AUPRC equal to the error rate.
* Both are `undefined` if all segments are correct or all are errors.

## Selective prediction

Segments are rejected in order of decreasing uncertainty. Loss per segment: 1 for an error, 0 otherwise.
`probly.evaluation.selective_prediction.selective_prediction` with `selective_bins` bins gives the risk (error rate
of the kept segments) per coverage and the **AURC** (area under the risk-coverage curve, lower is better).

* **Oracle AURC**: AURC when the losses themselves are the scores (best possible ranking).
* **Random AURC**: the error rate at full coverage (expected AURC of a random ranking).
* **Excess AURC** = AURC - oracle AURC: ranking quality independent of the model's error rate.

Rejecting segments does not model what an autonomous system does with a rejected region.

## Robustness / scenarios and OOD

* **Scenarios**: PQ and error AUROC per `metadata.scenario` (Cityscapes: city; synthetic: `clear` / `noisy`).
* **OOD detection** runs only if the dataset sets `metadata.ood_label` (0 = in distribution, 1 = OOD) for the
  evaluation images. Image score: area-weighted mean of the primary segment uncertainty. Metrics:
  `probly.evaluation.ood` AUROC, AUPR and FPR at 95 % TPR, with OOD as the positive class. Cityscapes has no OOD
  labels, so the section reports "not executed".

## Runtime

Per image, batch size 1, float32, after `warmup_runs` warm-up images, with device synchronization:

| Phase | Content |
|---|---|
| `preprocess` | resize, normalize, pad, transfer to the device |
| `encode` | backbone + pixel decoder (once per image, also for MC Dropout) |
| `decode` | transformer decoder and heads; for MC Dropout the native pass plus the S stochastic passes, including the conversion of each pass to pixel class probabilities |
| `postprocess` | panoptic inference |
| `uncertainty` | probly sampling bookkeeping, quantification and aggregation to segments |
| `total` | from the loaded image to the final prediction including uncertainty |

Reported: count, median, mean, std, p95, ratio to the native baseline, model load time, method preparation time,
peak GPU memory. Data loading and evaluation are excluded.
