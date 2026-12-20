# Limitations, compatibility and verification status

## Verification status (2026-12-19)

| Item | Status |
|---|---|
| Data contracts, registry, config validation, engine, results (JSON/CSV), HTML report, CLI | implemented, tested (unit + end-to-end on synthetic data) |
| PQ/SQ/RQ matching | implemented, tested (11 hand-built cases + 30 random images cross-checked against `cityscapesscripts`' `pq_compute_single_core`: identical TP/FP/FN/IoU and PQ/SQ/RQ) |
| Calibration, error detection, selective prediction, OOD metrics | implemented, tested (perfect, inverted, random, degenerate and non-finite inputs) |
| Synthetic dataset, toy model | implemented, tested |
| Cityscapes dataset adapter | implemented, tested on a fake directory tree; its ground truth is identical to the output of the official `createPanopticImgs` converter. **Not run on real Cityscapes data** (no data on the development machine). |
| Mask2Former and OneFormer adapters | implemented, experimentally checked on one Cityscapes-style demo image (CPU): encode + decode reproduces the full HF forward pass, class order verified, predictions plausible. Smoke tests in `test_real_models.py` (skipped without cached checkpoints). |
| `native` method | implemented, tested |
| `mc_dropout` method | implemented, tested (variation, seed reproducibility, native model unchanged after cleanup, MHA shielding, strategy errors), experimentally checked on both real models (see below) |
| **Cityscapes reference experiment** | **blocked: dataset not available.** Configs are ready (`cityscapes_smoke.yaml`, `cityscapes_reference.yaml`). |
| CARLA and other extensions | not started |

## Compatibility matrix

Static check (`check-compatibility`) and the result of preparing the method on the loaded model:

| Model | `native` | `mc_dropout` `auto` | `mc_dropout` `insert` | `mc_dropout` `existing` |
|---|---|---|---|---|
| `mask2former` (Swin-S) | supported | supported -> resolves to `insert` (checkpoint has `dropout = 0.0`; 56 `nn.Dropout` inserted in the transformer decoder at p = 0.1) | supported | statically supported, **fails in `prepare` (requires_adaptation)**: the model has no dropout with p > 0; recorded as not executed |
| `oneformer` (Swin-L) | supported | supported -> resolves to `existing` (8 trained dropout layers, p = 0.1, in the query transformer) | supported (61 layers inserted) | supported |
| `toy` | supported | supported -> `insert` | supported | fails in `prepare` (no dropout) |
| black-box adapters (only `predict`) | supported | unsupported (needs a `MaskClassificationAdapter`) | unsupported | unsupported |

The static check cannot know dropout rates without loading weights, so `existing` on a model without dropout is only
detected in `prepare`. The engine records it as `unsupported` with the reason, and the report lists it.

## Experimental check of MC Dropout on the real models

Demo image `shi-labs/oneformer_demo/cityscapes.png` (2048x1024), input short side 512, 10 samples, CPU. Single
image, so this is a plausibility check, not a result:

| Model / strategy | segments | logit std mean / max | pixel prob std mean | pixel argmax flips | segment MI mean / max | native / MC-10 time |
|---|---|---|---|---|---|---|
| Mask2Former / insert p=0.1 | 21 | 1.00 / 4.97 | 0.0008 | 1.7 % | 0.0066 / 0.019 | 14.7 s / 29.3 s |
| OneFormer / existing (trained) | 19 | 0.58 / 4.51 | 0.0001 | 0.5 % | 0.0018 / 0.024 | 31.3 s / 74.2 s |
| OneFormer / insert p=0.1 | 19 | 1.05 / 4.68 | 0.0012 | 4.2 % | 0.0073 / 0.049 | 31.3 s / 78.4 s |

Observations:

* Dropout produces clearly visible variation in the **class logits** of individual queries, but the **pixel class
  distribution** changes very little. A plausible but **not yet verified** explanation: the largest logit variance
  occurs in "no object" / low-score queries, and the mask-weighted sum over many queries averages the variation out. The epistemic part
  (mutual information) is therefore about two orders of magnitude smaller than the total entropy. Whether it still
  *ranks* erroneous segments well can only be answered by the Cityscapes experiment.
* Thanks to feature caching, 10 MC samples cost about 2-2.5x the native latency (only the decoder is repeated).

## Scientific limitations

* **Unit of evaluation.** Uncertainty is evaluated per predicted segment (TP vs. FP from the panoptic matching).
  Missed objects (FN) have no prediction and no score and are not part of calibration, error detection or selective
  prediction. A method can thus look good while missing many objects; always read the uncertainty metrics together
  with recall / PQ.
* **What MC Dropout measures here.** Pixel-wise *class* uncertainty aggregated to segments. It does not measure
  instance identity, existence ("is there an object at all") or mask boundary uncertainty.
* **Heuristic pixel distribution.** The categorical pixel distribution of a mask-classification model is obtained by
  normalizing `sum_q softmax(c_q) * sigmoid(m_q)`. The models were not trained to output this distribution; it is not
  calibrated, and entropies computed on it are relative scores.
* **Inserted dropout is a heuristic.** Mask2Former was trained without dropout. Inserting dropout at test time gives a
  perturbation-based uncertainty, not a principled Bayesian approximation; the dropout rate is a free parameter. For
  OneFormer the trained dropout is used where available.
* **Score definitions differ between methods.** The native confidence is the query score; MC Dropout's confidence is
  a pixel-averaged probability. Compare methods by error detection / calibration on the same target, not by score
  level.
* **Calibration target.** Calibration asks whether "segment is a TP" is predicted with the right probability. It
  depends on the IoU > 0.5 matching rule and is not a pixel-level calibration.
* **Selective prediction** rejects segments; it does not model the behavior of a vehicle or robot.
* **Data protocol.** The Cityscapes protocol uses the public val split divided by city. It is not the official test
  benchmark; numbers are not comparable with leaderboards. 233 evaluation images give limited statistical power;
  report differences with care.
* **Model comparison.** The two checkpoints differ in architecture, backbone size (Swin-S vs. Swin-L), pre-training
  and training schedule. Differences cannot be attributed to the architecture alone.
* **Synthetic data and the toy model** only demonstrate the pipeline. Their numbers have no real-world meaning.

## Technical limitations

* Batch size 1, float32, a single device. No mixed precision, no multi-GPU.
* OneFormer needs the processor metadata from the `shi-labs/oneformer_demo` dataset repository once (online), then
  works offline from the cache.
* The optional reference tests need `cityscapesscripts` (`uv pip install --no-deps cityscapesscripts pyquaternion`);
  it is not part of the lock file because it depends on the obsolete `typing` backport package.
* Peak GPU memory is only reported on CUDA devices.
* The HTML report embeds downsampled visualizations (max width 640 px) to keep the file small.
