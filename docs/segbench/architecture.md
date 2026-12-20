# Architecture

## Components

```text
src/probly_segbench/
  structures.py        data contracts: categories, samples, ground truth, predictions
  values.py            MetricValue: value + status (ok | undefined | not_available | unsupported) + reason
  registry.py          name -> class registries (lazy import paths) and register_* decorators
  config.py            YAML/dict configuration, structural validation
  engine.py            Benchmark: validation, orchestration, result assembly, saving
  results.py           RunResult / BenchmarkResult, JSON + CSV serialization
  runtime.py           phase timers with device synchronization
  cli.py, __main__.py  command line
  datasets/            base.py (interface, leakage check), synthetic.py, cityscapes.py
  models/              base.py (adapter interface), mask_classification.py (shared Mask2Former-style logic),
                       mask2former.py, oneformer.py, toy.py
  methods/             base.py (method interface), native.py, mc_dropout.py
  evaluation/          panoptic.py (PQ matching), uncertainty.py (calibration, error detection, selective, OOD)
  reporting/           html.py (report), plots.py (matplotlib figures as base64 PNG)
  configs/             demo.yaml, cityscapes_reference.yaml, cityscapes_smoke.yaml
```

## Dependencies between components

```mermaid
flowchart LR
  CLI[cli] --> Engine
  API[Python API] --> Engine
  Engine[engine.Benchmark] --> Config[config]
  Engine --> Registry[registry]
  Registry -.lazy import.-> Datasets[datasets/*]
  Registry -.lazy import.-> Models[models/*]
  Registry -.lazy import.-> Methods[methods/*]
  Methods --> Models
  Methods --> Probly[(probly: transformation, representer, quantification)]
  Engine --> EvalP[evaluation.panoptic]
  Engine --> EvalU[evaluation.uncertainty]
  EvalU --> ProblyM[(probly: metrics, selective_prediction)]
  Engine --> Results[results]
  Results --> Report[reporting.html]
  Report --> Plots[reporting.plots]
  Datasets --> Structures[structures]
  Models --> Structures
  EvalP --> Structures
```

Rules that keep the framework modular:

* The **engine contains no model-, dataset- or method-specific branches.** It only calls the interfaces below and
  looks components up by name.
* **Methods depend on model capabilities, not on model classes.** MC Dropout needs a `MaskClassificationAdapter`
  (feature caching and a named stochastic head), not "Mask2Former".
* **Evaluation only sees the unified prediction format.** It does not know which model or method produced it.
* The **report only reads stored results**, so it can be regenerated without re-running inference.
* Heavy dependencies (`torch`, `transformers`) are imported lazily; listing components and validating a config
  structurally does not import them.

## Data flow for one model x method combination

```mermaid
sequenceDiagram
  participant E as Engine
  participant D as Dataset
  participant M as Method
  participant A as ModelAdapter
  participant P as probly
  participant V as Evaluation
  E->>A: build(params), bind_categories(dataset.categories), load()
  E->>M: check_compatibility(A), prepare(A, calibration samples?)
  M->>P: dropout(decoder) (MC Dropout, insert strategy)
  loop every evaluation image
    E->>D: load(sample_id) -> DatasetSample
    E->>M: predict(A, image, seed)
    M->>A: preprocess / encode / decode / postprocess
    M->>P: Sampler(...).represent -> quantification (MC Dropout)
    M-->>E: PanopticPrediction
    E->>V: match_image(gt, prediction) -> TP/FP/FN, IoU per segment
  end
  E->>V: PQ summary; calibration, error detection, selective prediction, OOD
  E->>M: cleanup(A)
  E->>A: unload()
```

Seeds: every image gets `derive_seed(benchmark.seed, sample_id)` (SHA-256), so results do not depend on the order
in which models, methods or images are processed, and all methods see the same seed for the same image.

## Interfaces at the important hand-overs

Conventions everywhere: images are `uint8` RGB `(H, W, 3)`; segment maps are `int32` `(H, W)` with `0` =
void/unassigned; category ids are **benchmark category ids** (for Cityscapes the `trainId` 0..18); higher
uncertainty means more uncertain; `None` means "not available", never zero.

### Dataset -> engine: `SegmentationDataset`

| Member | Input | Output | Errors |
|---|---|---|---|
| `categories` | - | `CategorySet` of `CategoryInfo(id, name, is_thing, color)` | - |
| `split_names()` | - | `list[str]` | - |
| `sample_ids(split)` | split name | sorted `list[str]` | `DatasetError` for unknown split, missing files |
| `load(sample_id)` | id | `DatasetSample(sample_id, image (H,W,3) uint8, ground_truth, metadata)` | `DatasetError` for unknown id, unknown label ids |
| `sequence_id(sample_id)` | id | recording sequence or `None` (used for the leakage check) | - |
| `validate()` | - | list of problems (empty = ok) | - |

`ground_truth` is a `PanopticAnnotation(segment_map (H,W) int32, segments: list[SegmentInfo])` with
`SegmentInfo(segment_id, category_id, is_thing, area, is_crowd)`. Crowd regions are separate segments marked
`is_crowd=True`. `metadata` is `SampleMetadata(split, sequence_id, scenario, environment, ood_label, source)`.

`check_disjoint_splits(dataset, splits)` raises if two splits share a sample id or a sequence id.

**Cityscapes specifics.** `instanceIds` PNG values are converted exactly like the official
`createPanopticImgs`: values `< 1000` are label ids (stuff, or a thing without instance id, which becomes crowd);
values `>= 1000` are `label_id * 1000 + instance`. Labels with `ignoreInEval` become void. The four id spaces are
kept apart: label id (raw annotation) -> trainId (benchmark category) -> model class index (mapped by class name in
`bind_categories`) -> segment id (arbitrary per image).

### Model -> adapter -> engine: `SegmentationModelAdapter`

| Member | Input | Output | Notes / errors |
|---|---|---|---|
| `capabilities` | - | `ModelCapabilities(architecture, backend, exposes_module, feature_caching, stochastic_head, native_confidence)` | used by static compatibility checks |
| `bind_categories(categories)` | `CategorySet` | list of warnings | maps model classes to benchmark categories **by name** (or `class_name_map`); `ModelError` if a model class has no benchmark category |
| `load()` / `unload()` | - | - | `ModelError` if the checkpoint cannot be loaded |
| `predict(image)` | `(H,W,3) uint8` | `PanopticPrediction` at the original resolution | `ModelError` if not loaded |

`MaskClassificationAdapter` (Mask2Former, OneFormer, toy) splits `predict` into phases that methods can reuse:

| Phase | Input | Output |
|---|---|---|
| `preprocess(image)` | `(H,W,3) uint8` | `PreparedInput(tensors={"pixel_values": (1,3,Hp,Wp) float32, ...}, original_size, resized_size, padded_size)`; resize to `input_short_side` (capped by `max_long_side`), normalize with the checkpoint's mean/std, pad to a multiple of 32 |
| `encode(prepared)` | `PreparedInput` | opaque features (backbone + pixel decoder; OneFormer also the task token) |
| `decode(features, prepared)` | features | `QueryOutputs(class_logits (Q, K+1), mask_logits (Q, Hp/4, Wp/4))`, last column = "no object" |
| `postprocess(outputs, prepared)` | `QueryOutputs` | `PanopticInference(prediction, query_scores (Q,), segment_pixels_per_query)` |

`postprocess` implements the original Mask2Former panoptic inference: keep queries whose class is not "no object"
and whose score exceeds `object_mask_threshold` (0.8); assign pixels by `argmax_q score_q * sigmoid(mask_q)`; drop
segments that keep less than `overlap_threshold` (0.8) of their own mask; fuse queries of the same stuff class.
The **segment confidence** is the pixel-weighted mean of the scores of its source queries (for things a single
query, so it equals the query score).

`semantic_probabilities(outputs, prepared, K)` returns a per-pixel class distribution `(h, w, K)` at decoder
resolution: `p_k(x) ∝ sum_q softmax(c_q)[k] * sigmoid(m_q(x))`, normalized over the K real classes. This is the
common space in which MC samples are compared.

### Adapter -> probly -> prediction: `UncertaintyMethod`

| Member | Input | Output | Notes |
|---|---|---|---|
| `check_compatibility(adapter)` | adapter (not loaded) | `Compatibility(status, reasons)` | status in `supported`, `requires_adaptation`, `requires_fine_tuning`, `unsupported` |
| `prepare(adapter, calibration_samples)` | loaded adapter, calibration samples if `requires_calibration_data` | JSON-serializable info dict | one-time work (model transformation, fitting); `MethodError` if not applicable |
| `predict(adapter, image, seed)` | `(H,W,3) uint8`, seed | `PanopticPrediction` | segment `confidence`, `uncertainty` and `components`, optional `pixel_uncertainty` maps |
| `cleanup(adapter)` | adapter | - | must restore the native model |
| `describe()` | - | dict | score definitions, probly functions used (shown in the report) |

**MC Dropout data path** (shapes for one image, S samples, Q queries, K classes):

1. Native pass -> reference `PanopticPrediction` (this mask is evaluated) and cached `encode` features.
2. `probly.transformation.dropout(decoder, p)` (once, in `prepare`) -> stochastic copy of the decoder; native
   module untouched. `nn.MultiheadAttention` is shielded because it reads `out_proj.weight` directly.
3. `probly.representer.Sampler(stochastic_head, num_samples=S)` -> S decoder passes on the cached features ->
   S x `semantic_probabilities` -> probly `TorchSample` of `TorchCategoricalDistribution` with
   `probabilities` `(S, h, w, K)`.
4. `probly.quantification` -> total entropy, expected entropy, mutual information, each `(h, w)`.
5. Upsample to `(H, W)`, average over each reference segment -> `PredictedSegment.components`;
   `uncertainty = components[primary_score]`; `confidence` = segment mean of `mean_s p_s[segment class]`.

### Prediction -> matching: `evaluation.panoptic`

`match_image(gt, prediction, categories) -> ImageMatch` reproduces `panopticapi.pq_compute_single_core`
(cross-checked against the official code in the tests): IoU > 0.5 with void pixels removed from the union; one
match per segment (guaranteed by IoU > 0.5); an unmatched prediction is ignored if more than 50 % of its pixels lie
on void or on a crowd region of its own category, otherwise it is a false positive; crowd ground truth is never a
false negative. Every predicted
segment gets a status `tp | fp | ignored` and its IoU; every ground-truth segment `tp | fn | crowd`.

`PanopticAccumulator.add(match)` accumulates per-category TP/FP/FN/IoU; `summary()` returns PQ/SQ/RQ overall,
for things and for stuff (mean over categories with TP+FP+FN > 0), per category, and detection counts.

### Matching -> uncertainty evaluation: `evaluation.uncertainty`

Input: `SegmentScores(correct (N,) {0,1}, confidence (N,) or None, uncertainty (N,) or None, components {name: (N,)})`
for all non-ignored predicted segments of the run (`correct = status == "tp"`). Non-finite scores are removed with
a warning. Output: nested dicts of `MetricValue`; undefined cases (e.g. no errors at all) are reported as
`undefined` with a reason instead of a number. Definitions: [metrics.md](metrics.md).

### Evaluation -> results -> report

`RunResult` holds everything of one combination; `BenchmarkResult` holds all runs plus config, environment,
dataset ids and limitations. `jsonify` converts `MetricValue` to `{"value", "status", "reason"}` and non-finite
floats to `null`. The HTML report is generated from these structures only.

## Error handling

* Configuration errors are collected and raised together before any model is loaded (`ConfigError`).
* A combination that is statically `unsupported` or `requires_*` is **recorded** with status and reason, not
  silently dropped, and appears in the report.
* A combination that fails at runtime is recorded as `failed` with the exception text (`run(raise_errors=True)`
  re-raises instead).
* Result directories are never overwritten.

## Design decisions

| Decision | Reason |
|---|---|
| Uncertainty is evaluated **per predicted segment** (TP vs. FP) | Panoptic outputs are segments; the official matching defines correctness unambiguously. Pixel-level metrics would reward the large stuff regions. |
| MC Dropout keeps the **native mask** and only adds uncertainty | Query identities and segment ids are not stable across dropout passes; averaging them is undefined. Keeping the mask also isolates the effect of the uncertainty score from segmentation quality. |
| Samples are compared in a **pixel class distribution** space | Gives a well-defined categorical distribution per pixel, which probly's quantification functions expect. The normalization is a documented heuristic. |
| **Encode/decode split** with feature caching | Dropout is applied in the transformer decoder only; re-running the backbone S times would multiply runtime for no change. Verified to reproduce the full HF forward pass exactly. |
| `strategy=auto` for dropout | Mask2Former's checkpoint was trained without dropout (`dropout=0.0`), OneFormer's query transformer with `p=0.1`. Using trained dropout where it exists is the more faithful MC Dropout. |
| Own **binary ECE** instead of `probly.metrics.expected_calibration_error` | The probly ECE bins the max class probability, which for the binary target "segment correct" would bin `max(p, 1-p)` and mix over- and under-confidence. Brier, NLL, AUROC, AUPRC and AURC use probly. |
| `MetricValue` with status | Distinguishes 0.0 from "undefined" and "not available" end to end (JSON, CSV, report). |
| Registry with **lazy import paths** | Listing and validating does not import torch/transformers; custom components plug in with a decorator. |
| Cityscapes split **by city** inside val | Released checkpoints were trained on train; the test labels are not public. Splitting by city prevents leakage through recording sequences. |
