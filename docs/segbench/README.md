# probly_segbench: uncertainty-aware panoptic segmentation benchmark

`probly_segbench` is a modular benchmark framework, built on top of [probly](../../README.md), that evaluates
**uncertainty quantification methods for panoptic segmentation** in an autonomous driving / robotics setting.

It answers questions like: *Does MC Dropout on Mask2Former detect wrong segments better than the model's own
confidence? How well calibrated are segment confidences? What does the extra uncertainty cost in runtime?*

| Document | Content |
|---|---|
| this README | goal, installation, quick start, configuration, interpretation |
| [architecture.md](architecture.md) | components, data flow, interfaces with types and shapes, design decisions |
| [metrics.md](metrics.md) | exact definitions of all metrics |
| [extending.md](extending.md) | adding your own dataset, model adapter and uncertainty method |
| [limitations.md](limitations.md) | known limitations, compatibility matrix, current verification status |
| [ENTWICKLUNGSPROZESS.md](ENTWICKLUNGSPROZESS.md) | development log in German: decisions and concepts |

## Scope

* **Task:** panoptic segmentation (stuff + countable thing instances) of street scenes.
* **Primary dataset:** Cityscapes (19 evaluation classes, 8 of them "things"). A deterministic **synthetic**
  dataset is included for tests and demos.
* **Models:** Mask2Former (`facebook/mask2former-swin-small-cityscapes-panoptic`) and OneFormer
  (`shi-labs/oneformer_cityscapes_swin_large`) through Hugging Face `transformers`, plus a tiny closed-form `toy`
  model for tests.
* **Uncertainty methods:** `native` (the model's own segment confidence, baseline) and `mc_dropout` (Monte Carlo
  Dropout via probly). The method interface is designed so that all probly methods can be added (see
  [extending.md](extending.md)).
* **Evaluation:** PQ/SQ/RQ with the official matching rules; calibration (Brier, ECE, NLL, reliability diagrams);
  error detection (AUROC, AUPRC); selective prediction (risk-coverage, AURC); scenario breakdown; optional OOD
  detection; runtime per phase.
* **Output:** `results.json`, CSV tables and a self-contained HTML report.

## Installation

Requirements: Python 3.13+, PyTorch, `transformers`, PyYAML, matplotlib, Pillow.
From the repository root:

```bash
uv sync --group segbench        # or: uv sync  (the dev group includes segbench)
```

* Model checkpoints are downloaded from the Hugging Face Hub on first use (Mask2Former-small about 0.5 GB,
  OneFormer Swin-L about 2.6 GB including both weight formats) and cached in `~/.cache/huggingface`.
* **Cityscapes is not downloaded automatically.** It requires a free account at
  <https://www.cityscapes-dataset.com/>. Download `leftImg8bit_trainvaltest.zip` and `gtFine_trainvaltest.zip`
  and unpack both into one directory:

  ```text
  <root>/leftImg8bit/val/<city>/<city>_<seq>_<frame>_leftImg8bit.png
  <root>/gtFine/val/<city>/<city>_<seq>_<frame>_gtFine_instanceIds.png
  ```

  Optionally create the official panoptic ground truth (`annotation_format: official_panoptic`) with
  `python -m cityscapesscripts.preparation.createPanopticImgs --dataset-folder <root>/gtFine --output-folder <root>/gtFine --use-train-id`.
  Both ground-truth paths produce identical annotations (this is tested).
* A CUDA GPU is strongly recommended for real models at full resolution. On a CPU, Mask2Former-small needs about
  9 s and OneFormer-large about 19 s per image even at a reduced input size (short side 384).

## Quick start (synthetic data, CPU, about 20 s)

```bash
uv run python -m probly_segbench run --output results/demo
```

Without `--config` the packaged [demo config](../../src/probly_segbench/configs/demo.yaml) is used: synthetic data,
the `toy` model, `native` and `mc_dropout`. Open `results/demo/report.html` in a browser. The numbers demonstrate
the pipeline only; they have no real-world meaning.

## Command line

All commands are run with `uv run python -m probly_segbench <command>`.

| Command | What it does |
|---|---|
| `list-models` / `list-methods` / `list-datasets` | Print the registered component names. |
| `validate-config --config C` | Check the config **without running inference**: unknown keys, types, unknown components, invalid method parameters, compatibility, dataset availability, split leakage. Exit code 1 if invalid. |
| `check-compatibility --config C` | Print the static model x method matrix (`supported`, `requires_adaptation`, `requires_fine_tuning`, `unsupported`, with reasons). |
| `run --config C [--output DIR] [--max-images N]` | Validate, run all combinations, write results (and the report if `report.html: true`). Never overwrites an existing result directory. `--max-images` overrides `dataset.max_images` for quick smoke runs. |
| `generate-report --results DIR [--output FILE]` | Rebuild `report.html` from saved results without re-running inference. |

`--plugin my_package.my_module` (before the command, repeatable) imports a module that registers custom components.

## Python API

```python
from probly_segbench import Benchmark, BenchmarkResult

benchmark = Benchmark.from_config("src/probly_segbench/configs/demo.yaml")  # or a dict
report = benchmark.validate()  # ValidationReport(errors, warnings, compatibility)
assert report.ok, report.errors
result = benchmark.run()  # BenchmarkResult (in memory)
result.save("results/my_run")  # results.json, config.yaml, CSVs, visuals/data.npz
result.to_html("results/my_run/report.html")

again = BenchmarkResult.load("results/my_run")
native = again.get_run("toy", "native")
print(native.headline()["pq"])  # MetricValue(value=..., status='ok')
```

`benchmark.run_and_save(output_dir)` does run + save + report in one step (this is what the CLI uses).

## Full example: the Cityscapes reference experiment

1. Download Cityscapes (see above) and set `dataset.params.root` in
   [`cityscapes_reference.yaml`](../../src/probly_segbench/configs/cityscapes_reference.yaml).
2. Validate (checks that the files exist, that the splits do not leak, that the models and methods fit together):
   ```bash
   uv run python -m probly_segbench validate-config --config src/probly_segbench/configs/cityscapes_reference.yaml
   ```
3. Smoke test with 3 images at reduced resolution
   ([`cityscapes_smoke.yaml`](../../src/probly_segbench/configs/cityscapes_smoke.yaml)), then the full run:
   ```bash
   uv run python -m probly_segbench run --config src/probly_segbench/configs/cityscapes_smoke.yaml
   uv run python -m probly_segbench run --config src/probly_segbench/configs/cityscapes_reference.yaml
   ```

The local protocol uses the official **val** split, divided by city: `frankfurt` (267 images) for calibration and
`lindau` + `munster` (233 images) for evaluation. The released checkpoints were trained on the **train** split, so
there is no train/test leakage, and the calibration and evaluation cities share no recording sequence (this is checked).
The results are **not** comparable to the official test leaderboard.

## Configuration

```yaml
benchmark:            # global settings
  name: demo          # used in the output directory name and the report
  seed: 0             # per-image seeds are derived from (seed, model, method, sample id)
  device: auto        # auto | cpu | cuda | cuda:N; default for all models
  output_dir: results # base directory when no --output is given
  overwrite: false    # refuse to write into an existing result directory

dataset:
  name: synthetic     # registered dataset name (synthetic | cityscapes | custom)
  params: {}          # passed to the dataset constructor
  evaluation_split: evaluation
  calibration_split: null   # only used by methods that need calibration data
  max_images: null          # limit evaluation images (null = all)
  calibration_max_images: null

models:               # every model is combined with every method
  - name: mask2former
    label: m2f_small  # optional display name (default: name); must be unique
    params: {checkpoint: ..., device: cuda, input_short_side: 1024, max_long_side: 2048,
             object_mask_threshold: 0.8, overlap_threshold: 0.8, class_name_map: {}}

methods:
  - name: native
    params: {pixel_entropy: true}
  - name: mc_dropout
    params: {num_samples: 20, dropout_rate: null, strategy: auto, target_modules: null,
             primary_score: total_entropy}

evaluation: {calibration_bins: 15, selective_bins: 50, warmup_runs: 1}
report: {html: true, csv: true, num_visualizations: 3, limitations: []}
```

Unknown keys are rejected (typos do not silently fall back to defaults). Validation collects **all** problems
before raising. Method parameters are validated by constructing the method, so wrong values are reported before
any model is loaded.

**MC Dropout parameters:**

| Parameter | Meaning |
|---|---|
| `num_samples` | Number of stochastic decoder passes (>= 2). |
| `strategy` | `insert`: add `nn.Dropout(p)` with `probly.transformation.dropout`; `existing`: use the model's trained dropout layers; `auto`: `existing` if the target modules contain dropout with p > 0, otherwise `insert`. |
| `dropout_rate` | p for `insert` (default 0.1). Not allowed with `existing`. |
| `target_modules` | Dotted submodule paths that become stochastic (default: the adapter's transformer decoder). Must lie inside the adapter's cached-feature head. |
| `primary_score` | Segment uncertainty used for the headline metrics: `total_entropy`, `expected_entropy` or `mutual_information`. |

## Output files

| File | Content |
|---|---|
| `results.json` | Everything: config, environment (versions, hardware, git commit), dataset ids, per run: status, compatibility, model/method descriptions, panoptic, uncertainty, scenario, OOD, runtime, diagnostics, warnings, per-image and per-segment rows. Missing values are `null` with a `status` and a `reason`. |
| `config.yaml` | The resolved configuration. |
| `summary.csv` | One row per model x method with the headline metrics. |
| `classes.csv` | PQ/SQ/RQ/TP/FP/FN per category and run. |
| `images.csv` | Per image and run: PQ counts, segment counts, image uncertainty, latency. |
| `segments.csv` | Per predicted segment: category, area, match status, IoU, confidence, uncertainty components. |
| `runtime.csv` | Per phase and run: median, mean, std, p95. |
| `visuals/data.npz` | Downsampled images, ground truth, predictions and uncertainty maps for the report. |
| `report.html` | Self-contained report (11 sections, figures embedded). |

## Interpreting the results

* **PQ/SQ/RQ** measure segmentation quality. Methods that keep the native mask (`native`, `mc_dropout`) have
  **identical PQ by construction**; they differ only in their uncertainty scores.
* **Error AUROC/AUPRC** answer: *does a higher uncertainty mark wrong segments?* A segment counts as an error if the
  official matching gives it no ground-truth partner (false positive). 0.5 AUROC means "no better than random".
  The AUPRC of a random score equals the error rate, so compare AUPRC against the error rate shown next to it.
* **Brier/ECE/NLL** measure calibration of the segment *confidence* as a probability of "this segment is correct".
  Uncertainty scores that are not probabilities (entropies) are not calibrated against anything; the report says so.
* **AURC** (lower is better) depends on the model's error rate. **Excess AURC** = AURC - oracle AURC isolates how
  well the ranking orders errors before correct segments. Compare methods on the same model.
* **Diagnostics** (MC Dropout): `class_logit_std_*`, `pixel_prob_std_mean` and `variation_detected` show whether
  the stochastic passes actually differed. A method whose samples do not vary produces meaningless epistemic
  uncertainty; the engine warns in that case.
* No method is labeled "better" automatically. The report shows absolute values, deltas to the native baseline and
  the preferred direction of each metric.

## Extending

See [extending.md](extending.md) for minimal, tested examples of a custom dataset, model adapter and uncertainty
method. Components register under a name and are then usable from YAML and the CLI.

## Known limitations

See [limitations.md](limitations.md). In short: uncertainty is evaluated per predicted segment (missed objects carry
no score), the pixel class distribution derived from mask-classification models is a heuristic, MC Dropout with
inserted dropout on a model not trained with dropout is not a calibrated Bayesian approximation, and the Cityscapes
experiment has not been run yet (no data on the development machine).
