# probly_segbench roadmap and current status

This is the shared development plan for the team and for coding agents. Keep it current: when you start a work
package, put your name in the **Owner** column; when you finish it, set the status and add the commit or pull request.

Background on why things are built the way they are: [ENTWICKLUNGSPROZESS.md](ENTWICKLUNGSPROZESS.md) (German) and
[architecture.md](architecture.md). How to add components: [extending.md](extending.md).

## Current status (last updated 2026-12-20)

| Area | Status | Evidence |
|---|---|---|
| Data contracts, registry, config validation, engine, CLI | done, tested | `tests/probly_segbench/test_engine.py`, `test_cli.py` |
| Panoptic quality matching | done, tested | identical to `cityscapesscripts.pq_compute_single_core` on 30 random images (`test_panoptic_reference.py`) |
| Uncertainty metrics (calibration, error detection, selective prediction, OOD, runtime) | done, tested | `test_uncertainty.py` |
| Synthetic dataset | done, tested | `test_datasets.py` |
| Cityscapes adapter | done, tested on a fake directory tree only | ground truth identical to the official converter on fake data |
| Toy model adapter | done, tested | `test_models.py` |
| Mask2Former, OneFormer adapters | done, experimentally checked on one real street image (CPU) | `test_real_models.py` (skipped unless checkpoints are cached) |
| Method `native` (baseline) | done, tested | `test_methods.py` |
| Method `mc_dropout` (probly) | done, tested | `test_methods.py`, numbers in [limitations.md](limitations.md) |
| JSON/CSV results, HTML report | done, tested | `test_engine.py` |
| **Cityscapes reference run** | **blocked: the dataset is not available yet** | configs prepared in `src/probly_segbench/configs/` |
| Further probly methods | not started | see work packages below |
| CARLA | not started | |

Open research question from the first real-model check: MC Dropout makes per-query class logits vary strongly
(std up to ~5), but the per-pixel mutual information is about two orders of magnitude smaller than the total entropy.
Whether it still ranks wrong segments well is only answered by the Cityscapes run (WP-1).

## Work packages

Status values: `open`, `in progress`, `done`, `blocked`. Pick packages whose dependencies are `done`.

| ID | Work package | Depends on | Needs GPU / data | Status | Owner |
|---|---|---|---|---|---|
| WP-1 | Cityscapes reference run (smoke, then full) and first analysis | - | GPU, Cityscapes account | blocked (data) | |
| WP-2 | Method `temperature_scaling` (probly calibration) | - | no | open | |
| WP-3 | Method `dropconnect` (probly transformation) | - | no | open | |
| WP-4 | Bootstrap confidence intervals for all run-level metrics | - | no | open | |
| WP-5 | Real OOD evaluation data (e.g. a road-anomaly dataset) | WP-1 | data | open | |
| WP-6 | Deep ensembles from several public checkpoints | WP-1 | GPU | open | |
| WP-7 | Training stage for methods that need fine-tuning (`requires_fine_tuning`) | WP-1 | GPU | open | |
| WP-8 | Fine-tuning methods: evidential, DUQ, SNGP, Laplace, SWAG, BatchEnsemble, ... | WP-7 | GPU | open | |
| WP-9 | CARLA scenarios (weather, night, novel objects) | WP-1 | GPU, CARLA | open | |

### Acceptance criteria per package

**WP-1 Cityscapes run**
* `validate-config` passes for `cityscapes_smoke.yaml` and `cityscapes_reference.yaml` (set `dataset.params.root`).
* Smoke run, then full run (233 evaluation images x 2 models x 2 methods). Keep the result folder, do not commit it.
* Write the main numbers and the answer to the open research question into [limitations.md](limitations.md), and
  update the status table above.

**WP-2 Temperature scaling / WP-3 DropConnect** (follow [extending.md](extending.md), section 3)
* New module in `src/probly_segbench/methods/`, registered in the method registry.
* Uses the probly API only (verify the function names in `src/probly` before using them; see the table in
  [extending.md](extending.md#planned-probly-methods)).
* Temperature scaling fits on the calibration split only (frankfurt for Cityscapes, the calibration split for the
  synthetic data); it must never see evaluation images.
* Tests in `tests/probly_segbench/test_methods.py` with the toy model: compatibility, reproducibility with a fixed
  seed, original model unchanged after `cleanup`.
* Added to `configs/demo.yaml` and `configs/cityscapes_reference.yaml`; demo run completes end to end.
* Docs: method listed in [README.md](README.md) and [metrics.md](metrics.md) if it adds outputs.

**WP-4 Bootstrap intervals**
* Resampling over images (not segments), seeded, number of resamples configurable.
* Intervals stored next to each `MetricValue` in `results.json` and shown in the report; no change to point estimates.

## Rules for working on this project

* Branches: `development` is the integration branch. Create one branch per work package from `development`
  (for example `wp-2-temperature-scaling`) and merge back via pull request. Do not commit directly to `main`.
* Run `uv run prek run --all-files` and `uv run pytest tests/probly_segbench -q` before every commit.
* Never invent probly APIs; check `src/probly` first.
* Never report fabricated or estimated numbers as results. A missing value is a `MetricValue` with status
  `undefined`, `not_available` or `unsupported`, never `0.0`.
* Do not automate the Cityscapes download (it needs a personal account).
* Do not commit datasets, checkpoints, or result folders.
* Code, docstrings, and docs in this folder are in English (Google-style docstrings, American English).
