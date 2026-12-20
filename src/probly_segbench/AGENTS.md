# AGENTS.md for probly_segbench

Instructions for coding agents working in `src/probly_segbench/` (the uncertainty-aware panoptic segmentation
benchmark). The repository-wide rules in the root `AGENTS.md` apply as well.

## Read first

1. `docs/segbench/ROADMAP.md`: current status, open work packages, who works on what, and the team rules.
2. `docs/segbench/architecture.md`: components, data contracts at every interface, and error cases.
3. `docs/segbench/extending.md`: how to add a dataset, model adapter, or method.
4. `docs/segbench/limitations.md`: what is verified and what is not, and the compatibility matrix.
5. `docs/segbench/ENTWICKLUNGSPROZESS.md` (German): design decisions and their reasons.
6. `Claude Code SEP.txt` in the repository root (German): the original project specification with the full
   requirements. Consult it when a work package needs details the roadmap does not give.

Before starting a work package, check its status and owner in the roadmap. When you start one, enter the owner there.
When you finish one, update the status table and the package's status.

## Commands

```bash
uv sync                                                    # installs the "segbench" dependency group via "dev"
uv run pytest tests/probly_segbench -q                     # all benchmark tests
SEGBENCH_SKIP_REAL_MODELS=1 uv run pytest tests/probly_segbench -q   # skip tests with real checkpoints
uv run python -m probly_segbench run --output <dir>        # demo run (synthetic data, CPU, about 20 s)
uv run python -m probly_segbench validate-config --config <yaml>
uv run python -m probly_segbench check-compatibility --config <yaml>
uv run prek run --all-files                                # required before committing
```

The two tests in `test_panoptic_reference.py` and `test_datasets.py` that compare against `cityscapesscripts` are
skipped when it is not installed. It is not in the lock file because it pulls in the obsolete `typing` backport;
install it locally with `uv pip install --no-deps cityscapesscripts pyquaternion`.

## Invariants (do not break)

* The engine has no model- or method-specific branches. New behavior goes into adapters or methods, selected by
  capabilities, not by model names.
* Panoptic matching must stay identical to the official `panopticapi` / `cityscapesscripts` logic.
  `test_panoptic_reference.py` guards this.
* Missing values are `MetricValue`s with a status (`undefined`, `not_available`, `unsupported`), never `0.0`.
* Methods must not modify the original model; work on copies (`adapter.replaced_module`) and restore it in `cleanup`.
* All randomness goes through the per-image seed passed to `predict`.
* Calibration methods fit on the calibration split only. The split is by city, and the config validation checks
  for leakage.
* `mc_dropout` evaluates the mask of the deterministic pass, so PQ equals the baseline. Methods that change the mask
  must declare it in `describe()["evaluated_mask"]`.
* Result folders are never overwritten.

## Known pitfalls

* Applying `probly.transformation.dropout` to modules that contain `nn.MultiheadAttention` breaks them, because
  PyTorch reads `out_proj.weight` directly. Use `probly_dropout_shielded` from `methods/mc_dropout.py`.
* probly flattens nested `nn.Sequential` modules during transformation.
* The Mask2Former checkpoint was trained without dropout (p = 0.0), so `existing` dropout fails there; `auto` picks
  `insert`. OneFormer has trained dropout and uses `existing`.
* OneFormer class order: use the checkpoint config `id2label`, not the metadata JSON in the demo repository.
* Do not name a module `types.py` in this package; it shadows the standard library module.
