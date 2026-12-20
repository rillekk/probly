"""Benchmark engine: validates a configuration, executes all model/method combinations and collects results.

The engine is model and method agnostic: components are created through :mod:`probly_segbench.registry` and only
used through their interfaces. Models are loaded one after another (never simultaneously) and each method is
prepared, executed and cleaned up on the loaded model before the next method runs, so every method sees the
unmodified native model.

Execution order per model: create adapter -> map classes -> load weights -> for each method: compatibility check ->
``prepare`` (e.g. probly transformation, calibration) -> warm-up -> ``predict`` on every evaluation image ->
panoptic matching -> segment table -> ``cleanup`` -> metrics. Evaluation, storage and reporting are separate modules.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
import gc
import hashlib
import importlib.metadata
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
from typing import TYPE_CHECKING, Any

import numpy as np

from probly_segbench.config import BenchmarkConfig, ConfigError
from probly_segbench.datasets.base import DatasetError, SegmentationDataset, check_disjoint_splits
from probly_segbench.evaluation.panoptic import PanopticAccumulator, match_image
from probly_segbench.evaluation.uncertainty import (
    SegmentScores,
    evaluate_error_detection,
    evaluate_ood_detection,
    evaluate_uncertainty,
)
from probly_segbench.methods.base import MethodError, UncertaintyMethod
from probly_segbench.models.base import ModelError, SegmentationModelAdapter
from probly_segbench.registry import DATASETS, METHODS, MODELS, RegistryError
from probly_segbench.results import BenchmarkResult, RunResult, jsonify
from probly_segbench.runtime import summarize_durations, timed

if TYPE_CHECKING:
    from collections.abc import Callable

    from probly_segbench.structures import DatasetSample, PanopticPrediction

VISUAL_MAX_WIDTH = 640


@dataclass
class ValidationReport:
    """Outcome of :meth:`Benchmark.validate`.

    Attributes:
        errors: Problems that prevent running the benchmark.
        warnings: Problems that do not prevent running.
        compatibility: Static compatibility of every model/method combination.
    """

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    compatibility: list[dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Whether no errors were found."""
        return not self.errors


def derive_seed(seed: int, sample_id: str) -> int:
    """Stable per-sample seed derived from the benchmark seed and the sample id."""
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


class Benchmark:
    """Configured benchmark.

    Example::

        from probly_segbench import Benchmark

        benchmark = Benchmark.from_config("config.yaml")
        result = benchmark.run()
        result.save("results/my_run")
        result.to_html("results/my_run/report.html")

    Args:
        config: The configuration.
    """

    def __init__(self, config: BenchmarkConfig) -> None:
        """Store the configuration."""
        self.config = config

    @classmethod
    def from_config(cls, config: str | Path | dict[str, Any] | BenchmarkConfig) -> Benchmark:
        """Create a benchmark from a YAML path, a dictionary or a :class:`BenchmarkConfig`."""
        if isinstance(config, BenchmarkConfig):
            return cls(config)
        if isinstance(config, dict):
            return cls(BenchmarkConfig.from_dict(config))
        return cls(BenchmarkConfig.from_yaml(config))

    # ------------------------------------------------------------------ construction helpers

    def build_dataset(self) -> SegmentationDataset:
        """Instantiate the dataset adapter."""
        return DATASETS.create(self.config.dataset.name, **self.config.dataset.params)

    def build_model(self, index: int) -> SegmentationModelAdapter:
        """Instantiate the adapter of ``models[index]`` (no weights are loaded)."""
        entry = self.config.models[index]
        params = dict(entry.params)
        params.setdefault("device", self.config.benchmark.device)
        return MODELS.create(entry.name, **params)

    def build_method(self, index: int) -> UncertaintyMethod:
        """Instantiate ``methods[index]``."""
        entry = self.config.methods[index]
        return METHODS.create(entry.name, **entry.params)

    # ------------------------------------------------------------------ validation

    def validate(self, check_data: bool = True, check_models: bool = True) -> ValidationReport:  # noqa: C901, PLR0912 - flat list of independent checks that collects every problem
        """Check the configuration before any inference.

        Detects unknown components, invalid parameters, missing data, missing checkpoints / class mapping
        problems, overlapping splits, missing calibration splits and incompatible model/method combinations.

        Args:
            check_data: Access the dataset files.
            check_models: Read model configs (may download small config files) and map classes.

        Returns:
            The validation report.
        """
        report = ValidationReport(errors=self.config.structural_problems())
        cfg = self.config
        dataset = None
        try:
            dataset = self.build_dataset()
        except (RegistryError, DatasetError, TypeError, ValueError) as error:
            report.errors.append(f"Dataset: {error}")
        methods: list[UncertaintyMethod | None] = []
        for i, entry in enumerate(cfg.methods):
            try:
                methods.append(self.build_method(i))
            except (RegistryError, MethodError, TypeError, ValueError) as error:
                report.errors.append(f"Method {entry.display!r}: {error}")
                methods.append(None)
        needs_calibration = any(m is not None and m.requires_calibration_data for m in methods)
        if needs_calibration and cfg.dataset.calibration_split is None:
            report.errors.append("A method requires calibration data but dataset.calibration_split is not set.")

        if dataset is not None and check_data:
            for split in [cfg.dataset.evaluation_split] + (
                [cfg.dataset.calibration_split] if needs_calibration else []
            ):
                if split is None:
                    continue
                try:
                    if not dataset.sample_ids(split):
                        report.errors.append(f"Split {split!r} is empty.")
                except DatasetError as error:
                    report.errors.append(f"Dataset: {error}")
            if cfg.dataset.calibration_split is not None:
                try:
                    check_disjoint_splits(dataset, [cfg.dataset.calibration_split, cfg.dataset.evaluation_split])
                except DatasetError as error:
                    report.errors.append(f"Dataset: {error}")

        for i, entry in enumerate(cfg.models):
            try:
                adapter = self.build_model(i)
            except (RegistryError, ModelError, TypeError, ValueError) as error:
                report.errors.append(f"Model {entry.display!r}: {error}")
                continue
            if check_models and dataset is not None:
                try:
                    report.warnings += adapter.bind_categories(dataset.categories)
                except (ModelError, OSError) as error:
                    report.errors.append(f"Model {entry.display!r}: {error}")
            for method, method_entry in zip(methods, cfg.methods, strict=True):
                if method is None:
                    continue
                compat = method.check_compatibility(adapter)
                report.compatibility.append(
                    {
                        "model": entry.display,
                        "method": method_entry.display,
                        "status": compat.status,
                        "reasons": list(compat.reasons),
                    }
                )
                if not compat.runnable:
                    report.warnings.append(
                        f"{entry.display} + {method_entry.display}: {compat.status} ({'; '.join(compat.reasons)}); "
                        "the combination will be reported as unsupported."
                    )
        return report

    # ------------------------------------------------------------------ execution

    def run(self, raise_errors: bool = False, log: Callable[[str], None] | None = None) -> BenchmarkResult:  # noqa: C901, PLR0912, PLR0915 - top-level orchestration loop over models and methods
        """Execute all model/method combinations.

        Args:
            raise_errors: Re-raise exceptions of individual runs instead of recording them as ``failed``.
            log: Optional progress callback receiving one line of text.

        Returns:
            The benchmark result (not yet saved).

        Raises:
            ConfigError: If validation finds errors.
        """
        log = log or (lambda _: None)
        report = self.validate()
        if not report.ok:
            raise ConfigError("Benchmark configuration is invalid:\n- " + "\n- ".join(report.errors))
        cfg = self.config
        dataset = self.build_dataset()
        eval_ids = dataset.sample_ids(cfg.dataset.evaluation_split)
        if cfg.dataset.max_images is not None:
            eval_ids = eval_ids[: cfg.dataset.max_images]
        visual_ids = eval_ids[: cfg.report.num_visualizations]
        warnings = list(report.warnings)
        runs: list[RunResult] = []
        visual_data: dict[str, np.ndarray] = {}
        compat_lookup = {(c["model"], c["method"]): c for c in report.compatibility}

        for model_index, model_entry in enumerate(cfg.models):
            adapter = self.build_model(model_index)
            adapter.bind_categories(dataset.categories)
            methods = [(self.build_method(i), entry) for i, entry in enumerate(cfg.methods)]
            runnable = []
            for method, method_entry in methods:
                compat = compat_lookup[(model_entry.display, method_entry.display)]
                if compat["status"] != "supported":
                    runs.append(self._unsupported(model_entry, method_entry, method, compat, adapter))
                else:
                    runnable.append((method, method_entry))
            if not runnable:
                continue
            log(f"Loading model {model_entry.display} ...")
            start = time.perf_counter()
            try:
                adapter.load()
            except Exception as error:
                if raise_errors:
                    raise
                for method, method_entry in runnable:
                    runs.append(self._failed(model_entry, method_entry, method, f"model loading failed: {error}"))
                continue
            load_time = time.perf_counter() - start
            for method, method_entry in runnable:
                log(f"Running {model_entry.display} + {method_entry.display} on {len(eval_ids)} images ...")
                try:
                    run = self._execute(
                        dataset, adapter, method, model_entry, method_entry, eval_ids, visual_ids, visual_data, log
                    )
                    run.runtime["model_load_seconds"] = load_time
                    run.compatibility = compat_lookup[(model_entry.display, method_entry.display)]
                except MethodError as error:
                    if raise_errors:
                        raise
                    compat = {"status": "requires_adaptation", "reasons": [str(error)]}
                    run = self._unsupported(model_entry, method_entry, method, compat, adapter)
                except Exception as error:
                    if raise_errors:
                        raise
                    run = self._failed(model_entry, method_entry, method, f"{type(error).__name__}: {error}")
                    run.warnings.append(traceback.format_exc(limit=5))
                finally:
                    method.cleanup(adapter)
                runs.append(run)
            adapter.unload()
            del adapter
            gc.collect()

        for sample_id in visual_ids:
            if f"{sample_id}/image" not in visual_data:
                sample = dataset.load(sample_id)
                visual_data |= _visual_ground_truth(sample)
        result = BenchmarkResult(
            name=cfg.benchmark.name,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            config=cfg.to_dict(),
            environment=collect_environment(),
            dataset=dataset.describe()
            | {
                "evaluation_split": cfg.dataset.evaluation_split,
                "calibration_split": cfg.dataset.calibration_split,
                "evaluated_sample_ids": eval_ids,
            },
            runs=runs,
            warnings=warnings,
            visualized_samples=visual_ids,
        )
        result.limitations = derive_limitations(result) + list(cfg.report.limitations)
        result.visual_data = visual_data  # ty: ignore[missing-attribute]
        return result

    def run_and_save(self, output: str | Path | None = None, log: Callable[[str], None] | None = None) -> Path:
        """Run, save all result files and (if configured) the HTML report.

        Args:
            output: Result directory; default ``<output_dir>/<name>_<timestamp>``.
            log: Progress callback.

        Returns:
            The result directory.

        Raises:
            FileExistsError: If the directory already holds results and overwriting is not allowed.
        """
        cfg = self.config
        if output is None:
            stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
            output = Path(cfg.benchmark.output_dir) / f"{cfg.benchmark.name}_{stamp}"
        output = Path(output)
        if (output / "results.json").exists() and not cfg.benchmark.overwrite:
            msg = f"{output} already contains results (set benchmark.overwrite to replace them)."
            raise FileExistsError(msg)
        result = self.run(log=log)
        save_result(result, output, overwrite=cfg.benchmark.overwrite, csv_tables=cfg.report.csv)
        if cfg.report.html:
            result.to_html(output / "report.html")
        return output

    # ------------------------------------------------------------------ single run

    def _execute(  # noqa: C901, PLR0912, PLR0915 - per-image loop kept in one place for readability
        self,
        dataset: SegmentationDataset,
        adapter: SegmentationModelAdapter,
        method: UncertaintyMethod,
        model_entry: Any,  # noqa: ANN401
        method_entry: Any,  # noqa: ANN401
        eval_ids: list[str],
        visual_ids: list[str],
        visual_data: dict[str, np.ndarray],
        log: Callable[[str], None],
    ) -> RunResult:
        cfg = self.config
        categories = dataset.categories
        calibration = None
        if method.requires_calibration_data and cfg.dataset.calibration_split is not None:
            calibration = dataset.iter_split(cfg.dataset.calibration_split, cfg.dataset.calibration_max_images)
        start = time.perf_counter()
        prepare_info = method.prepare(adapter, calibration)
        prepare_time = time.perf_counter() - start

        cuda = str(adapter.device).startswith("cuda")
        if cuda:
            import torch  # noqa: PLC0415

            torch.cuda.reset_peak_memory_stats()
        if cfg.evaluation.warmup_runs and eval_ids:
            first = dataset.load(eval_ids[0])
            for _ in range(cfg.evaluation.warmup_runs):
                method.predict(adapter, first.image, derive_seed(cfg.benchmark.seed, first.sample_id))

        accumulator = PanopticAccumulator(categories)
        scenario_acc: dict[str, PanopticAccumulator] = {}
        segment_rows: list[dict[str, Any]] = []
        image_rows: list[dict[str, Any]] = []
        phase_times: dict[str, list[float]] = defaultdict(list)
        diagnostics: dict[str, list[Any]] = defaultdict(list)
        names = {c.id: c.name for c in categories}

        for n, sample_id in enumerate(eval_ids):
            sample = dataset.load(sample_id)
            sample.metadata.split = cfg.dataset.evaluation_split
            sample.validate()
            outer: dict[str, float] = {}
            with timed(outer, "total", adapter.device):
                prediction = method.predict(adapter, sample.image, derive_seed(cfg.benchmark.seed, sample_id))
            # Adapters/methods that do not time their phases still get an end-to-end latency.
            prediction.timings.setdefault("total", outer["total"])
            prediction.validate(sample.height, sample.width, categories)
            match = match_image(sample.ground_truth, prediction, categories)
            accumulator.add(match)
            scenario = sample.metadata.scenario
            if scenario is not None:
                scenario_acc.setdefault(scenario, PanopticAccumulator(categories)).add(match)
            for phase, seconds in prediction.timings.items():
                phase_times[phase].append(seconds)
            for value in prediction.metadata.values():
                if isinstance(value, dict):
                    for key, item in value.items():
                        diagnostics[key].append(item)
            rows = _segment_rows(sample, prediction, match, names)
            segment_rows += rows
            image_rows.append(_image_row(sample, prediction, match, rows))
            if sample_id in visual_ids:
                run_key = RunResult(model_entry.display, method_entry.display, "", "", "completed").key
                visual_data |= _visual_prediction(run_key, sample, prediction, rows, match)
                if f"{sample_id}/image" not in visual_data:
                    visual_data |= _visual_ground_truth(sample)
            if (n + 1) % 10 == 0 or n + 1 == len(eval_ids):
                log(f"  {n + 1}/{len(eval_ids)} images")

        run = RunResult(
            model=model_entry.display,
            method=method_entry.display,
            model_name=model_entry.name,
            method_name=method_entry.name,
            status="completed",
            model_info=jsonify(adapter.describe()),
            method_info=jsonify(method.describe()),
            prepare_info=jsonify(prepare_info),
        )
        summary = accumulator.summary()
        run.panoptic = jsonify(
            {
                "overall": summary.overall,
                "things": summary.things,
                "stuff": summary.stuff,
                "per_category": summary.per_category,
                "detection": summary.detection,
                "num_images": summary.num_images,
            }
        )
        table = _scores_table(segment_rows)
        unc = evaluate_uncertainty(table, cfg.evaluation.calibration_bins, cfg.evaluation.selective_bins)
        run.uncertainty = jsonify(
            {
                "counts": unc.counts,
                "calibration": unc.calibration,
                "error_detection": unc.error_detection,
                "selective_prediction": unc.selective_prediction,
                "num_ignored_segments": sum(r["status"] == "ignored" for r in segment_rows),
                "num_missed_objects": int(summary.detection["fn"].value or 0),
            }
        )
        run.warnings += unc.warnings
        run.runtime = {
            "prepare_seconds": prepare_time,
            "phases": {phase: summarize_durations(values) for phase, values in phase_times.items()},
            "device": adapter.device,
            "batch_size": 1,
            "precision": "float32",
            "warmup_runs": cfg.evaluation.warmup_runs,
            "num_images": len(eval_ids),
            "measurement_boundary": "loaded uint8 image -> final prediction incl. uncertainty",
        }
        if cuda:
            import torch  # noqa: PLC0415

            run.runtime["peak_gpu_memory_mb"] = torch.cuda.max_memory_allocated() / 2**20
        run.scenarios = _scenario_results(scenario_acc, segment_rows)
        run.ood = _ood_results(image_rows)
        run.diagnostics = _aggregate_diagnostics(diagnostics)
        if run.diagnostics.get("variation_detected", {}).get("any") is False:
            run.warnings.append(
                "No stochastic variation of the model outputs was detected; this run is not a valid Monte Carlo "
                "reference (check dropout rate and placement)."
            )
        run.images = jsonify(image_rows)
        run.segments = jsonify(segment_rows)
        return run

    def _unsupported(
        self,
        model_entry: Any,  # noqa: ANN401
        method_entry: Any,  # noqa: ANN401
        method: UncertaintyMethod,
        compat: dict[str, Any],
        adapter: SegmentationModelAdapter,
    ) -> RunResult:
        return RunResult(
            model=model_entry.display,
            method=method_entry.display,
            model_name=model_entry.name,
            method_name=method_entry.name,
            status="unsupported",
            reason=f"{compat['status']}: {'; '.join(compat['reasons'])}",
            compatibility=compat,
            model_info=jsonify(adapter.describe()),
            method_info=jsonify(method.describe()),
        )

    def _failed(
        self,
        model_entry: Any,  # noqa: ANN401
        method_entry: Any,  # noqa: ANN401
        method: UncertaintyMethod,
        reason: str,
    ) -> RunResult:
        return RunResult(
            model=model_entry.display,
            method=method_entry.display,
            model_name=model_entry.name,
            method_name=method_entry.name,
            status="failed",
            reason=reason,
            method_info=jsonify(method.describe()),
        )

    def compatibility_matrix(self) -> list[dict[str, Any]]:
        """Static compatibility of all configured combinations (no weights or data are loaded)."""
        return self.validate(check_data=False, check_models=False).compatibility


# ---------------------------------------------------------------------- per-image bookkeeping


def _segment_rows(
    sample: DatasetSample,
    prediction: PanopticPrediction,
    match: Any,  # noqa: ANN401
    names: dict[int, str],
) -> list[dict[str, Any]]:
    by_id = {s.segment_id: s for s in prediction.segments}
    rows = []
    for m in match.predictions:
        segment = by_id[m.segment_id]
        rows.append(
            {
                "sample_id": sample.sample_id,
                "scenario": sample.metadata.scenario,
                "segment_id": m.segment_id,
                "category_id": m.category_id,
                "category": names[m.category_id],
                "is_thing": segment.is_thing,
                "area": segment.area,
                "status": m.status,
                "correct": None if m.status == "ignored" else int(m.status == "tp"),
                "iou": m.iou,
                "matched_gt_id": m.matched_gt_id,
                "confidence": segment.confidence,
                "uncertainty": segment.uncertainty,
                "components": dict(segment.components),
            }
        )
    return rows


def _image_row(
    sample: DatasetSample,
    prediction: PanopticPrediction,
    match: Any,  # noqa: ANN401
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    tp = sum(c.tp for c in match.per_category.values())
    fp = sum(c.fp for c in match.per_category.values())
    fn = sum(c.fn for c in match.per_category.values())
    scored = [r for r in rows if r["status"] != "ignored" and r["uncertainty"] is not None]
    area = sum(r["area"] for r in scored)
    image_unc = sum(r["uncertainty"] * r["area"] for r in scored) / area if area else None
    return {
        "sample_id": sample.sample_id,
        "scenario": sample.metadata.scenario,
        "ood_label": sample.metadata.ood_label,
        "height": sample.height,
        "width": sample.width,
        "num_predicted_segments": len(prediction.segments),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "ignored": sum(r["status"] == "ignored" for r in rows),
        "image_uncertainty": image_unc,
        "time_total": prediction.timings.get("total"),
    }


def _scores_table(rows: list[dict[str, Any]]) -> SegmentScores:
    evaluated = [r for r in rows if r["status"] in {"tp", "fp"}]
    correct = np.array([r["correct"] for r in evaluated], dtype=np.int64)

    def column(values: list[Any]) -> np.ndarray | None:
        if not values or any(v is None for v in values):
            return None
        return np.array(values, dtype=np.float64)

    confidence = column([r["confidence"] for r in evaluated])
    uncertainty = column([r["uncertainty"] for r in evaluated])
    names = set().union(*(r["components"].keys() for r in evaluated)) if evaluated else set()
    components = {}
    for name in names:
        col = column([r["components"].get(name) for r in evaluated])
        if col is not None:
            components[name] = col
    return SegmentScores(correct, confidence, uncertainty, components)


def _scenario_results(acc: dict[str, PanopticAccumulator], rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for scenario, accumulator in sorted(acc.items()):
        summary = accumulator.summary()
        table = _scores_table([r for r in rows if r["scenario"] == scenario])
        detection = evaluate_error_detection(table.uncertainty, table.correct)
        out[scenario] = {
            "num_images": summary.num_images,
            "pq": summary.overall["pq"],
            "num_segments": len(table.correct),
            "error_auroc": detection["auroc"],
        }
    return jsonify(out)


def _ood_results(image_rows: list[dict[str, Any]]) -> dict[str, Any]:
    labeled = [r for r in image_rows if r["ood_label"] is not None]
    if not labeled:
        return {"executed": False, "reason": "the dataset provides no ID/OOD labels"}
    scored = [r for r in labeled if r["image_uncertainty"] is not None]
    ind = np.array([r["image_uncertainty"] for r in scored if r["ood_label"] == 0])
    ood = np.array([r["image_uncertainty"] for r in scored if r["ood_label"] == 1])
    if len(ind) == 0 or len(ood) == 0:
        return {"executed": False, "reason": "ID or OOD group is empty"}
    return jsonify(
        {
            "executed": True,
            "score": "area-weighted mean of the primary segment uncertainty per image",
            "images_without_score": len(labeled) - len(scored),
        }
        | evaluate_ood_detection(ind, ood, level="image")
    )


def _aggregate_diagnostics(values: dict[str, list[Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, items in values.items():
        if all(isinstance(v, bool) for v in items):
            out[key] = {"any": any(items), "all": all(items), "count": len(items)}
        elif all(isinstance(v, (int, float)) and math.isfinite(v) for v in items):
            arr = np.asarray(items, dtype=np.float64)
            out[key] = {"mean": float(arr.mean()), "max": float(arr.max()), "min": float(arr.min())}
    return out


# ---------------------------------------------------------------------- visualization data


def _stride(width: int) -> int:
    return max(1, math.ceil(width / VISUAL_MAX_WIDTH))


def _visual_ground_truth(sample: DatasetSample) -> dict[str, np.ndarray]:
    s = _stride(sample.width)
    gt = sample.ground_truth
    categories = np.full(gt.segment_map.shape, -1, dtype=np.int32)
    crowd = np.zeros(gt.segment_map.shape, dtype=bool)
    for info in gt.segments:
        mask = gt.segment_map == info.segment_id
        categories[mask] = info.category_id
        crowd |= mask & info.is_crowd
    return {
        f"{sample.sample_id}/image": sample.image[::s, ::s],
        f"{sample.sample_id}/gt_segments": gt.segment_map[::s, ::s],
        f"{sample.sample_id}/gt_categories": categories[::s, ::s],
        f"{sample.sample_id}/gt_crowd": crowd[::s, ::s],
    }


def _visual_prediction(
    run_key: str,
    sample: DatasetSample,
    prediction: PanopticPrediction,
    rows: list[dict[str, Any]],
    match: Any,  # noqa: ANN401
) -> dict[str, np.ndarray]:
    sample_id = sample.sample_id
    s = _stride(prediction.segment_map.shape[1])
    missed_ids = [g.segment_id for g in match.ground_truth if g.status == "fn"]
    missed = np.isin(sample.ground_truth.segment_map, missed_ids)
    seg = prediction.segment_map
    categories = np.full(seg.shape, -1, dtype=np.int32)
    status = np.zeros(seg.shape, dtype=np.int8)  # 0 none, 1 tp, 2 fp, 3 ignored
    seg_unc = np.full(seg.shape, np.nan, dtype=np.float32)
    code = {"tp": 1, "fp": 2, "ignored": 3}
    by_id = {r["segment_id"]: r for r in rows}
    for segment in prediction.segments:
        mask = seg == segment.segment_id
        categories[mask] = segment.category_id
        row = by_id.get(segment.segment_id)
        if row is not None:
            status[mask] = code[row["status"]]
        if segment.uncertainty is not None:
            seg_unc[mask] = segment.uncertainty
    out = {
        f"{sample_id}/{run_key}/segments": seg[::s, ::s],
        f"{sample_id}/{run_key}/categories": categories[::s, ::s],
        f"{sample_id}/{run_key}/status": status[::s, ::s],
        f"{sample_id}/{run_key}/segment_uncertainty": seg_unc[::s, ::s],
        f"{sample_id}/{run_key}/missed": missed[::s, ::s],
    }
    for name, value in (prediction.pixel_uncertainty or {}).items():
        out[f"{sample_id}/{run_key}/pixel_{name}"] = value[::s, ::s].astype(np.float32)
    return out


def save_result(
    result: BenchmarkResult, directory: str | Path, overwrite: bool = False, csv_tables: bool = True
) -> Path:
    """Save a result including its visualization data (``visuals/data.npz``)."""
    directory = result.save(directory, overwrite=overwrite, csv_tables=csv_tables)
    visual = getattr(result, "visual_data", None)
    if visual:
        (directory / "visuals").mkdir(exist_ok=True)
        np.savez_compressed(directory / "visuals" / "data.npz", **{k.replace("/", "|"): v for k, v in visual.items()})
    return directory


def load_visual_data(directory: str | Path) -> dict[str, np.ndarray]:
    """Load visualization data saved by :func:`save_result` (empty if none)."""
    path = Path(directory) / "visuals" / "data.npz"
    if not path.is_file():
        return {}
    with np.load(path) as data:
        return {k.replace("|", "/"): data[k] for k in data.files}


# ---------------------------------------------------------------------- environment and limitations


def collect_environment() -> dict[str, Any]:
    """Software versions and hardware of the current process."""
    env: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
    }
    for package in ("probly", "torch", "transformers", "numpy", "huggingface_hub"):
        try:
            env[f"{package}_version"] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            env[f"{package}_version"] = None
    try:
        import torch  # noqa: PLC0415

        env["cuda_available"] = torch.cuda.is_available()
        env["torch_threads"] = torch.get_num_threads()
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["cuda_version"] = torch.version.cuda
    except ImportError:
        env["cuda_available"] = False
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
            cwd=Path(__file__).resolve().parent,
        )
        env["git_commit"] = commit.stdout.strip() or None
    except OSError:
        env["git_commit"] = None
    return env


def derive_limitations(result: BenchmarkResult) -> list[str]:
    """Scientific limitations derived from the result (shown in the report)."""
    notes = [
        (
            "Uncertainty is evaluated per predicted segment (TP vs. FP from the panoptic matching). Missed objects "
            "(false negatives) have no predicted segment and no score; they are not part of calibration, error "
            "detection or selective prediction. Segments lying mostly on void/crowd regions are ignored."
        ),
        (
            "Score definitions differ between methods (query score vs. pixel-averaged probabilities/entropies). "
            "Compare methods by error detection and calibration on the same target, not by raw score levels."
        ),
        (
            "Native confidences are not calibrated by construction; 1 - confidence is an uncertainty score, not an "
            "estimate of epistemic uncertainty."
        ),
    ]
    dataset_name = result.dataset.get("name")
    if dataset_name == "synthetic":
        notes.append("Synthetic test data: results demonstrate the pipeline only and have no real-world meaning.")
    if dataset_name == "cityscapes":
        notes.append(
            "Local protocol on the official Cityscapes val split, divided by city; not the official test benchmark "
            "and not comparable to leaderboard numbers. The checkpoints were trained on the Cityscapes train split."
        )
    num_images = len(result.dataset.get("evaluated_sample_ids", []))
    if num_images < 50:
        notes.append(f"Small sample: only {num_images} evaluation images; metrics have high variance.")
    models = {r.model: r.model_info for r in result.runs if r.model_info}
    if len(models) > 1:
        notes.append(
            "The compared checkpoints differ in architecture, backbone size, pre-training and training schedule. "
            "Differences cannot be attributed to the architecture alone."
        )
    notes.extend(
        f"{run.model} + {run.method} was not executed ({run.status}): {run.reason}"
        for run in result.runs
        if run.status != "completed"
    )
    if any(r.method_name == "mc_dropout" for r in result.runs):
        notes.append(
            "MC Dropout measures pixel-wise class uncertainty aggregated to segments; it does not quantify instance "
            "identity, existence or mask-boundary uncertainty. Dropout inserted into a model that was not trained "
            "with dropout yields a heuristic, not a calibrated Bayesian approximation."
        )
    if not any(r.ood.get("executed") for r in result.runs):
        notes.append("OOD detection was not executed (no ID/OOD-labeled data).")
    return notes


__all__ = ["Benchmark", "ValidationReport", "collect_environment", "derive_seed", "load_visual_data", "save_result"]
