"""Machine-readable benchmark results.

Directory layout written by :meth:`BenchmarkResult.save`::

    <dir>/results.json   complete result (config, environment, every run with all metrics); source of truth
    <dir>/config.yaml    the configuration that produced the result
    <dir>/summary.csv    one row per model/method run with the headline metrics
    <dir>/classes.csv    per-category panoptic metrics per run
    <dir>/images.csv     per-image results per run
    <dir>/segments.csv   segment table per run (the input of the uncertainty evaluation)
    <dir>/runtime.csv    runtime statistics per run and phase
    <dir>/visuals/*.npz  data of the visualized images (to regenerate the report without re-running)
    <dir>/report.html    optional HTML report, can be regenerated with ``generate-report``

Metric values are stored as ``{"value": float | null, "status": "ok" | "undefined" | "not_available" |
"unsupported", "reason": str}``; see :mod:`probly_segbench.values`.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field, fields, is_dataclass
import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from probly_segbench.values import MetricValue

type RunStatus = Literal["completed", "unsupported", "failed"]

RESULT_FORMAT_VERSION = 1


def jsonify(obj: Any) -> Any:  # noqa: ANN401, PLR0911
    """Convert results (metric values, dataclasses, numpy scalars/arrays) into JSON compatible objects."""
    if isinstance(obj, MetricValue):
        return obj.to_dict()
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: jsonify(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, dict):
        return {str(k): jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonify(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonify(obj.tolist())
    if isinstance(obj, np.generic):
        return jsonify(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def metric(data: Any) -> MetricValue:  # noqa: ANN401
    """Read a stored metric value (``{"value", "status"}``); missing entries are ``not_available``."""
    if isinstance(data, dict) and "status" in data:
        return MetricValue.from_dict(data)
    if isinstance(data, (int, float)) and math.isfinite(data):
        return MetricValue.ok(float(data))
    return MetricValue.not_available("not recorded")


@dataclass
class RunResult:
    """Result of one model/method combination.

    Attributes:
        model: Model label.
        method: Method label.
        model_name: Registered model name.
        method_name: Registered method name.
        status: ``completed``, ``unsupported`` (not run, see ``reason``) or ``failed`` (error during the run).
        reason: Explanation for a non-completed status.
        compatibility: Static compatibility check result.
        model_info: Adapter description (checkpoint, revision, thresholds, class mapping, ...).
        method_info: Method description (parameters, score definitions, probly functions used).
        prepare_info: Output of the method's ``prepare`` step.
        panoptic: Panoptic metrics (overall/things/stuff/per_category/detection/num_images).
        uncertainty: Segment-level uncertainty metrics.
        runtime: Load/prepare times and per-phase prediction time statistics.
        scenarios: Per-scenario PQ and error-detection AUROC.
        ood: OOD evaluation or the reason it was not executed.
        diagnostics: Method diagnostics aggregated over images (e.g. MC variation statistics).
        warnings: Warnings of this run.
        images: Per-image rows.
        segments: Segment table rows.
    """

    model: str
    method: str
    model_name: str
    method_name: str
    status: RunStatus
    reason: str | None = None
    compatibility: dict[str, Any] = field(default_factory=dict)
    model_info: dict[str, Any] = field(default_factory=dict)
    method_info: dict[str, Any] = field(default_factory=dict)
    prepare_info: dict[str, Any] = field(default_factory=dict)
    panoptic: dict[str, Any] = field(default_factory=dict)
    uncertainty: dict[str, Any] = field(default_factory=dict)
    runtime: dict[str, Any] = field(default_factory=dict)
    scenarios: dict[str, Any] = field(default_factory=dict)
    ood: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    images: list[dict[str, Any]] = field(default_factory=list)
    segments: list[dict[str, Any]] = field(default_factory=list)

    @property
    def key(self) -> str:
        """File-name safe identifier ``<model>__<method>``."""
        return _safe(f"{self.model}__{self.method}")

    def headline(self) -> dict[str, MetricValue]:
        """The headline metrics used in overview tables."""
        if self.status != "completed":
            reason = self.reason or self.status
            na = MetricValue.unsupported(reason) if self.status == "unsupported" else MetricValue.not_available(reason)
            return dict.fromkeys(
                ("pq", "sq", "rq", "error_auroc", "error_auprc", "aurc", "brier", "ece", "latency_median"), na
            )
        overall = self.panoptic.get("overall", {})
        unc = self.uncertainty
        primary = unc.get("error_detection", {}).get("primary", {})
        return {
            "pq": metric(overall.get("pq")),
            "sq": metric(overall.get("sq")),
            "rq": metric(overall.get("rq")),
            "error_auroc": metric(primary.get("auroc")),
            "error_auprc": metric(primary.get("auprc")),
            "aurc": metric(unc.get("selective_prediction", {}).get("aurc")),
            "brier": metric(unc.get("calibration", {}).get("brier")),
            "ece": metric(unc.get("calibration", {}).get("ece")),
            "latency_median": metric(self.runtime.get("phases", {}).get("total", {}).get("median")),
        }


@dataclass
class BenchmarkResult:
    """Result of a complete benchmark execution."""

    name: str
    created_at: str
    config: dict[str, Any]
    environment: dict[str, Any]
    dataset: dict[str, Any]
    runs: list[RunResult]
    warnings: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    visualized_samples: list[str] = field(default_factory=list)
    source_dir: str | None = None

    def get_run(self, model: str, method: str) -> RunResult:
        """Return the run of a model/method label pair.

        Raises:
            KeyError: If there is no such run.
        """
        for run in self.runs:
            if run.model == model and run.method == method:
                return run
        msg = f"No run for model {model!r} and method {method!r}."
        raise KeyError(msg)

    def to_dict(self) -> dict[str, Any]:
        """JSON compatible dictionary."""
        data = jsonify(
            {
                "format_version": RESULT_FORMAT_VERSION,
                "name": self.name,
                "created_at": self.created_at,
                "config": self.config,
                "environment": self.environment,
                "dataset": self.dataset,
                "warnings": self.warnings,
                "limitations": self.limitations,
                "visualized_samples": self.visualized_samples,
                "runs": [asdict(run) for run in self.runs],
            }
        )
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any], source_dir: str | None = None) -> BenchmarkResult:
        """Inverse of :meth:`to_dict`."""
        return cls(
            name=data["name"],
            created_at=data["created_at"],
            config=data["config"],
            environment=data["environment"],
            dataset=data["dataset"],
            runs=[RunResult(**run) for run in data["runs"]],
            warnings=data.get("warnings", []),
            limitations=data.get("limitations", []),
            visualized_samples=data.get("visualized_samples", []),
            source_dir=source_dir,
        )

    def save(self, directory: str | Path, overwrite: bool = False, csv_tables: bool = True) -> Path:
        """Write the result files (see module documentation).

        Args:
            directory: Target directory; created if missing.
            overwrite: Allow replacing an existing ``results.json``.
            csv_tables: Also write the CSV tables.

        Returns:
            The directory.

        Raises:
            FileExistsError: If results exist and ``overwrite`` is false.
        """
        directory = Path(directory)
        if (directory / "results.json").exists() and not overwrite:
            msg = f"{directory} already contains results; choose another directory or allow overwriting."
            raise FileExistsError(msg)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "results.json").write_text(json.dumps(self.to_dict(), indent=1))
        (directory / "config.yaml").write_text(yaml.safe_dump(jsonify(self.config), sort_keys=False))
        if csv_tables:
            self._write_csv(directory)
        self.source_dir = str(directory)
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> BenchmarkResult:
        """Load results written by :meth:`save`."""
        directory = Path(directory)
        path = directory / "results.json"
        if not path.is_file():
            msg = f"No results.json in {directory}."
            raise FileNotFoundError(msg)
        return cls.from_dict(json.loads(path.read_text()), str(directory))

    def to_html(self, path: str | Path) -> Path:
        """Write the HTML report (see :mod:`probly_segbench.reporting`)."""
        from probly_segbench.reporting.html import write_report  # noqa: PLC0415

        return write_report(self, Path(path))

    def _write_csv(self, directory: Path) -> None:
        summary_rows, class_rows, image_rows, segment_rows, runtime_rows = [], [], [], [], []
        categories = {c["id"]: c["name"] for c in self.dataset.get("categories", [])}
        for run in self.runs:
            base = {"model": run.model, "method": run.method, "status": run.status}
            summary_rows.append(base | {k: v.value for k, v in run.headline().items()} | {"reason": run.reason})
            for cid, values in run.panoptic.get("per_category", {}).items():
                class_rows.append(
                    base
                    | {"category_id": cid, "category": categories.get(int(cid), cid)}
                    | {k: metric(v).value for k, v in values.items()}
                )
            image_rows += [base | row for row in run.images]
            segment_rows += [base | _flatten(row) for row in run.segments]
            for phase, stats in run.runtime.get("phases", {}).items():
                runtime_rows.append(base | {"phase": phase} | stats)
        for name, rows in (
            ("summary", summary_rows),
            ("classes", class_rows),
            ("images", image_rows),
            ("segments", segment_rows),
            ("runtime", runtime_rows),
        ):
            _write_rows(directory / f"{name}.csv", rows)


def _flatten(row: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in row.items() if k != "components"}
    for name, value in (row.get("components") or {}).items():
        out[f"component_{name}"] = value
    return out


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    columns: list[str] = []
    for row in rows:
        columns += [k for k in row if k not in columns]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in columns})


def _safe(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text)


__all__ = ["RESULT_FORMAT_VERSION", "BenchmarkResult", "RunResult", "RunStatus", "jsonify", "metric"]
