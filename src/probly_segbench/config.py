"""Benchmark configuration: typed dataclasses, YAML loading and validation before any inference.

Example (see ``probly_segbench/configs/*.yaml`` for complete files)::

    benchmark: {name: demo, seed: 0, device: auto, output_dir: results}
    dataset:
      name: synthetic
      params: {splits: {evaluation: 16}}
      evaluation_split: evaluation
      calibration_split: null
      max_images: null
    models:
      - {name: toy}

Methods:
      - {name: native}
      - {name: mc_dropout, params: {num_samples: 5, dropout_rate: 0.05}}
    evaluation: {calibration_bins: 15, selective_bins: 50, warmup_runs: 1}
    report: {html: true, num_visualizations: 3}
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised for invalid configurations; the message lists all problems found."""


@dataclass
class BenchmarkSection:
    """General settings.

    Attributes:
        name: Benchmark name, used for the output directory.
        seed: Base seed; per-image seeds are derived from it and the sample id.
        device: ``auto``, ``cpu``, ``cuda`` or ``cuda:<i>``; default for all models.
        output_dir: Parent directory of result directories.
        overwrite: Allow writing into an existing result directory.
    """

    name: str = "benchmark"
    seed: int = 0
    device: str = "auto"
    output_dir: str = "results"
    overwrite: bool = False


@dataclass
class DatasetConfig:
    """Dataset settings.

    Attributes:
        name: Registered dataset name.
        params: Constructor parameters of the dataset adapter.
        evaluation_split: Split that is evaluated.
        calibration_split: Split passed to methods that need calibration data (must be disjoint from evaluation).
        max_images: Evaluate only the first ``max_images`` images (for smoke tests).
        calibration_max_images: Same for the calibration split.
    """

    name: str = "synthetic"
    params: dict[str, Any] = field(default_factory=dict)
    evaluation_split: str = "evaluation"
    calibration_split: str | None = None
    max_images: int | None = None
    calibration_max_images: int | None = None


@dataclass
class ComponentConfig:
    """A model or method entry.

    Attributes:
        name: Registered name.
        label: Display name in results (defaults to ``name``; must be unique).
        params: Constructor parameters.
    """

    name: str
    label: str | None = None
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def display(self) -> str:
        """Label used in results."""
        return self.label or self.name


@dataclass
class EvaluationConfig:
    """Evaluation settings.

    Attributes:
        calibration_bins: Number of equal-width bins for ECE and reliability diagrams (same for all runs).
        selective_bins: Maximum number of risk-coverage curve points.
        warmup_runs: Untimed predictions on the first image before timing starts.
    """

    calibration_bins: int = 15
    selective_bins: int = 50
    warmup_runs: int = 1


@dataclass
class ReportConfig:
    """Output settings.

    Attributes:
        html: Write ``report.html``.
        csv: Write CSV tables next to ``results.json``.
        num_visualizations: Number of evaluation images visualized in the report.
        limitations: Additional free-text limitations shown in the report.
    """

    html: bool = True
    csv: bool = True
    num_visualizations: int = 3
    limitations: list[str] = field(default_factory=list)


@dataclass
class BenchmarkConfig:
    """Complete benchmark configuration."""

    benchmark: BenchmarkSection = field(default_factory=BenchmarkSection)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    models: list[ComponentConfig] = field(default_factory=list)
    methods: list[ComponentConfig] = field(default_factory=list)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    report: ReportConfig = field(default_factory=ReportConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkConfig:
        """Build a configuration from a plain dictionary.

        Raises:
            ConfigError: On unknown keys or wrong structure.
        """
        problems: list[str] = []
        if not isinstance(data, dict):
            msg = "The configuration must be a mapping."
            raise ConfigError(msg)
        _check_keys(data, {f.name for f in fields(cls)}, "top level", problems)

        def section[T](key: str, section_cls: type[T]) -> T:
            raw = data.get(key) or {}
            if not isinstance(raw, dict):
                problems.append(f"'{key}' must be a mapping.")
                return section_cls()
            _check_keys(raw, {f.name for f in fields(section_cls)}, key, problems)  # ty: ignore[invalid-argument-type]
            return section_cls(**{k: v for k, v in raw.items() if k in {f.name for f in fields(section_cls)}})  # ty: ignore[invalid-argument-type]

        def components(key: str) -> list[ComponentConfig]:
            raw = data.get(key) or []
            if not isinstance(raw, list):
                problems.append(f"'{key}' must be a list.")
                return []
            out = []
            for i, entry in enumerate(raw):
                if isinstance(entry, str):
                    entry = {"name": entry}  # noqa: PLW2901
                if not isinstance(entry, dict) or "name" not in entry:
                    problems.append(f"{key}[{i}] must be a mapping with a 'name'.")
                    continue
                _check_keys(entry, {"name", "label", "params"}, f"{key}[{i}]", problems)
                params = entry.get("params") or {}
                if not isinstance(params, dict):
                    problems.append(f"{key}[{i}].params must be a mapping.")
                    params = {}
                out.append(ComponentConfig(str(entry["name"]), entry.get("label"), dict(params)))
            return out

        config = cls(
            benchmark=section("benchmark", BenchmarkSection),
            dataset=section("dataset", DatasetConfig),
            models=components("models"),
            methods=components("methods"),
            evaluation=section("evaluation", EvaluationConfig),
            report=section("report", ReportConfig),
        )
        if problems:
            raise ConfigError("Invalid configuration:\n- " + "\n- ".join(problems))
        return config

    @classmethod
    def from_yaml(cls, path: str | Path) -> BenchmarkConfig:
        """Load a YAML file.

        Raises:
            ConfigError: If the file is missing or invalid.
        """
        path = Path(path)
        if not path.is_file():
            msg = f"Configuration file {path} not found."
            raise ConfigError(msg)
        try:
            data = yaml.safe_load(path.read_text())
        except yaml.YAMLError as error:
            msg = f"Cannot parse {path}: {error}"
            raise ConfigError(msg) from error
        return cls.from_dict(data or {})

    def to_dict(self) -> dict[str, Any]:
        """Plain dictionary (YAML/JSON serializable)."""
        return asdict(self)

    def structural_problems(self) -> list[str]:
        """Checks that need no registry or data access."""
        problems = []
        if not self.models:
            problems.append("At least one model is required.")
        if not self.methods:
            problems.append("At least one method is required.")
        for kind, entries in (("model", self.models), ("method", self.methods)):
            labels = [e.display for e in entries]
            duplicates = sorted({x for x in labels if labels.count(x) > 1})
            if duplicates:
                problems.append(f"Duplicate {kind} labels {duplicates}; set distinct 'label' values.")
        for key in ("max_images", "calibration_max_images"):
            value = getattr(self.dataset, key)
            if value is not None and (not isinstance(value, int) or value < 1):
                problems.append(f"dataset.{key} must be a positive integer or null.")
        if (
            self.dataset.calibration_split is not None
            and self.dataset.calibration_split == self.dataset.evaluation_split
        ):
            problems.append("dataset.calibration_split must differ from dataset.evaluation_split (data leakage).")
        if self.evaluation.calibration_bins < 2:
            problems.append("evaluation.calibration_bins must be >= 2.")
        if self.evaluation.selective_bins < 2:
            problems.append("evaluation.selective_bins must be >= 2.")
        if self.evaluation.warmup_runs < 0:
            problems.append("evaluation.warmup_runs must be >= 0.")
        if self.report.num_visualizations < 0:
            problems.append("report.num_visualizations must be >= 0.")
        return problems


def _check_keys(data: dict[str, Any], allowed: set[str], where: str, problems: list[str]) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        problems.append(f"Unknown keys {unknown} in {where}; allowed: {sorted(allowed)}.")


__all__ = [
    "BenchmarkConfig",
    "BenchmarkSection",
    "ComponentConfig",
    "ConfigError",
    "DatasetConfig",
    "EvaluationConfig",
    "ReportConfig",
]
