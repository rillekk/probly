"""probly_segbench: modular benchmark for uncertainty-aware panoptic segmentation built on probly.

Public API::

    from probly_segbench import Benchmark, BenchmarkResult

    benchmark = Benchmark.from_config("config.yaml")
    result = benchmark.run()
    result.save("results/run")              # results.json + CSV tables
    result.to_html("results/run/report.html")

Command line: ``python -m probly_segbench --help``.
"""

from probly_segbench.config import BenchmarkConfig, ConfigError
from probly_segbench.engine import Benchmark, ValidationReport, save_result
from probly_segbench.registry import DATASETS, METHODS, MODELS, register_dataset, register_method, register_model
from probly_segbench.results import BenchmarkResult, RunResult
from probly_segbench.structures import (
    CategoryInfo,
    CategorySet,
    DatasetSample,
    PanopticAnnotation,
    PanopticPrediction,
    PredictedSegment,
    SampleMetadata,
    SegmentInfo,
)
from probly_segbench.values import MetricValue

__all__ = [
    "DATASETS",
    "METHODS",
    "MODELS",
    "Benchmark",
    "BenchmarkConfig",
    "BenchmarkResult",
    "CategoryInfo",
    "CategorySet",
    "ConfigError",
    "DatasetSample",
    "MetricValue",
    "PanopticAnnotation",
    "PanopticPrediction",
    "PredictedSegment",
    "RunResult",
    "SampleMetadata",
    "SegmentInfo",
    "ValidationReport",
    "register_dataset",
    "register_method",
    "register_model",
    "save_result",
]
