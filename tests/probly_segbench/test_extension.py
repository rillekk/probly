"""The documented extension example must keep working."""

from __future__ import annotations

from probly_segbench import DATASETS, METHODS, MODELS, Benchmark

from . import extension_example


def test_example_components_are_registered():
    assert extension_example.StripesDataset.name in DATASETS.names()
    assert "color_rule" in MODELS.names()
    assert "power_calibration" in METHODS.names()


def test_benchmark_with_custom_components(tmp_path):
    config = {
        "benchmark": {"name": "custom", "device": "cpu"},
        "dataset": {"name": "stripes", "calibration_split": "calibration"},
        "models": [{"name": "color_rule"}],
        "methods": [{"name": "native"}, {"name": "power_calibration"}, {"name": "mc_dropout"}],
        "evaluation": {"warmup_runs": 0},
    }
    benchmark = Benchmark.from_config(config)
    report = benchmark.validate()
    assert report.ok, report.errors
    result = benchmark.run(raise_errors=True)
    assert result.get_run("color_rule", "native").status == "completed"
    calibrated = result.get_run("color_rule", "power_calibration")
    assert calibrated.status == "completed"
    assert calibrated.prepare_info["num_calibration_segments"] > 0
    assert result.get_run("color_rule", "mc_dropout").status == "unsupported"
    out = benchmark.run_and_save(tmp_path / "custom")
    assert (out / "report.html").is_file()
