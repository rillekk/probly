from __future__ import annotations

import json

import pytest

pytest.importorskip("torch")

from probly_segbench import Benchmark, BenchmarkResult, ConfigError
from probly_segbench.engine import save_result


def demo_config(**overrides: object) -> dict:
    config = {
        "benchmark": {"name": "test", "seed": 0, "device": "cpu"},
        "dataset": {
            "name": "synthetic",
            "params": {"splits": {"calibration": 2, "evaluation": 6}, "ood_scenario": "noisy", "noise_prob": 0.5},
            "evaluation_split": "evaluation",
        },
        "models": [{"name": "toy"}],
        "methods": [
            {"name": "native"},
            {"name": "mc_dropout", "params": {"num_samples": 3, "dropout_rate": 0.05, "strategy": "insert"}},
            {"name": "mc_dropout", "label": "mc_existing", "params": {"num_samples": 3, "strategy": "existing"}},
        ],
        "evaluation": {"warmup_runs": 1, "selective_bins": 10, "calibration_bins": 5},
        "report": {"num_visualizations": 2},
    }
    config.update(overrides)
    return config


def test_end_to_end(tmp_path):
    result = Benchmark.from_config(demo_config()).run(raise_errors=False)
    native = result.get_run("toy", "native")
    mc = result.get_run("toy", "mc_dropout")
    assert native.status == mc.status == "completed"
    assert native.panoptic["overall"]["pq"]["status"] == "ok"
    assert native.panoptic["overall"]["pq"] == mc.panoptic["overall"]["pq"]  # same mask by construction
    assert mc.diagnostics["variation_detected"]["any"]
    assert native.uncertainty["error_detection"]["primary"]["auroc"]["status"] == "ok"
    assert native.ood["executed"]
    assert native.ood["level"] == "image"
    assert set(native.scenarios) <= {"clear", "noisy"}
    assert native.runtime["phases"]["total"]["count"] == 6
    existing = result.get_run("toy", "mc_existing")
    assert existing.status == "unsupported"
    assert "requires_adaptation" in str(existing.reason)
    assert any("mc_existing" in x for x in result.limitations)

    out = save_result(result, tmp_path / "run")
    for name in (
        "results.json",
        "config.yaml",
        "summary.csv",
        "classes.csv",
        "images.csv",
        "segments.csv",
        "runtime.csv",
        "visuals/data.npz",
    ):
        assert (out / name).is_file(), name
    with pytest.raises(FileExistsError):
        save_result(result, out)

    loaded = BenchmarkResult.load(out)
    assert loaded.get_run("toy", "native").headline()["pq"] == native.headline()["pq"]
    html = loaded.to_html(out / "report.html").read_text()
    for section in (
        "Benchmark overview",
        "Overall comparison",
        "Native baseline vs. probly",
        "Segmentation metrics",
        "Calibration quality",
        "Error detection",
        "Selective prediction",
        "Robustness and OOD",
        "Runtime",
        "Scientific limitations",
        "data:image/png;base64",
    ):
        assert section in html
    assert "unsupported" in html
    data = json.loads((out / "results.json").read_text())
    assert data["environment"]["torch_version"]
    assert data["dataset"]["evaluated_sample_ids"] == [f"evaluation_{i:04d}" for i in range(6)]


def test_validation_errors():
    bad = demo_config(models=[{"name": "nope"}], methods=[{"name": "mc_dropout", "params": {"num_samples": 1}}])
    report = Benchmark.from_config(bad).validate()
    assert not report.ok
    assert any("Unknown model 'nope'" in e for e in report.errors)
    assert any("num_samples" in e for e in report.errors)
    with pytest.raises(ConfigError):
        Benchmark.from_config(bad).run()


def test_unknown_keys_rejected():
    with pytest.raises(ConfigError, match="Unknown keys"):
        Benchmark.from_config(demo_config(extra=1))


def test_leakage_rejected():
    config = demo_config()
    config["dataset"]["calibration_split"] = "evaluation"
    assert any("leakage" in e for e in Benchmark.from_config(config).validate().errors)


def test_run_and_save_never_overwrites(tmp_path):
    config = demo_config(methods=[{"name": "native"}])
    config["dataset"]["max_images"] = 2
    config["report"] = {"html": False, "num_visualizations": 0}
    benchmark = Benchmark.from_config(config)
    out = benchmark.run_and_save(tmp_path / "r")
    assert (out / "results.json").is_file()
    with pytest.raises(FileExistsError):
        benchmark.run_and_save(tmp_path / "r")
