from __future__ import annotations

import pytest

pytest.importorskip("torch")

from probly_segbench.cli import main


def test_list_commands(capsys):
    assert main(["list-models"]) == 0
    assert "mask2former" in capsys.readouterr().out
    assert main(["list-methods"]) == 0
    assert "mc_dropout" in capsys.readouterr().out


def test_validate_and_compatibility_on_demo(capsys):
    assert main(["validate-config"]) == 0
    assert "valid" in capsys.readouterr().out
    assert main(["check-compatibility"]) == 0
    assert "supported" in capsys.readouterr().out


def test_run_and_report(tmp_path, capsys):
    out = tmp_path / "demo"
    assert main(["run", "--max-images", "2", "--output", str(out)]) == 0
    assert (out / "report.html").is_file()
    (out / "report.html").unlink()
    assert main(["generate-report", "--results", str(out)]) == 0
    assert (out / "report.html").is_file()
    assert main(["run", "--max-images", "2", "--output", str(out)]) == 2
    assert "already contains results" in capsys.readouterr().err


def test_missing_config(capsys):
    assert main(["validate-config", "--config", "does-not-exist.yaml"]) == 2
