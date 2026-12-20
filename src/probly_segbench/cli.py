"""Command line interface.

Commands::

    python -m probly_segbench list-models
    python -m probly_segbench list-methods
    python -m probly_segbench validate-config --config CONFIG
    python -m probly_segbench check-compatibility --config CONFIG
    python -m probly_segbench run --config CONFIG [--output DIR] [--max-images N]
    python -m probly_segbench generate-report --results DIR

``--plugin MODULE`` (repeatable, before the command) imports a module that registers custom components.
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys

from probly_segbench.config import BenchmarkConfig, ConfigError
from probly_segbench.registry import DATASETS, METHODS, MODELS, Registry

DEMO_CONFIG = Path(__file__).parent / "configs" / "demo.yaml"


def _load(args: argparse.Namespace) -> BenchmarkConfig:
    config = BenchmarkConfig.from_yaml(args.config)
    if getattr(args, "max_images", None) is not None:
        config.dataset.max_images = args.max_images
    return config


def _cmd_list(registry: Registry) -> int:
    for name in registry.names():
        print(name)
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from probly_segbench.engine import Benchmark  # noqa: PLC0415

    report = Benchmark(_load(args)).validate()
    for warning in report.warnings:
        print(f"WARNING: {warning}")
    for error in report.errors:
        print(f"ERROR: {error}")
    print("Configuration is valid." if report.ok else "Configuration is invalid.")
    return 0 if report.ok else 1


def _cmd_compat(args: argparse.Namespace) -> int:
    from probly_segbench.engine import Benchmark  # noqa: PLC0415

    matrix = Benchmark(_load(args)).compatibility_matrix()
    model_width = max((len(row["model"]) for row in matrix), default=5)
    method_width = max((len(row["method"]) for row in matrix), default=6)
    for row in matrix:
        reasons = f"  ({'; '.join(row['reasons'])})" if row["reasons"] else ""
        print(f"{row['model']:<{model_width}}  {row['method']:<{method_width}}  {row['status']}{reasons}")
    print("Static check only; 'supported' is not an experimental verification.")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from probly_segbench.engine import Benchmark  # noqa: PLC0415

    benchmark = Benchmark(_load(args))
    output = benchmark.run_and_save(args.output, log=print)
    print(f"Results written to {output}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from probly_segbench.results import BenchmarkResult  # noqa: PLC0415

    result = BenchmarkResult.load(args.results)
    path = result.to_html(Path(args.output) if args.output else Path(args.results) / "report.html")
    print(f"Report written to {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Argument parser of the CLI."""
    parser = argparse.ArgumentParser(prog="python -m probly_segbench", description=__doc__.split("\n")[0])
    parser.add_argument("--plugin", action="append", default=[], help="module that registers custom components")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list-models", help="list registered model adapters")
    sub.add_parser("list-methods", help="list registered uncertainty methods")
    sub.add_parser("list-datasets", help="list registered datasets")
    for name, text in (
        ("validate-config", "validate a configuration without running inference"),
        ("check-compatibility", "print the static model/method compatibility matrix"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("--config", default=str(DEMO_CONFIG), help="YAML configuration (default: demo)")
    run = sub.add_parser("run", help="run a benchmark and write results and report")
    run.add_argument("--config", default=str(DEMO_CONFIG), help="YAML configuration (default: demo)")
    run.add_argument("--output", default=None, help="result directory (default: <output_dir>/<name>_<time>)")
    run.add_argument("--max-images", type=int, default=None, help="override dataset.max_images")
    report = sub.add_parser("generate-report", help="(re)generate report.html from saved results")
    report.add_argument("--results", required=True, help="result directory containing results.json")
    report.add_argument("--output", default=None, help="report path (default: <results>/report.html)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI; returns the exit code."""
    args = build_parser().parse_args(argv)
    for plugin in args.plugin:
        importlib.import_module(plugin)
    commands = {
        "list-models": lambda _: _cmd_list(MODELS),
        "list-methods": lambda _: _cmd_list(METHODS),
        "list-datasets": lambda _: _cmd_list(DATASETS),
        "validate-config": _cmd_validate,
        "check-compatibility": _cmd_compat,
        "run": _cmd_run,
        "generate-report": _cmd_report,
    }
    try:
        return commands[args.command](args)
    except (ConfigError, FileExistsError, FileNotFoundError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


__all__ = ["build_parser", "main"]
