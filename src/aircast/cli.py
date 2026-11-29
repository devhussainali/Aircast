"""Command-line entry point: ``aircast <command>``.

Each pipeline stage is a sub-command, so DVC, the Makefile, CI and Docker all call the exact
same code path.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from aircast.config import get_settings, load_data_config
from aircast.logging_utils import configure_logging, get_logger

log = get_logger(__name__)


def _cmd_ingest(args: argparse.Namespace) -> int:
    from aircast.data.ingest import ingest

    manifest = ingest(load_data_config(), source_zip=args.source_zip, force=args.force)
    log.info("ingested %d files, %d rows", len(manifest["files"]), manifest["total_rows"])
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from aircast.data.ingest import load_raw
    from aircast.data.validate import validate_raw, write_report

    cfg = load_data_config()
    report = validate_raw(load_raw(cfg), cfg)
    path = write_report(report, cfg.paths.validation_report_dir / "raw_validation.json")
    log.info("validation %s: %s (report: %s)", report.status, report.summary(), path)
    return 0 if report.passed else 1


def _cmd_preprocess(args: argparse.Namespace) -> int:
    from aircast.data.ingest import load_raw
    from aircast.data.preprocess import preprocess, save_clean
    from aircast.data.validate import validate_raw

    cfg = load_data_config()
    raw = load_raw(cfg)
    report = validate_raw(raw, cfg)
    if not report.passed:  # never preprocess data that failed validation
        log.error("raw data failed validation; refusing to preprocess: %s", report.summary())
        return 1
    path = save_clean(preprocess(raw, cfg), cfg)
    log.info("clean data written to %s", path)
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    import pandas as pd

    from aircast.config import load_feature_config, load_model_config
    from aircast.models.train import run_experiments, save_training_outputs

    dcfg = load_data_config()
    clean = pd.read_parquet(dcfg.paths.interim_dir / "clean.parquet")
    result = run_experiments(
        clean, dcfg, load_feature_config(), load_model_config(), candidates=args.models
    )
    home = get_settings().home
    save_training_outputs(result, home / "artifacts" / "model", home / "reports" / "evaluation")
    log.info("selected %s; outputs in artifacts/model and reports/evaluation", result.selected)
    return 0 if result.metadata["approved"] else 1


COMMANDS: dict[str, tuple[str, Callable[[argparse.Namespace], int]]] = {
    "ingest": ("Download (or copy), checksum and extract the raw dataset", _cmd_ingest),
    "validate": ("Validate raw data and write a JSON report", _cmd_validate),
    "preprocess": ("Clean raw data into data/interim/clean.parquet", _cmd_preprocess),
    "train": ("Run baselines + model experiments, select and save the best model", _cmd_train),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aircast", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (help_text, _) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        if name == "ingest":
            p.add_argument(
                "--source-zip",
                type=Path,
                default=None,
                help="Use a local copy of the UCI zip instead of downloading",
            )
            p.add_argument("--force", action="store_true", help="Re-extract even if present")
        if name == "train":
            p.add_argument("--models", nargs="+", default=None, help="Subset of candidates")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.command][1](args)
    except Exception:
        log.exception("command %r failed", args.command)
        return 2


if __name__ == "__main__":
    sys.exit(main())
