"""Command-line entry point: ``aircast <command>``.

Each pipeline stage is a sub-command, so DVC, the Makefile, CI and Docker all call the exact
same code path.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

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
    """Train -> log to MLflow -> register (if approved) -> promote (if the rules allow)."""
    import pandas as pd

    from aircast.config import load_feature_config, load_model_config, load_registry_config
    from aircast.models import registry
    from aircast.models.train import run_experiments, save_training_outputs

    settings = get_settings()
    dcfg, rcfg = load_data_config(), load_registry_config()
    clean = pd.read_parquet(dcfg.paths.interim_dir / "clean.parquet")
    result = run_experiments(
        clean, dcfg, load_feature_config(), load_model_config(), candidates=args.models
    )
    report_dir = settings.home / "reports" / "evaluation"
    save_training_outputs(result, report_dir)
    context = [settings.configs_path / f for f in ("data.yaml", "features.yaml", "model.yaml")]
    run_id, model_uri = registry.log_training_run(
        result, rcfg, settings, [*context, report_dir / "metrics.json"]
    )
    if not result.metadata["approved"]:
        log.error("model rejected by the quality gates; run %s logged but NOT registered", run_id)
        return 1
    version = registry.register_version(run_id, model_uri, result.metadata, rcfg)
    champion = registry.get_version(rcfg, alias=rcfg.aliases.champion)
    decision = registry.decide_promotion(
        result.metadata, champion.metadata if champion else None, rcfg
    )
    if decision.promote:
        registry.promote(version, rcfg, "; ".join(decision.reasons))
    else:
        log.warning("version %s stays %s: %s", version, rcfg.aliases.challenger, decision.reasons)
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    """Inspect and manage registered model versions."""
    import json

    from aircast.config import load_registry_config
    from aircast.models import registry

    rcfg = load_registry_config()
    registry.configure(get_settings())
    if args.action == "list":
        rows = registry.list_versions(rcfg)
        if not rows:
            print("no registered versions")
        for r in rows:
            print(json.dumps(r))
    elif args.action == "info":
        info = registry.get_version(rcfg, alias=args.alias)
        if info is None:
            print(f"no version has alias {args.alias!r}")
            return 1
        print(json.dumps({"version": info.version, "aliases": info.aliases, "tags": info.tags},
                         indent=2))  # fmt: skip
    elif args.action == "promote":
        if args.version is None:
            raise SystemExit("--version is required for promote")
        registry.promote(args.version, rcfg, args.reason or "manual promotion")
    elif args.action == "rollback":
        restored = registry.rollback(rcfg, args.reason or "manual rollback")
        print(f"champion is now version {restored}")
    return 0


def _monitoring_context() -> dict[str, Any]:
    from aircast.config import load_feature_config, load_monitoring_config, load_registry_config
    from aircast.serving.prediction_store import PredictionStore

    settings = get_settings()
    return {
        "settings": settings,
        "dcfg": load_data_config(),
        "fcfg": load_feature_config(),
        "mcfg": load_monitoring_config(),
        "rcfg": load_registry_config(),
        "store": PredictionStore(settings.db_url),
        "report_root": settings.home / "reports" / "monitoring",
        "cache_dir": settings.home / "data" / "reference",
    }


def _replay(ctx: dict[str, Any], month: str, api_url: str) -> None:
    from aircast.simulation.replay import Replayer, save_replay_result

    replayer = ctx.get("replayer")
    if replayer is None:
        replayer = Replayer(ctx["dcfg"], ctx["fcfg"], ctx["mcfg"], ctx["store"], api_url)
        ctx["replayer"] = replayer
    save_replay_result(replayer.replay_month(month), ctx["report_root"] / month)


def _monitor(ctx: dict[str, Any], month: str, source: str | None) -> dict[str, Any]:
    import pandas as pd

    from aircast.features.build import feature_columns
    from aircast.models import registry
    from aircast.monitoring.monitor import load_month, run_monitoring

    registry.configure(ctx["settings"])
    current = load_month(ctx["store"], month, source)
    if current.empty:
        raise SystemExit(f"no predictions issued in {month}; run `aircast replay` first")
    version = str(current["model_version"].mode().iloc[0])  # the version that predicted
    model, info = registry.load_model_version(ctx["rcfg"], version, feature_columns(ctx["fcfg"]))
    if "clean" not in ctx:
        ctx["clean"] = pd.read_parquet(ctx["dcfg"].paths.interim_dir / "clean.parquet")
    return run_monitoring(
        month=month, store=ctx["store"], model=model, info=info, clean=ctx["clean"],
        dcfg=ctx["dcfg"], fcfg=ctx["fcfg"], mcfg=ctx["mcfg"], report_root=ctx["report_root"],
        cache_dir=ctx["cache_dir"], source=source,
    )  # fmt: skip


def _cmd_calibrate_drift(args: argparse.Namespace) -> int:
    import json

    import pandas as pd

    from aircast.features.build import feature_columns
    from aircast.models import registry
    from aircast.monitoring.monitor import calibrate_seasonal_drift

    ctx = _monitoring_context()
    registry.configure(ctx["settings"])
    model, info = registry.load_model(ctx["rcfg"], feature_columns(ctx["fcfg"]))
    clean = pd.read_parquet(ctx["dcfg"].paths.interim_dir / "clean.parquet")
    result = calibrate_seasonal_drift(
        model=model, info=info, clean=clean, dcfg=ctx["dcfg"], fcfg=ctx["fcfg"],
        mcfg=ctx["mcfg"], cache_dir=ctx["cache_dir"], out_dir=ctx["report_root"] / "calibration",
    )  # fmt: skip
    print(json.dumps(result, indent=2))
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    _replay(_monitoring_context(), args.month, args.api_url)
    return 0


def _cmd_monitor(args: argparse.Namespace) -> int:
    summary = _monitor(_monitoring_context(), args.month, args.source)
    print(f"{args.month}: {summary['verdict']}")
    for alert in summary["alerts"]:
        print(f"  - {alert}")
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    """Replay + monitor several months in order (the production simulation)."""
    from aircast.simulation.replay import replay_months

    ctx = _monitoring_context()
    months = args.months or replay_months(ctx["dcfg"])
    for month in months:
        _replay(ctx, month, args.api_url)
        summary = _monitor(ctx, month, ctx["mcfg"].replay.source_tag)
        print(f"{month}: {summary['verdict']}  " + " | ".join(summary["alerts"]), flush=True)
    return 0


def _cmd_dashboard(args: argparse.Namespace) -> int:
    """Run the Streamlit dashboard (works for editable and installed packages alike)."""
    import importlib.util
    import subprocess

    # Locate the page WITHOUT importing it (importing a Streamlit script executes it).
    spec = importlib.util.find_spec("aircast.dashboard.app")
    if spec is None or spec.origin is None:
        raise SystemExit("dashboard module not found; install the 'dashboard' extra")
    cmd = [
        sys.executable, "-m", "streamlit", "run", spec.origin,
        "--server.address", args.host, "--server.port", str(args.port),
        "--server.headless", "true", "--browser.gatherUsageStats", "false",
    ]  # fmt: skip
    return subprocess.call(cmd)


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "aircast.serving.app:create_app_from_env",
        factory=True,
        host=args.host,
        port=args.port,
        log_config=None,  # keep our own logging format
        access_log=False,  # our middleware already logs every request (with request id)
    )
    return 0


COMMANDS: dict[str, tuple[str, Callable[[argparse.Namespace], int]]] = {
    "ingest": ("Download (or copy), checksum and extract the raw dataset", _cmd_ingest),
    "validate": ("Validate raw data and write a JSON report", _cmd_validate),
    "preprocess": ("Clean raw data into data/interim/clean.parquet", _cmd_preprocess),
    "train": ("Train, log to MLflow, register and (if allowed) promote the best model", _cmd_train),
    "models": ("Registry: list | info | promote | rollback", _cmd_models),
    "serve": ("Run the prediction API (FastAPI + uvicorn)", _cmd_serve),
    "dashboard": ("Run the Streamlit dashboard", _cmd_dashboard),
    "replay": ("Send one replay month through the live API (+ ground truth)", _cmd_replay),
    "monitor": ("Drift + performance monitoring report for one month", _cmd_monitor),
    "calibrate-drift": ("Measure normal seasonal drift on the test period", _cmd_calibrate_drift),
    "simulate": (
        "Replay and monitor several months (default: the whole replay year)",
        _cmd_simulate,
    ),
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
        if name in ("replay", "simulate"):
            p.add_argument("--api-url", default="http://127.0.0.1:8000")
        if name in ("replay", "monitor"):
            p.add_argument("--month", required=True, help="YYYY-MM inside the replay period")
        if name == "monitor":
            p.add_argument("--source", default="replay", help="prediction source tag filter")
        if name == "simulate":
            p.add_argument("--months", nargs="+", default=None, help="default: all replay months")
        if name == "serve":
            p.add_argument("--host", default="127.0.0.1")
            p.add_argument("--port", type=int, default=8000)
        if name == "dashboard":
            p.add_argument("--host", default="127.0.0.1")
            p.add_argument("--port", type=int, default=8501)
        if name == "models":
            p.add_argument("action", choices=["list", "info", "promote", "rollback"])
            p.add_argument("--alias", default="champion", help="for `info`")
            p.add_argument("--version", default=None, help="for `promote`")
            p.add_argument("--reason", default=None, help="audit note for promote/rollback")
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
