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
        from aircast.retraining.pipeline import record_rollback
        from aircast.serving.prediction_store import PredictionStore

        settings = get_settings()
        before = registry.get_version(rcfg, alias=rcfg.aliases.champion)
        reason = args.reason or "manual rollback"
        restored = registry.rollback(rcfg, reason)
        record_rollback(PredictionStore(settings.db_url), restored,
                        before.version if before else None, reason,
                        settings.home / "reports" / "retraining")  # fmt: skip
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
        if args.auto_retrain:
            outcome = _run_retraining(ctx, _as_of(ctx, month), force=False)
            if outcome is not None:
                print(f"  retraining [{outcome.trigger}]: {outcome.decision} "
                      f"({'; '.join(outcome.reasons)})", flush=True)  # fmt: skip
                if outcome.decision == "promoted":
                    _notify_api(args.api_url)
    return 0


def _as_of(ctx: dict[str, Any], value: str | None) -> Any:
    """Data time to retrain at: given explicitly (YYYY-MM, YYYY-MM-DD or a timestamp), or
    the newest measured PM2.5 that has arrived in the operational database."""
    import pandas as pd

    if value:
        if len(value) == 7:  # a month: its last hour
            return pd.Timestamp(f"{value}-01") + pd.offsets.MonthEnd(1) + pd.Timedelta(hours=23)
        ts = pd.Timestamp(value)
        return ts + pd.Timedelta(hours=23) if len(value) == 10 else ts
    truth = ctx["store"].read_ground_truth()
    truth = truth[truth["pm25"].notna()]
    if truth.empty:
        raise SystemExit("no ground truth in the database yet; pass --as-of or run a replay")
    return pd.Timestamp(truth["timestamp"].max())


def _check_triggers(ctx: dict[str, Any], as_of: Any) -> Any:
    from aircast.models import registry
    from aircast.retraining.triggers import evaluate_triggers

    registry.configure(ctx["settings"])
    champion = registry.get_version(ctx["rcfg"], alias=ctx["rcfg"].aliases.champion)
    if champion is None:
        raise SystemExit("no champion model; run `aircast train` first")
    store = ctx["store"]
    return evaluate_triggers(
        as_of=as_of, champion_version=champion.version, champion_metadata=champion.metadata,
        monitoring_runs=store.read_monitoring_runs(), ground_truth=store.read_ground_truth(),
        retraining_events=store.read_retraining_events(), cfg=ctx["mcfg"].retraining,
    )  # fmt: skip


def _run_retraining(ctx: dict[str, Any], as_of: Any, force: bool) -> Any:
    """Check triggers and, if one fires (or ``force``), run the retraining pipeline."""
    import pandas as pd

    from aircast.config import load_model_config
    from aircast.data.ingest import load_raw
    from aircast.retraining.pipeline import retrain
    from aircast.retraining.triggers import MANUAL

    trig = _check_triggers(ctx, as_of)
    if force and MANUAL not in trig.fired:
        trig.fired.insert(0, MANUAL)
        trig.reasons.insert(0, "manual request (--force)")
    if not trig.should_retrain:
        log.info("no retraining trigger fired as of %s: %s", as_of, trig.checks)
        return None
    if "clean" not in ctx:
        ctx["clean"] = pd.read_parquet(ctx["dcfg"].paths.interim_dir / "clean.parquet")
    if "raw" not in ctx:
        ctx["raw"] = load_raw(ctx["dcfg"])
    return retrain(
        as_of=as_of, trigger=trig, clean=ctx["clean"], raw=ctx["raw"], dcfg=ctx["dcfg"],
        fcfg=ctx["fcfg"], model_cfg=load_model_config(), mon_cfg=ctx["mcfg"], rcfg=ctx["rcfg"],
        settings=ctx["settings"], store=ctx["store"],
        report_dir=ctx["settings"].home / "reports" / "retraining",
    )  # fmt: skip


def _notify_api(api_url: str) -> None:
    """Ask the API to load the new champion now (needs AIRCAST_ADMIN_TOKEN). Without a token
    the API still switches by itself within AIRCAST_MODEL_REFRESH_SECONDS."""
    import httpx

    token = get_settings().admin_token
    if token is None:
        log.info("no admin token: the API picks up the new champion on its next refresh")
        return
    try:
        r = httpx.post(
            f"{api_url.rstrip('/')}/admin/reload",
            headers={"X-Admin-Token": token.get_secret_value()},
            timeout=120,
        )
        log.info("API reload: %s %s", r.status_code, r.text[:200])
    except httpx.HTTPError as exc:
        log.warning("API reload request failed (%s); it will refresh on its own", exc)


def _cmd_retrain_check(args: argparse.Namespace) -> int:
    import json

    ctx = _monitoring_context()
    print(json.dumps(_check_triggers(ctx, _as_of(ctx, args.as_of)).to_dict(), indent=2,
                     default=str))  # fmt: skip
    return 0


def _cmd_retrain(args: argparse.Namespace) -> int:
    import json

    ctx = _monitoring_context()
    outcome = _run_retraining(ctx, _as_of(ctx, args.as_of), args.force)
    if outcome is None:
        print("no retraining trigger fired (use --force to retrain anyway)")
        return 0
    print(json.dumps({k: outcome.to_dict()[k] for k in
                      ("decision", "as_of", "trigger", "champion_version_before",
                       "candidate_version", "eval_window", "reasons")}, indent=2))  # fmt: skip
    if outcome.decision == "promoted" and args.api_url:
        _notify_api(args.api_url)
    return 2 if outcome.decision == "failed" else 0


def _cmd_export_bundle(args: argparse.Namespace) -> int:
    """Snapshot the live backends into a bundle for the hosted (Streamlit Cloud) dashboard."""
    import json

    from aircast.dashboard.bundle import export_bundle

    ctx = _monitoring_context()
    manifest = export_bundle(
        args.out, settings=ctx["settings"], dcfg=ctx["dcfg"], fcfg=ctx["fcfg"],
        mcfg=ctx["mcfg"], rcfg=ctx["rcfg"],
    )  # fmt: skip
    print(json.dumps(manifest, indent=2))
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
    "retrain-check": ("Evaluate the retraining triggers (no training)", _cmd_retrain_check),
    "retrain": ("Retrain if a trigger fires: gates, register, promote or reject", _cmd_retrain),
    "export-bundle": ("Snapshot model + history for the hosted dashboard", _cmd_export_bundle),
}


def build_parser() -> argparse.ArgumentParser:  # noqa: PLR0912 (one flat block per command)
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
            p.add_argument(
                "--auto-retrain",
                action="store_true",
                help="after each month, check triggers and retrain if one fires",
            )
        if name in ("retrain", "retrain-check"):
            p.add_argument(
                "--as-of",
                default=None,
                help="data time (YYYY-MM, YYYY-MM-DD or timestamp); default: newest "
                "measured PM2.5 in the database",
            )
        if name == "retrain":
            p.add_argument("--force", action="store_true", help="retrain even if no trigger fires")
            p.add_argument(
                "--api-url",
                default=None,
                help="after a promotion, ask this API to reload (needs admin token)",
            )
        if name == "export-bundle":
            p.add_argument("--out", type=Path, default=Path("deploy/streamlit/bundle"))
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
