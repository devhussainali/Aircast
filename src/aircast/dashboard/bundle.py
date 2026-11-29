"""Self-contained dashboard bundle, for hosts that can only run Streamlit (Streamlit Cloud).

Streamlit Community Cloud runs one Streamlit process from a git checkout. There is no prediction
API, MLflow server or operational database there, and those files are not in git. The bundle is
a small, committed **snapshot** of the real backends:

==========================  ===============================================================
``model/``                  the registry champion, exactly as MLflow stored it (skops)
``model_info.json``         its version, run id, tags and training metadata
``registry_versions.json``  ``aircast models list`` at export time
``experiment_runs.parquet`` the MLflow experiment's runs (parents and candidates)
``snapshot.db``             monitoring runs, retraining history, prediction counts
``replay_*.parquet``        real replay-year observations, forecast proxy and measured truth
``manifest.json``           when and from what it was exported
==========================  ===============================================================

In bundle mode, forecasts run **in-process** through the same ``ModelService`` the API uses
(same cleaning, features, validation and model), so there is no separate serving logic to drift.
Nothing is written back: the snapshot is read-only, and the page says it is a snapshot.
"""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import insert, select

from aircast.config import (
    DataConfig,
    FeatureConfig,
    MonitoringConfig,
    RegistryConfig,
    Settings,
)
from aircast.dashboard.data import Result
from aircast.features.build import feature_columns
from aircast.logging_utils import get_logger
from aircast.serving import prediction_store as ps

log = get_logger(__name__)

BUNDLE_DB = "snapshot.db"


# ---------------------------------------------------------------- export (run locally)


def _copy_table(src: ps.PredictionStore, dst: ps.PredictionStore, table: Any) -> int:
    with src.engine.connect() as conn:
        rows = [dict(r._mapping) for r in conn.execute(select(table))]
    if rows:
        with dst.engine.begin() as conn:
            conn.execute(insert(table), rows)
    return len(rows)


def export_bundle(
    out_dir: Path,
    *,
    settings: Settings,
    dcfg: DataConfig,
    fcfg: FeatureConfig,
    mcfg: MonitoringConfig,
    rcfg: RegistryConfig,
) -> dict[str, Any]:
    """Write a fresh bundle to ``out_dir`` from the live registry, database and data."""
    import mlflow  # noqa: PLC0415

    from aircast.models import registry  # noqa: PLC0415
    from aircast.simulation.replay import Replayer  # noqa: PLC0415

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    registry.configure(settings)
    _, info = registry.load_model(rcfg, feature_columns(fcfg))  # refuses unsafe models
    mlflow.artifacts.download_artifacts(
        f"models:/{rcfg.registered_model_name}@{rcfg.aliases.champion}",
        dst_path=str(out_dir / "model"),
    )
    (out_dir / "model_info.json").write_text(json.dumps(
        {"version": info.version, "run_id": info.run_id, "aliases": info.aliases,
         "tags": info.tags, "metadata": info.metadata}, indent=2, default=str))  # fmt: skip
    (out_dir / "registry_versions.json").write_text(
        json.dumps(registry.list_versions(rcfg), indent=2, default=str)
    )
    runs = mlflow.search_runs(experiment_names=[rcfg.experiment_name], output_format="pandas")
    if isinstance(runs, pd.DataFrame):
        # Object columns mix None/str/float; store them as strings except the numeric ones.
        for col in runs.columns:
            if runs[col].dtype == object:
                runs[col] = runs[col].map(lambda v: None if v is None else str(v))
        runs.to_parquet(out_dir / "experiment_runs.parquet", index=False)

    src = ps.PredictionStore(settings.db_url)
    dst = ps.PredictionStore(f"sqlite:///{out_dir / BUNDLE_DB}")
    counts = {
        "monitoring_runs": _copy_table(src, dst, ps.monitoring_runs),
        "retraining_events": _copy_table(src, dst, ps.retraining_events),
    }
    # Predictions without their feature rows (those make the log ~50 MB): counts stay exact.
    with src.engine.connect() as conn:
        preds = [dict(r._mapping) | {"features_json": "{}"}
                 for r in conn.execute(select(ps.predictions))]  # fmt: skip
    if preds:
        with dst.engine.begin() as conn:
            conn.execute(insert(ps.predictions), preds)
    counts["predictions"] = len(preds)
    dst.engine.dispose()

    replayer = Replayer(dcfg, fcfg, mcfg, src, settings.api_url)
    lo, hi = (pd.Timestamp(d) for d in dcfg.split.replay)
    tables = replayer.tables(lo, hi + pd.Timedelta(hours=23))
    for name, frame in tables.items():
        frame.to_parquet(out_dir / f"replay_{name}.parquet", index=False)
        counts[f"replay_{name}"] = len(frame)

    manifest = {
        "exported_at": datetime.now(UTC).isoformat(),
        "champion_version": info.version,
        "model": info.metadata.get("model_name"),
        "git_commit": info.tags.get("git_commit"),
        "data_sha256": info.tags.get("data_sha256"),
        "rows": counts,
        "note": "Read-only snapshot for the hosted dashboard. Regenerate: make streamlit-bundle",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info("bundle written to %s: %s", out_dir, counts)
    return manifest


# ---------------------------------------------------------------- runtime (hosted dashboard)


@dataclass
class Bundle:
    root: Path
    manifest: dict[str, Any]
    service: Any  # ModelService with the bundled champion loaded
    store: ps.PredictionStore

    # ---- what the API would answer

    def health(self) -> Result:
        v = self.service.info.version
        return Result(True, {
            "status": "ok", "model_loaded": True, "model_version": v,
            "registry_champion_version": v, "database_ok": True,
            "detail": None,
        }, status_code=200)  # fmt: skip

    def model_info(self) -> Result:
        info, meta = self.service.info, self.service.info.metadata

        def floats(d: dict[str, Any] | None) -> dict[str, float]:
            return {k: float(v) for k, v in (d or {}).items() if isinstance(v, int | float)}

        return Result(True, {
            "name": self.service.rcfg.registered_model_name, "version": info.version,
            "alias": self.service.rcfg.aliases.champion, "model_family": meta.get("model_name"),
            "run_id": info.run_id, "eval_window": meta.get("eval_window"),
            "train_window": meta.get("train_window"),
            "validation_metrics": floats(meta.get("validation_metrics")),
            "test_metrics": floats(meta.get("test_metrics")), "tags": info.tags,
        }, status_code=200)  # fmt: skip

    def predict(self, payload: dict[str, Any]) -> Result:
        from pydantic import ValidationError  # noqa: PLC0415

        from aircast.serving.schemas import PredictRequest  # noqa: PLC0415
        from aircast.serving.service import InvalidRequestError  # noqa: PLC0415

        svc = self.service
        try:
            req = PredictRequest.model_validate(payload)
            out = svc.predict(req)
        except ValidationError as exc:
            return Result(False, error=str(exc), status_code=422)
        except InvalidRequestError as exc:
            return Result(False, error="; ".join(exc.errors), status_code=422)
        return Result(True, {
            "prediction_id": str(uuid.uuid4()), "station": req.station,
            "issued_at": out.issued_at.isoformat(), "target_time": out.target_time.isoformat(),
            "pm25_forecast": round(out.value, 2), "aqi_category": out.aqi_category,
            "high_pollution_alert": out.alert, "event_threshold": svc.fcfg.event_threshold,
            "model": {"name": svc.rcfg.registered_model_name, "version": svc.info.version,
                      "alias": svc.rcfg.aliases.champion},
        }, status_code=200)  # fmt: skip

    # ---- what MLflow would answer

    def registry_versions(self) -> Result:
        rows = json.loads((self.root / "registry_versions.json").read_text())
        return Result(True, pd.DataFrame(rows))

    def experiment_runs(self) -> Result:
        path = self.root / "experiment_runs.parquet"
        return Result(True, pd.read_parquet(path) if path.exists() else pd.DataFrame())

    def replayer(self, dcfg: DataConfig, fcfg: FeatureConfig, mcfg: MonitoringConfig) -> Any:
        from aircast.simulation.replay import Replayer  # noqa: PLC0415

        frames = {n: pd.read_parquet(self.root / f"replay_{n}.parquet")
                  for n in ("observations", "forecast", "truth")}  # fmt: skip
        return Replayer.from_frames(dcfg, fcfg, mcfg, self.store, "in-process", **frames)


def load_bundle(
    root: Path,
    *,
    settings: Settings,
    dcfg: DataConfig,
    fcfg: FeatureConfig,
    rcfg: RegistryConfig,
) -> Bundle:
    """Load the bundled champion into a ModelService (no MLflow server, no registry calls)."""
    import mlflow.sklearn  # noqa: PLC0415

    from aircast.models.registry import VersionInfo, feature_schema_hash  # noqa: PLC0415
    from aircast.serving.service import ModelService  # noqa: PLC0415

    manifest = json.loads((root / "manifest.json").read_text())
    raw = json.loads((root / "model_info.json").read_text())
    info = VersionInfo(raw["version"], raw["run_id"], raw["aliases"], raw["tags"], raw["metadata"])
    # Same safety checks the registry applies before serving.
    if not info.approved:
        raise RuntimeError(f"bundled model v{info.version} is not approved")
    if info.tags.get("feature_schema_hash") != feature_schema_hash(feature_columns(fcfg)):
        raise RuntimeError("bundled model has a different feature schema; re-export the bundle")
    service = ModelService(settings.model_copy(update={"model_refresh_seconds": 0}), dcfg, fcfg,
                           rcfg)  # fmt: skip
    service.model = mlflow.sklearn.load_model(str(root / "model"))
    service.info = info
    service.loaded_at = datetime.now(UTC)
    store = ps.PredictionStore(f"sqlite:///{root / BUNDLE_DB}")
    return Bundle(root, manifest, service, store)
