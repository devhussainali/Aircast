"""Hosted-dashboard bundle (Streamlit Cloud): export from real backends -> load without MLflow
server/API/DB -> in-process forecast equals the model -> the cloud entrypoint renders."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from aircast import config
from aircast.config import (
    Settings,
    load_data_config,
    load_feature_config,
    load_model_config,
    load_monitoring_config,
    load_registry_config,
)
from aircast.dashboard.bundle import export_bundle, load_bundle
from aircast.data.ingest import read_station_csvs
from aircast.data.preprocess import preprocess, save_clean
from aircast.features.build import feature_columns
from aircast.models import registry
from aircast.models.train import run_experiments
from aircast.serving.prediction_store import PredictionStore
from tests.conftest import REAL_SAMPLE_DIR, ROOT

pytestmark = pytest.mark.integration
ENTRYPOINT = str(ROOT / "deploy" / "streamlit" / "streamlit_app.py")


@pytest.fixture(scope="module")
def bundle_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    home = tmp_path_factory.mktemp("home")
    settings = Settings(home=home)
    registry.configure(settings)
    dcfg = load_data_config(ROOT / "configs" / "data.yaml", settings)
    split = dcfg.split.model_copy(update={
        "train": ("2014-01-01", "2014-01-06"), "validation": ("2014-01-07", "2014-01-09"),
        "test": ("2014-01-10", "2014-01-12"), "replay": ("2014-01-13", "2014-01-20"),
    })  # fmt: skip
    dcfg = dcfg.model_copy(update={"split": split})
    csv_dir = dcfg.paths.raw_dir / "csv"
    csv_dir.mkdir(parents=True)
    for f in REAL_SAMPLE_DIR.glob("*.csv"):
        shutil.copy(f, csv_dir / f.name)
    fcfg = load_feature_config(ROOT / "configs" / "features.yaml")
    base = load_model_config(ROOT / "configs" / "model.yaml")
    ridge = base.candidates["ridge"].model_copy(update={"n_iter": 0})
    mcfg = base.model_copy(update={"candidates": {"ridge": ridge},
                                   "min_skill_vs_persistence": -10.0,
                                   "min_event_recall_vs_persistence": 0.0})  # fmt: skip
    clean = preprocess(read_station_csvs(sorted(csv_dir.glob("*.csv"))), dcfg)
    save_clean(clean, dcfg)
    result = run_experiments(clean, dcfg, fcfg, mcfg)
    result.metadata["approved"] = True
    rcfg = load_registry_config(ROOT / "configs" / "registry.yaml")
    run_id, uri = registry.log_training_run(result, rcfg, settings)
    registry.promote(registry.register_version(run_id, uri, result.metadata, rcfg), rcfg, "test")
    PredictionStore(settings.db_url)  # empty operational DB
    mon = load_monitoring_config(ROOT / "configs" / "monitoring.yaml")
    out = home / "bundle"
    manifest = export_bundle(out, settings=settings, dcfg=dcfg, fcfg=fcfg, mcfg=mon, rcfg=rcfg)
    return {"out": out, "manifest": manifest, "dcfg": dcfg, "fcfg": fcfg, "mon": mon,
            "rcfg": rcfg, "result": result}  # fmt: skip


def test_bundle_is_self_contained(bundle_env: dict[str, Any]) -> None:
    out = bundle_env["out"]
    for name in (
        "model/MLmodel",
        "model_info.json",
        "registry_versions.json",
        "snapshot.db",
        "replay_observations.parquet",
        "replay_forecast.parquet",
        "manifest.json",
    ):
        assert (out / name).exists(), name  # fmt: skip
    assert bundle_env["manifest"]["champion_version"] == "1"


def test_in_process_forecast_matches_the_model(bundle_env: dict[str, Any], tmp_path: Path) -> None:
    # A host with NO MLflow server, registry DB or dataset: only the bundle.
    settings = Settings(home=tmp_path, mlflow_tracking_uri="http://127.0.0.1:9")
    b = load_bundle(bundle_env["out"], settings=settings, dcfg=bundle_env["dcfg"],
                    fcfg=bundle_env["fcfg"], rcfg=bundle_env["rcfg"])  # fmt: skip
    assert b.health().data["model_version"] == "1"
    replayer = b.replayer(bundle_env["dcfg"], bundle_env["fcfg"], bundle_env["mon"])
    payload = replayer.build_request("Dongsi", pd.Timestamp("2014-01-15 12:00"))
    assert payload is not None
    res = b.predict(payload)
    assert res.ok, res.error
    # Same number as the API path: ModelService features -> model.
    svc = b.service
    from aircast.serving.schemas import PredictRequest  # noqa: PLC0415

    direct = svc.predict(PredictRequest.model_validate(payload)).value
    assert res.data["pm25_forecast"] == pytest.approx(round(direct, 2))
    X = bundle_env["result"].input_example
    np.testing.assert_allclose(svc.model.predict(X), bundle_env["result"].model.predict(X))
    bad = b.predict({**payload, "station": "Atlantis"})
    assert not bad.ok and bad.status_code == 422


def test_bundle_refuses_a_foreign_feature_schema(
    bundle_env: dict[str, Any], tmp_path: Path
) -> None:
    fcfg = bundle_env["fcfg"].model_copy(update={"pm25_lags": [0, 1]})
    assert feature_columns(fcfg) != feature_columns(bundle_env["fcfg"])
    with pytest.raises(RuntimeError, match="feature schema"):
        load_bundle(bundle_env["out"], settings=Settings(home=tmp_path), dcfg=bundle_env["dcfg"],
                    fcfg=fcfg, rcfg=bundle_env["rcfg"])  # fmt: skip


def test_cloud_entrypoint_renders_from_bundle(
    bundle_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AIRCAST_HOME", str(tmp_path))
    monkeypatch.setenv("AIRCAST_CONFIG_DIR", str(ROOT / "configs"))
    monkeypatch.setenv("AIRCAST_BUNDLE_DIR", str(bundle_env["out"]))
    monkeypatch.setenv("AIRCAST_API_URL", "http://127.0.0.1:9")  # must not be needed
    config.get_settings.cache_clear()
    try:
        at = AppTest.from_file(ENTRYPOINT, default_timeout=120).run()
        assert not at.exception, at.exception
        assert any("Hosted snapshot" in i.value for i in at.info)
        assert any("in-process" in s.value for s in at.success)
        assert not at.error, [e.value for e in at.error]
    finally:
        config.get_settings.cache_clear()
