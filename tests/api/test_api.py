"""API tests against a REAL model (trained on the real sample, registered in a temp MLflow)."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient

from aircast.config import (
    RegistryConfig,
    Settings,
    load_data_config,
    load_feature_config,
    load_model_config,
    load_registry_config,
)
from aircast.data.ingest import read_station_csvs
from aircast.data.preprocess import preprocess
from aircast.features.build import build_training_table, feature_columns
from aircast.features.forecast_proxy import make_forecast_proxy
from aircast.models import registry
from aircast.models.train import TrainingResult, run_experiments
from aircast.serving.app import create_app
from aircast.serving.prediction_store import PredictionStore
from aircast.serving.service import ModelService
from tests.conftest import REAL_SAMPLE_DIR, ROOT

ISSUED = pd.Timestamp("2014-01-10 12:00")


# ---------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Train a small real model on the sample, register + promote it in a temp MLflow."""
    home = tmp_path_factory.mktemp("api_home")
    settings = Settings(home=home, config_dir=ROOT / "configs", model_refresh_seconds=0,
                        admin_token="test-admin-token")  # fmt: skip
    dcfg = load_data_config(settings=settings)
    split = dcfg.split.model_copy(
        update={"train": ("2014-01-01", "2014-01-12"), "validation": ("2014-01-13", "2014-01-17"),
                "test": ("2014-01-18", "2014-01-21"), "replay": ("2014-02-01", "2014-02-28")}
    )  # fmt: skip
    dcfg = dcfg.model_copy(update={"split": split})
    fcfg = load_feature_config(settings=settings)
    m = load_model_config(settings=settings)
    hgb = m.candidates["hist_gb"].model_copy(
        update={"params": {**m.candidates["hist_gb"].params, "max_iter": 60}, "n_iter": 0}
    )
    mcfg = m.model_copy(update={"candidates": {"hist_gb": hgb}, "min_skill_vs_persistence": -10.0,
                                "min_event_recall_vs_persistence": 0.0})  # fmt: skip
    raw = read_station_csvs(sorted(REAL_SAMPLE_DIR.glob("*.csv")))
    clean = preprocess(raw, dcfg)
    result: TrainingResult = run_experiments(clean, dcfg, fcfg, mcfg)
    result.metadata["approved"] = True  # gates are tested elsewhere; here we test serving
    rcfg = load_registry_config(settings=settings)
    registry.configure(settings)
    run_id, uri = registry.log_training_run(result, rcfg, settings)
    version = registry.register_version(run_id, uri, result.metadata, rcfg)
    registry.promote(version, rcfg, "api tests")
    return {"settings": settings, "dcfg": dcfg, "fcfg": fcfg, "rcfg": rcfg, "raw": raw,
            "clean": clean, "result": result, "version": version}  # fmt: skip


def _make_app(env: dict[str, Any], tmp_path: Path, **overrides: Any) -> tuple[Any, ModelService]:
    settings = env["settings"].model_copy(update=overrides)
    service = ModelService(settings, env["dcfg"], env["fcfg"], env["rcfg"])
    store = PredictionStore(f"sqlite:///{tmp_path / 'ops.db'}")
    return create_app(settings, service, store), service


@pytest.fixture
def client(env: dict[str, Any], tmp_path: Path):
    app, _ = _make_app(env, tmp_path)
    with TestClient(app) as c:  # context manager runs the lifespan (model load)
        yield c


def _nan_to_none(v: Any) -> Any:
    return None if isinstance(v, float) and math.isnan(v) else v


def make_request(env: dict[str, Any], station: str = "Dongsi", issued: pd.Timestamp = ISSUED,
                 hours: int = 48) -> dict[str, Any]:  # fmt: skip
    """Build a request from REAL raw rows + the forecast-proxy row used in training."""
    raw = env["raw"].copy()
    raw["timestamp"] = pd.to_datetime(raw[["year", "month", "day", "hour"]])
    win = raw[(raw["station"] == station) & raw["timestamp"].between(
        issued - pd.Timedelta(hours=hours - 1), issued)]  # fmt: skip
    obs = [
        {"timestamp": r["timestamp"].isoformat(),
         **{k: _nan_to_none(r[k]) for k in ("PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP",
                                             "PRES", "DEWP", "RAIN", "WSPM")},
         "wd": None if pd.isna(r["wd"]) else r["wd"]}
        for _, r in win.iterrows()
    ]  # fmt: skip
    proxy = make_forecast_proxy(env["clean"], env["fcfg"]).set_index(["station", "timestamp"])
    f = proxy.loc[(station, issued)]
    forecast = {"TEMP": f.fc_TEMP, "DEWP": f.fc_DEWP, "PRES": f.fc_PRES, "WSPM": f.fc_WSPM,
                "RAIN": f.fc_RAIN, "wind_dir_deg": f.fc_wd_deg}  # fmt: skip
    return {"station": station, "observations": obs, "forecast": forecast}


# ---------------------------------------------------------------- happy path


def test_health_ok_reports_versions(client: TestClient, env: dict[str, Any]) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] and body["database_ok"]
    assert body["model_version"] == body["registry_champion_version"] == env["version"]


def test_model_info(client: TestClient, env: dict[str, Any]) -> None:
    body = client.get("/model-info").json()
    assert body["version"] == env["version"] and body["alias"] == "champion"
    assert body["feature_columns"] == feature_columns(env["fcfg"])
    assert body["tags"]["validation_status"] == "approved"
    assert body["min_history_hours"] == 28
    assert set(body["stations"]) == {"Dongsi", "Huairou"}


def test_predict_returns_valid_forecast_and_logs_it(env: dict[str, Any], tmp_path: Path) -> None:
    app, _ = _make_app(env, tmp_path)
    with TestClient(app) as c:
        r = c.post("/predict", json=make_request(env), headers={"X-Request-ID": "req-123"})
        assert r.status_code == 200, r.text
        assert r.headers["X-Request-ID"] == "req-123"
        body = r.json()
    assert body["station"] == "Dongsi"
    assert body["issued_at"] == "2014-01-10T12:00:00"
    assert body["target_time"] == "2014-01-11T12:00:00"
    assert body["pm25_forecast"] >= 0
    assert body["high_pollution_alert"] == (body["pm25_forecast"] > 75)
    assert body["model"] == {"name": "aircast-pm25", "version": env["version"], "alias": "champion"}

    logged = app.state.store.read_predictions()
    assert len(logged) == 1
    row = logged.iloc[0]
    assert row["prediction_id"] == body["prediction_id"] and row["model_version"] == env["version"]
    assert row["request_id"] == "req-123"
    assert '"pm25_lag_0"' in row["features_json"]


def test_no_training_serving_skew(env: dict[str, Any], tmp_path: Path) -> None:
    """THE key serving test: API prediction == training-pipeline prediction for the same row."""
    table = build_training_table(env["clean"], env["fcfg"])
    row = table[(table["station"] == "Dongsi") & (table["timestamp"] == ISSUED)]
    expected = float(env["result"].model.predict(row[feature_columns(env["fcfg"])])[0])

    app, _ = _make_app(env, tmp_path)
    with TestClient(app) as c:
        assert c.post("/predict", json=make_request(env)).status_code == 200
    served = float(app.state.store.read_predictions().iloc[0]["pm25_forecast"])
    assert served == pytest.approx(expected, rel=1e-9)


def test_minimum_window_gives_same_prediction_as_long_window(
    env: dict[str, Any], tmp_path: Path
) -> None:
    app, _ = _make_app(env, tmp_path)
    with TestClient(app) as c:
        a = c.post("/predict", json=make_request(env, hours=28)).json()["pm25_forecast"]
        b = c.post("/predict", json=make_request(env, hours=72)).json()["pm25_forecast"]
    assert a == b


def test_batch_predict(client: TestClient, env: dict[str, Any]) -> None:
    items = [make_request(env, "Dongsi"), make_request(env, "Huairou")]
    r = client.post("/predict/batch", json={"items": items})
    assert r.status_code == 200
    assert [p["station"] for p in r.json()["predictions"]] == ["Dongsi", "Huairou"]


def test_timezone_aware_timestamps_are_converted(client: TestClient, env: dict[str, Any]) -> None:
    req = make_request(env)
    for o in req["observations"]:  # same instants expressed in UTC (Beijing = UTC+8)
        local = datetime.fromisoformat(o["timestamp"])
        o["timestamp"] = (local - timedelta(hours=8)).replace(tzinfo=UTC).isoformat()
    body = client.post("/predict", json=req).json()
    assert body["issued_at"] == "2014-01-10T12:00:00"


# ---------------------------------------------------------------- invalid input -> 422


def _post(client: TestClient, req: dict[str, Any]) -> Any:
    return client.post("/predict", json=req)


def test_unknown_station(client: TestClient, env: dict[str, Any]) -> None:
    req = make_request(env)
    req["station"] = "Atlantis"
    r = _post(client, req)
    assert r.status_code == 422 and "unknown station" in r.text


def test_too_little_history(client: TestClient, env: dict[str, Any]) -> None:
    r = _post(client, make_request(env, hours=10))
    assert r.status_code == 422 and "at least 28 hours" in r.text


def test_unsorted_or_duplicate_timestamps(client: TestClient, env: dict[str, Any]) -> None:
    req = make_request(env)
    req["observations"][5] = req["observations"][4]
    assert _post(client, req).status_code == 422


def test_timestamp_not_on_the_hour(client: TestClient, env: dict[str, Any]) -> None:
    req = make_request(env)
    req["observations"][-1]["timestamp"] = "2014-01-10T12:30:00"
    assert _post(client, req).status_code == 422


@pytest.mark.parametrize(
    ("field", "value"),
    [("PM2.5", -3.0), ("PRES", 1500.0), ("TEMP", 80.0), ("wd", "UP"), ("WSPM", -1)],
)
def test_impossible_observation_values(
    client: TestClient, env: dict[str, Any], field: str, value: Any
) -> None:
    req = make_request(env)
    req["observations"][-1][field] = value
    assert _post(client, req).status_code == 422


def test_invalid_forecast(client: TestClient, env: dict[str, Any]) -> None:
    req = make_request(env)
    req["forecast"]["DEWP"] = req["forecast"]["TEMP"] + 5  # dew point above temperature
    assert _post(client, req).status_code == 422
    req = make_request(env)
    req["forecast"]["wind_dir_deg"] = 400
    assert _post(client, req).status_code == 422


def test_unknown_fields_are_rejected(client: TestClient, env: dict[str, Any]) -> None:
    req = make_request(env)
    req["observations"][0]["PM25"] = 10  # typo of "PM2.5"
    assert _post(client, req).status_code == 422


def test_latest_pm25_missing_too_long(client: TestClient, env: dict[str, Any]) -> None:
    req = make_request(env)
    for o in req["observations"][-5:]:  # 5 h outage > 3 h forward-fill limit
        o["PM2.5"] = None
    r = _post(client, req)
    assert r.status_code == 422 and "required features missing" in r.text


def test_nothing_logged_for_rejected_requests(env: dict[str, Any], tmp_path: Path) -> None:
    app, _ = _make_app(env, tmp_path)
    with TestClient(app) as c:
        assert c.post("/predict", json=make_request(env, hours=5)).status_code == 422
    assert app.state.store.count_predictions() == 0


# ---------------------------------------------------------------- model safety


def test_no_champion_means_503(env: dict[str, Any], tmp_path: Path) -> None:
    empty = env["settings"].model_copy(update={"home": tmp_path / "empty"})
    service = ModelService(empty, env["dcfg"], env["fcfg"], env["rcfg"])
    app = create_app(empty, service, PredictionStore(f"sqlite:///{tmp_path / 'x.db'}"))
    try:
        with TestClient(app) as c:
            h = c.get("/health")
            assert h.status_code == 503 and h.json()["status"] == "unavailable"
            assert "no model has alias" in h.json()["detail"]
            assert c.post("/predict", json=make_request(env)).status_code == 503
            assert c.get("/model-info").status_code == 503
    finally:
        registry.configure(env["settings"])  # point MLflow back at the module's registry


def test_admin_reload_requires_correct_token(env: dict[str, Any], tmp_path: Path) -> None:
    app, _ = _make_app(env, tmp_path)
    with TestClient(app) as c:
        assert c.post("/admin/reload").status_code == 401
        assert c.post("/admin/reload", headers={"X-Admin-Token": "wrong"}).status_code == 401
        ok = c.post("/admin/reload", headers={"X-Admin-Token": "test-admin-token"})
        assert ok.status_code == 200 and ok.json()["model_version"] == env["version"]
    app2, _ = _make_app(env, tmp_path, admin_token=None)
    with TestClient(app2) as c:
        assert c.post("/admin/reload", headers={"X-Admin-Token": "x"}).status_code == 403


def test_api_notices_promotion_and_switches_model(env: dict[str, Any], tmp_path: Path) -> None:
    """Promote a new version while the API runs: /health flags it, then refresh switches."""
    rcfg: RegistryConfig = env["rcfg"]
    app, service = _make_app(env, tmp_path, model_refresh_seconds=0)
    with TestClient(app) as c:
        old = c.get("/health").json()["model_version"]
        run_id, uri = registry.log_training_run(env["result"], rcfg, env["settings"])
        new = registry.register_version(run_id, uri, env["result"].metadata, rcfg)
        registry.promote(new, rcfg, "switch test")
        try:
            h = c.get("/health").json()
            assert h["status"] == "degraded" and h["registry_champion_version"] == new
            assert h["model_version"] == old  # refresh disabled: still old, but REPORTED
            # enable refresh and force the interval to have elapsed
            service.settings = service.settings.model_copy(update={"model_refresh_seconds": 1})
            service._last_check = -1e9
            r = c.post("/predict", json=make_request(env))
            assert r.json()["model"]["version"] == new
            assert c.get("/health").json()["status"] == "ok"
        finally:
            registry.rollback(rcfg, "restore for other tests")
            env["version"] = registry.get_version(rcfg, alias="champion").version


def test_rejected_champion_is_refused_on_reload(env: dict[str, Any], tmp_path: Path) -> None:
    rcfg: RegistryConfig = env["rcfg"]
    app, _ = _make_app(env, tmp_path)
    with TestClient(app) as c:
        v = c.get("/health").json()["model_version"]
        MlflowClient().set_model_version_tag(rcfg.registered_model_name, v,
                                             "validation_status", "rejected")  # fmt: skip
        try:
            r = c.post("/admin/reload", headers={"X-Admin-Token": "test-admin-token"})
            assert r.status_code == 503 and "not approved" in r.text
            assert c.post("/predict", json=make_request(env)).status_code == 503  # fail closed
        finally:
            MlflowClient().set_model_version_tag(rcfg.registered_model_name, v,
                                                 "validation_status", "approved")  # fmt: skip


def test_openapi_docs_available(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()
    assert {"/health", "/predict", "/predict/batch", "/model-info"} <= set(spec["paths"])
