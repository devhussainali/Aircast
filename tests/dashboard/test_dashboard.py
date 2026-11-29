"""Dashboard tests: the data layer reads REAL backends; the page never invents numbers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from aircast import config
from aircast.dashboard import charts, data
from aircast.serving.prediction_store import PredictionStore
from tests.api.test_api import env  # noqa: F401  (module-scoped trained + registered model)
from tests.conftest import ROOT

APP = str(ROOT / "src" / "aircast" / "dashboard" / "app.py")


# ---------------------------------------------------------------- data layer


def test_unreachable_api_is_reported_not_faked() -> None:
    res = data.api_get("http://127.0.0.1:9", "/health", timeout=1)
    assert not res.ok and "unreachable" in res.error


def test_experiment_history_comes_from_mlflow(env: dict[str, Any]) -> None:  # noqa: F811
    runs = data.experiment_runs(env["settings"], env["rcfg"])
    assert runs.ok and not runs.data.empty
    parents = data.training_runs(runs.data)
    assert {"val MAE", "test MAE", "approved", "selected model"} <= set(parents.columns)
    cands = data.candidate_runs(runs.data, parents["run_id"].iloc[-1])
    assert {"persistence", "climatology", "hist_gb"} <= set(cands["model"])
    assert cands.loc[cands["model"] == "persistence", "baseline"].item()


def test_registry_versions_listed(env: dict[str, Any]) -> None:  # noqa: F811
    res = data.registry_versions(env["settings"], env["rcfg"])
    assert res.ok and "champion" in ",".join(res.data["aliases"])


def test_monitoring_table_parses_stored_runs(tmp_path: Path) -> None:
    store = PredictionStore(f"sqlite:///{tmp_path / 'ops.db'}")
    assert data.monitoring_table(store).data.empty
    summary = {
        "performance": {"model": {"mae": 30.0, "skill_vs_persistence": 0.4, "bias": -5.0,
                                  "event_recall": 0.7},
                        "persistence": {"mae": 50.0, "event_recall": 0.5}},
        "drift": {"seasonal": {"drift_share": 0.9},
                  "seasonal_abnormal": {"abnormal_share": 0.02, "abnormal_features": ["TEMP"]}},
        "alerts": [], "operations": {"replay": {"failed": {"422": 3}}},
    }  # fmt: skip
    store.save_monitoring_run(
        {"month": "2016-03", "model_version": "2", "n_predictions": 100, "n_labelled": 90,
         "raw_drift_share": 0.95, "seasonal_drift_share": 0.02, "prediction_drift_seasonal": False,
         "mae": 30.0, "skill_vs_persistence": 0.4, "event_recall": 0.7,
         "persistence_event_recall": 0.5, "verdict": "HEALTHY"},
        summary,
    )  # fmt: skip
    df = data.monitoring_table(store).data
    row = df.iloc[0]
    assert row["verdict"] == "HEALTHY" and row["model MAE"] == 30.0
    assert row["calibrated abnormal share"] == 0.02 and row["rejected requests"] == 3
    assert data.retraining_table(store).data.empty


def test_retraining_summary_is_readable(tmp_path: Path) -> None:
    store = PredictionStore(f"sqlite:///{tmp_path / 'r.db'}")
    details = {
        "as_of": "2016-05-31 23:00:00", "eval_window": ["2016-05-02", "2016-05-31"],
        "reasons": ["v3 stays challenger"],
        "gates": [{"name": "data", "passed": True}, {"name": "relative", "passed": False}],
        "metrics": {"candidate": {"mae": 22.7}, "champion": {"mae": 22.5},
                    "persistence": {"mae": 36.9}},
    }  # fmt: skip
    store.save_retraining_event(
        {"started_at": pd.Timestamp("2026-11-29").to_pydatetime(), "trigger": "schedule",
         "champion_version_before": "2", "candidate_version": "3",
         "decision": "kept_champion"},
        details,
    )  # fmt: skip
    row = data.retraining_summary(data.retraining_table(store).data).iloc[0]
    assert row["decision"] == "kept_champion" and row["failed gates"] == "relative"
    assert row["candidate MAE"] == 22.7 and row["eval window"] == "2016-05-02 → 2016-05-31"


def test_charts_build_with_both_themes() -> None:
    df = pd.DataFrame({"month": ["2016-03", "2016-04"], "model MAE": [30.0, 25.0],
                       "persistence MAE": [50.0, 45.0], "skill": [0.4, 0.44]})  # fmt: skip
    for theme in ("light", "dark"):
        series = {"model MAE": "blue", "persistence MAE": "orange"}
        spec = charts.two_series_lines(df, "month", series, y_title="MAE", theme=theme).to_dict()
        assert charts.colors(theme)["blue"] in json.dumps(spec)
        charts.bars_with_threshold(df, "month", "skill", y_title="skill", threshold=0.1,
                                   threshold_label="alert", theme=theme).to_dict()  # fmt: skip


def _fake_post(status: int, body: dict[str, Any]):
    def post(url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))

    return post


def test_api_predict_maps_errors_and_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "post", _fake_post(422, {"detail": ["unknown station"]}))
    res = data.api_predict("http://x", {})
    assert not res.ok and res.status_code == 422 and "unknown station" in res.error
    monkeypatch.setattr(httpx, "post", _fake_post(200, {"pm25_forecast": 42.0}))
    res = data.api_predict("http://x", {})
    assert res.ok and res.data["pm25_forecast"] == 42.0
    monkeypatch.undo()
    assert not data.api_predict("http://127.0.0.1:9", {}, timeout=1).ok  # unreachable


def test_api_get_reports_http_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def get(url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(503, json={"detail": "no approved model"},
                              request=httpx.Request("GET", url))  # fmt: skip

    monkeypatch.setattr(httpx, "get", get)
    res = data.api_get("http://x", "/health")
    assert not res.ok and res.status_code == 503 and res.error == "no approved model"


def test_unreachable_mlflow_is_reported(tmp_path: Path) -> None:
    from aircast.config import Settings, load_registry_config  # noqa: PLC0415

    bad = Settings(home=tmp_path, mlflow_tracking_uri="http://127.0.0.1:9")
    rcfg = load_registry_config(ROOT / "configs" / "registry.yaml")
    try:
        res = data.experiment_runs(bad, rcfg)
        assert not res.ok and "unavailable" in res.error
    finally:
        from aircast.models import registry  # noqa: PLC0415

        registry.configure(Settings(home=tmp_path))


def test_forecast_and_bar_charts_build() -> None:
    obs = pd.DataFrame({"timestamp": pd.date_range("2016-12-18 09:00", periods=28, freq="h"),
                        "value": range(28)})  # fmt: skip
    fc = {"target_time": "2016-12-20T12:00:00", "pm25_forecast": 109.0}
    for measured in (292.0, None):
        spec = json.dumps(charts.forecast_chart(obs, fc, measured, "dark").to_dict())
        assert charts.colors("dark")["orange"] in spec
    bars = pd.DataFrame({"label": ["a", "b"], "val MAE": [30.0, 50.0]})
    charts.horizontal_bars(bars, "label", "val MAE", "MAE", "light").to_dict()
    t = pd.DataFrame({"month": ["2016-03"], "a": [1.0], "b": [2.0]})
    spec = charts.two_series_lines(t, "month", {"a": "blue", "b": "orange"}, y_title="x",
                                   theme="light", threshold=0.3).to_dict()  # fmt: skip
    assert "0.3" in json.dumps(spec)


# ---------------------------------------------------------------- the page itself


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Backends that do not exist: dead API, empty DB, empty MLflow, no data files."""
    monkeypatch.setenv("AIRCAST_HOME", str(tmp_path))
    monkeypatch.setenv("AIRCAST_CONFIG_DIR", str(ROOT / "configs"))
    monkeypatch.setenv("AIRCAST_API_URL", "http://127.0.0.1:9")
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()


def test_page_renders_and_reports_missing_backends(isolated_env: None) -> None:
    at = AppTest.from_file(APP, default_timeout=90).run()
    assert not at.exception, at.exception
    errors = " ".join(e.value for e in at.error)
    assert "API unreachable" in errors
    infos = " ".join(i.value for i in at.info)
    assert "No monitoring runs yet" in infos
    assert "No retraining runs recorded yet" in infos
    # no KPI tiles with numbers are shown when there is nothing real to show
    assert not [m for m in at.metric if m.label.startswith("Test MAE")]
