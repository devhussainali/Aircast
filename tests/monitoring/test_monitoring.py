"""Monitoring tests: drift detection, performance join, verdict logic, end-to-end replay."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from aircast.config import MonitoringConfig, load_monitoring_config
from aircast.features.build import TARGET, build_training_table, numeric_feature_columns
from aircast.monitoring import monitor
from aircast.serving.app import create_app
from aircast.serving.prediction_store import PredictionStore
from aircast.serving.service import ModelService
from aircast.simulation.replay import Replayer, month_bounds
from tests.api.test_api import env  # noqa: F401  (module-scoped trained-model fixture)
from tests.conftest import REAL_SAMPLE_DIR, ROOT


@pytest.fixture
def mcfg() -> MonitoringConfig:
    return load_monitoring_config(ROOT / "configs" / "monitoring.yaml")


@pytest.fixture
def table(env: dict[str, Any]) -> pd.DataFrame:  # noqa: F811
    return build_training_table(env["clean"], env["fcfg"])


def _monitored(env: dict[str, Any], mcfg: MonitoringConfig) -> list[str]:  # noqa: F811
    return [c for c in numeric_feature_columns(env["fcfg"]) if c not in mcfg.drift.exclude_features]


# ---------------------------------------------------------------- drift detection


def test_same_distribution_shows_little_drift(
    env: dict[str, Any],  # noqa: F811
    table: pd.DataFrame,
    mcfg: MonitoringConfig,
    tmp_path: Path,
) -> None:
    data = table.assign(prediction=50.0 + table["pm25_lag_0"])
    shuffled = data.sample(frac=1.0, random_state=1).reset_index(drop=True)
    half = len(shuffled) // 2
    res = monitor._drift(shuffled.iloc[:half], shuffled.iloc[half:], _monitored(env, mcfg),
                         tmp_path / "same.html")  # fmt: skip
    assert res["drift_share"] < 0.2, res["drifted_features"]
    assert (tmp_path / "same.html").exists()


def test_synthetic_shift_is_detected(
    env: dict[str, Any],  # noqa: F811
    table: pd.DataFrame,
    mcfg: MonitoringConfig,
    tmp_path: Path,
) -> None:
    ref = table.assign(prediction=table["pm25_lag_0"])
    cur = ref.copy()
    cur["TEMP"] += 15  # SYNTHETIC: a broken / mis-calibrated temperature sensor
    cur["fc_TEMP"] += 15
    cur["PM10"] *= 3  # SYNTHETIC: a pollution regime change
    cur["prediction"] *= 3
    res = monitor._drift(ref, cur, _monitored(env, mcfg), tmp_path / "shift.html")
    assert {"TEMP", "fc_TEMP", "PM10"} <= set(res["drifted_features"])
    assert res["prediction_drift"]["drifted"] is True


# ---------------------------------------------------------------- performance


def test_performance_join_uses_only_measured_targets(env: dict[str, Any]) -> None:  # noqa: F811
    t0 = pd.Timestamp("2016-03-01 00:00")
    current = pd.DataFrame({
        "station": ["A", "A", "A"],
        "target_time": [t0, t0 + pd.Timedelta(hours=6), t0 + pd.Timedelta(hours=12)],
        "prediction": [100.0, 50.0, 80.0],
        "pm25_lag_0": [90.0, 40.0, 10.0],
    })  # fmt: skip
    truth = pd.DataFrame({
        "station": ["A", "A"],
        "timestamp": [t0, t0 + pd.Timedelta(hours=6)],
        "pm25": [110.0, None],  # second target: sensor outage -> must NOT count as labelled
    })  # fmt: skip
    perf_ref = pd.DataFrame({TARGET: [10.0, 20.0], "prediction": [12.0, 18.0]})
    out = monitor._performance(current, truth, perf_ref, env["fcfg"], html_path=None)
    assert out["n_predictions"] == 3 and out["n_labelled"] == 1
    assert out["model"]["mae"] == pytest.approx(10.0)
    assert out["persistence"]["mae"] == pytest.approx(20.0)
    assert out["model"]["skill_vs_persistence"] == pytest.approx(0.5)


# ---------------------------------------------------------------- verdict logic


def _summary(share: float | None, n: int = 1000, skill: float = 0.4, recall: float = 0.7,
             p_recall: float = 0.6) -> dict[str, Any]:  # fmt: skip
    return {
        "drift": {"seasonal": {"drift_share": share, "prediction_drift": {"drifted": False}}},
        "performance": {"n_labelled": n,
                        "model": {"skill_vs_persistence": skill, "event_recall": recall},
                        "persistence": {"event_recall": p_recall}},
    }  # fmt: skip


@pytest.mark.parametrize(
    ("summary", "expected"),
    [
        (_summary(0.1), monitor.HEALTHY),
        (_summary(0.9), monitor.DRIFT_ONLY),  # drift alone is NOT degradation
        (_summary(0.9, skill=0.02), monitor.DEGRADED_WITH_DRIFT),
        (_summary(0.1, skill=0.02), monitor.DEGRADED_NO_DRIFT),  # possible concept drift
        (_summary(0.1, recall=0.3), monitor.DEGRADED_NO_DRIFT),  # misses pollution events
        (_summary(0.9, n=10), monitor.PERFORMANCE_UNKNOWN),  # labels not (yet) available
    ],
    ids=[
        "healthy",
        "drift-only",
        "degraded+drift",
        "degraded-no-drift",
        "recall-drop",
        "no-labels",
    ],
)
def test_verdict_keeps_signals_separate(
    summary: dict[str, Any], expected: str, mcfg: MonitoringConfig
) -> None:
    v, alerts = monitor.verdict(summary, mcfg)
    assert v == expected
    if expected == monitor.HEALTHY:
        assert alerts == []


def test_calibrated_drift_flags_only_features_beyond_their_normal_range() -> None:
    drift = {"columns": {"TEMP": {"score": 0.5, "method": "Wasserstein"},
                         "PM10": {"score": 0.2, "method": "Wasserstein"},
                         "CO": {"score": 0.9, "method": "Wasserstein"}},
             "prediction_drift": {"score": 0.1}}  # fmt: skip
    calibration = {
        "model_version": "2",
        "feature_thresholds": {"TEMP": 0.6, "PM10": 0.1, "CO": 1.0, "prediction": 0.3},
    }
    res = monitor.abnormal_drift(drift, calibration)
    assert res["abnormal_features"] == ["PM10"]
    assert res["abnormal_share"] == pytest.approx(1 / 3)
    assert res["prediction_abnormal"] is False
    assert monitor.abnormal_drift(drift, None) == {"calibrated": False}


def test_verdict_prefers_calibrated_drift(mcfg: MonitoringConfig) -> None:
    s = _summary(0.95)  # Evidently defaults: 95% drifted ...
    s["drift"]["seasonal_abnormal"] = {"calibrated": True, "abnormal_share": 0.05,
                                       "prediction_abnormal": False}  # fmt: skip
    assert monitor.verdict(s, mcfg)[0] == monitor.HEALTHY  # ... but all within normal ranges
    s["drift"]["seasonal_abnormal"]["abnormal_share"] = 0.6
    v, alerts = monitor.verdict(s, mcfg)
    assert v == monitor.DRIFT_ONLY and "calibrated normal range" in alerts[0]


# ---------------------------------------------------------------- end to end


def test_replay_then_monitor_end_to_end(
    env: dict[str, Any],  # noqa: F811
    mcfg: MonitoringConfig,
    tmp_path: Path,
) -> None:
    """Real sample month -> live API (in-process) -> ground truth -> monitoring report + DB row."""
    dcfg = env["dcfg"].model_copy(
        update={
            "split": env["dcfg"].split.model_copy(update={"replay": ("2014-01-01", "2014-01-31")})
        }
    )
    # the replayer reads the same files a real deployment has
    (dcfg.paths.raw_dir / "csv").mkdir(parents=True, exist_ok=True)
    for f in REAL_SAMPLE_DIR.glob("*.csv"):
        shutil.copy(f, dcfg.paths.raw_dir / "csv" / f.name)
    dcfg.paths.interim_dir.mkdir(parents=True, exist_ok=True)
    env["clean"].to_parquet(dcfg.paths.interim_dir / "clean.parquet", index=False)

    store = PredictionStore(f"sqlite:///{tmp_path / 'ops.db'}")
    service = ModelService(env["settings"], dcfg, env["fcfg"], env["rcfg"])
    small = mcfg.model_copy(
        update={"performance": mcfg.performance.model_copy(update={"min_labelled_rows": 50})}
    )
    with TestClient(create_app(env["settings"], service, store)) as client:
        replayer = Replayer(dcfg, env["fcfg"], small, store, "http://testserver", client=client)
        result = replayer.replay_month("2014-01")

    # sample = 2 stations x 21 days; 4 issue times/day. Every attempt is accounted for:
    assert result.succeeded + sum(result.failed.values()) == result.attempted
    assert result.succeeded >= 140
    assert set(result.failed) <= {"422"}  # only legitimately unforecastable windows
    assert result.truth_rows > 0
    logged = store.read_predictions()
    assert len(logged) == result.succeeded and set(logged["source"]) == {"replay"}

    model, info = service.model, service.info
    summary = monitor.run_monitoring(
        month="2014-01", store=store, model=model, info=info, clean=env["clean"], dcfg=dcfg,
        fcfg=env["fcfg"], mcfg=small, report_root=tmp_path / "reports", cache_dir=tmp_path / "ref",
        source="replay",
    )  # fmt: skip
    assert summary["verdict"] in {monitor.HEALTHY, monitor.DRIFT_ONLY, monitor.DEGRADED_WITH_DRIFT,
                                  monitor.DEGRADED_NO_DRIFT}  # fmt: skip
    assert summary["performance"]["n_labelled"] > 50
    assert np.isfinite(summary["performance"]["model"]["mae"])
    for f in (
        "data_drift_raw.html",
        "data_drift_seasonal.html",
        "performance.html",
        "summary.json",
    ):
        assert (tmp_path / "reports" / "2014-01" / f).exists()
    runs = store.read_monitoring_runs()
    assert list(runs["month"]) == ["2014-01"] and runs.iloc[0]["verdict"] == summary["verdict"]

    # re-running the same month replaces (not duplicates) its monitoring row
    monitor.run_monitoring(
        month="2014-01", store=store, model=model, info=info, clean=env["clean"], dcfg=dcfg,
        fcfg=env["fcfg"], mcfg=small, report_root=tmp_path / "reports", cache_dir=tmp_path / "ref",
        source="replay",
    )  # fmt: skip
    assert len(store.read_monitoring_runs()) == 1


def test_month_bounds_cover_whole_month_including_leap_day() -> None:
    start, end = month_bounds("2016-02")
    assert start == pd.Timestamp("2016-02-01") and end == pd.Timestamp("2016-02-29 23:00")
