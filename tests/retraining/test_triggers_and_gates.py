"""Retraining trigger and gate logic (pure functions, no MLflow)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aircast.cli import _as_of
from aircast.config import RetrainingConfig, load_monitoring_config
from aircast.retraining import gates
from aircast.retraining.triggers import (
    DRIFT,
    PERFORMANCE,
    SCHEDULE,
    data_cutoff,
    evaluate_triggers,
    last_attempt_as_of,
    new_labelled_days,
)
from tests.conftest import ROOT


@pytest.fixture
def rcfg() -> RetrainingConfig:
    return load_monitoring_config(ROOT / "configs" / "monitoring.yaml").retraining


CHAMPION_META = {"eval_window": ["2015-09-01", "2016-02-29"]}


def _runs(*rows: tuple[str, str, str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["month", "model_version", "verdict"])


def _truth(start: str, days: int) -> pd.DataFrame:
    ts = pd.date_range(start, periods=days * 24, freq="h")
    return pd.DataFrame({"station": "A", "timestamp": ts, "pm25": 50.0})


NO_EVENTS = pd.DataFrame(columns=["decision", "details_json"])


def _check(rcfg: RetrainingConfig, as_of: str, runs: pd.DataFrame, truth: pd.DataFrame,
           events: pd.DataFrame = NO_EVENTS, *, version: str = "2") -> list[str]:  # fmt: skip
    return evaluate_triggers(
        as_of=pd.Timestamp(as_of), champion_version=version, champion_metadata=CHAMPION_META,
        monitoring_runs=runs, ground_truth=truth, retraining_events=events, cfg=rcfg,
    ).fired  # fmt: skip


# ---------------------------------------------------------------- triggers


def test_cutoff_is_end_of_eval_window() -> None:
    assert data_cutoff(CHAMPION_META) == pd.Timestamp("2016-02-29 23:00")
    assert data_cutoff({"data_cutoff": "2016-05-31 23:00:00"}) == pd.Timestamp("2016-05-31 23:00")


def test_healthy_month_fires_nothing(rcfg: RetrainingConfig) -> None:
    runs = _runs(("2016-03", "2", "HEALTHY"))
    assert _check(rcfg, "2016-03-31 23:00", runs, _truth("2016-03-01", 31)) == []


@pytest.mark.parametrize("verdict", ["DEGRADED_NO_DRIFT", "DEGRADED_WITH_DRIFT"])
def test_degradation_fires_performance(rcfg: RetrainingConfig, verdict: str) -> None:
    runs = _runs(("2016-03", "2", verdict))
    assert PERFORMANCE in _check(rcfg, "2016-03-31 23:00", runs, _truth("2016-03-01", 31))


def test_drift_needs_enough_new_labels(rcfg: RetrainingConfig) -> None:
    runs = _runs(("2016-03", "2", "DRIFT_ONLY"))
    assert _check(rcfg, "2016-03-31 23:00", runs, _truth("2016-03-01", 5)) == []
    assert _check(rcfg, "2016-03-31 23:00", runs, _truth("2016-03-01", 31)) == [DRIFT]


def test_verdict_of_a_replaced_model_is_ignored(rcfg: RetrainingConfig) -> None:
    runs = _runs(("2016-03", "1", "DEGRADED_NO_DRIFT"))  # v1 degraded, but v2 is champion now
    assert _check(rcfg, "2016-03-31 23:00", runs, _truth("2016-03-01", 31), version="2") == []


def test_future_monitoring_months_are_ignored(rcfg: RetrainingConfig) -> None:
    runs = _runs(("2016-03", "2", "HEALTHY"), ("2016-04", "2", "DEGRADED_NO_DRIFT"))
    assert _check(rcfg, "2016-03-31 23:00", runs, _truth("2016-03-01", 31)) == []


def test_schedule_counts_from_last_attempt(rcfg: RetrainingConfig) -> None:
    runs = _runs(("2016-05", "2", "HEALTHY"))
    truth = _truth("2016-03-01", 92)
    assert _check(rcfg, "2016-05-31 23:00", runs, truth) == [SCHEDULE]  # 92 days after cutoff
    events = pd.DataFrame(
        [{"decision": "kept_champion", "details_json": json.dumps({"as_of": "2016-04-30 23:00"})}]
    )
    assert _check(rcfg, "2016-05-31 23:00", runs, truth, events) == []  # 31 days after attempt


def test_rollbacks_are_not_attempts() -> None:
    events = pd.DataFrame([
        {"decision": "rolled_back", "details_json": json.dumps({"as_of": "2017-01-01"})},
        {"decision": "promoted", "details_json": json.dumps({"as_of": "2016-06-30 23:00"})},
    ])  # fmt: skip
    assert last_attempt_as_of(events) == pd.Timestamp("2016-06-30 23:00")
    # Replaying an earlier month: attempts at a later data time do not count.
    assert last_attempt_as_of(events, before=pd.Timestamp("2016-05-31")) is None


def test_new_labelled_days_ignores_missing_measurements() -> None:
    truth = _truth("2016-03-01", 10)
    truth.loc[truth["timestamp"] >= "2016-03-06", "pm25"] = None  # sensor outage
    assert new_labelled_days(truth, pd.Timestamp("2016-02-29"), pd.Timestamp("2016-04-01")) == 5


def test_as_of_parsing() -> None:
    assert _as_of({}, "2016-05") == pd.Timestamp("2016-05-31 23:00")
    assert _as_of({}, "2016-05-10") == pd.Timestamp("2016-05-10 23:00")
    assert _as_of({}, "2016-05-10 06:00") == pd.Timestamp("2016-05-10 06:00")


# ---------------------------------------------------------------- gates


def _m(n: int = 500, skill: float = 0.3, recall: float = 0.7) -> dict[str, float]:
    return {"n": n, "skill_vs_persistence": skill, "event_recall": recall}


def test_absolute_gate_passes_good_candidate(rcfg: RetrainingConfig) -> None:
    g = gates.absolute_gate(np.array([1.0, 50.0]), _m(), {"event_recall": 0.6}, rcfg.gates)
    assert g.passed, g.reasons


@pytest.mark.parametrize(
    ("pred", "metrics", "why"),
    [
        (np.array([1.0, np.nan]), _m(), "non-finite"),
        (np.array([-1.0, 5.0]), _m(), "negative"),
        (np.array([1.0]), _m(skill=0.05), "skill"),
        (np.array([1.0]), _m(recall=0.3), "event recall"),
        (np.array([1.0]), _m(n=10), "evaluation rows"),
    ],
)
def test_absolute_gate_rejects(
    rcfg: RetrainingConfig, pred: np.ndarray, metrics: dict[str, float], why: str
) -> None:
    g = gates.absolute_gate(pred, metrics, {"event_recall": 0.6}, rcfg.gates)
    assert not g.passed and any(why in r for r in g.reasons)


def test_serving_gate() -> None:
    a = np.array([10.0, 20.0, 30.0])
    assert gates.serving_gate(a, a.copy(), 1e-6).passed
    assert not gates.serving_gate(a, a + 0.5, 1e-6).passed
    assert not gates.serving_gate(a, a[:2], 1e-6).passed
