"""End-to-end retraining on the committed REAL sample (Jan 2014, 2 stations) with a throwaway
MLflow backend: a better candidate is promoted, a worse one is not, a failing one is rejected
and never registered, corrupt new data is stopped, and rollback restores the old champion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from aircast.config import (
    Settings,
    load_data_config,
    load_feature_config,
    load_model_config,
    load_monitoring_config,
    load_registry_config,
)
from aircast.data.ingest import read_station_csvs
from aircast.data.preprocess import OBSERVED_TARGET, preprocess
from aircast.features.build import feature_columns
from aircast.models import registry
from aircast.models.train import run_experiments
from aircast.retraining import pipeline
from aircast.retraining.triggers import MANUAL, TriggerResult
from aircast.serving.prediction_store import PredictionStore
from tests.conftest import REAL_SAMPLE_DIR, ROOT

pytestmark = pytest.mark.integration

AS_OF = pd.Timestamp("2014-01-21 23:00")  # last hour of the sample


def _inflate_labels(clean: pd.DataFrame, before: str) -> pd.DataFrame:
    """SYNTHETIC label corruption (x3, e.g. a mis-scaled sensor feed) on rows before ``before``.

    Only the LABEL column changes; the lag features (from ``PM2.5``) and every evaluation label
    stay real. A model trained on these rows is bad by construction, so "better" and "worse"
    do not depend on luck with three weeks of data.
    """
    out = clean.copy()
    rows = out["timestamp"] < pd.Timestamp(before)
    out.loc[rows, OBSERVED_TARGET] = out.loc[rows, OBSERVED_TARGET] * 3
    return out


def _env(
    tmp_path: Path, champion_alpha: float = 100.0, bad_champion: bool = False
) -> dict[str, Any]:
    """Champion = Ridge(alpha) trained on 1-9 Jan, evaluated 10-12 Jan (cutoff 12 Jan 23:00)."""
    settings = Settings(home=tmp_path)
    registry.configure(settings)
    dcfg = load_data_config(ROOT / "configs" / "data.yaml", settings)
    split = dcfg.split.model_copy(update={
        "train": ("2014-01-01", "2014-01-06"), "validation": ("2014-01-07", "2014-01-09"),
        "test": ("2014-01-10", "2014-01-12"), "replay": ("2014-02-01", "2014-02-28"),
    })  # fmt: skip
    # The sample's 9 "new" days contain a REAL NO2 outage (15% missing). The production limit
    # (5%) is meant for months of 12 stations, so the tiny sample gets a looser one.
    validation = dcfg.validation.model_copy(
        update={"max_missing_fraction": {"default": 0.2, "CO": 0.2}}
    )
    dcfg = dcfg.model_copy(update={"split": split, "validation": validation})
    fcfg = load_feature_config(ROOT / "configs" / "features.yaml")
    base = load_model_config(ROOT / "configs" / "model.yaml")
    ridge = base.candidates["ridge"].model_copy(
        update={"n_iter": 0, "params": {"alpha": champion_alpha}}
    )
    mcfg = base.model_copy(update={"candidates": {"ridge": ridge},
                                   "min_skill_vs_persistence": -10.0,
                                   "min_event_recall_vs_persistence": 0.0})  # fmt: skip
    raw = read_station_csvs(sorted(REAL_SAMPLE_DIR.glob("*.csv")))
    clean = preprocess(raw, dcfg)
    champion_data = _inflate_labels(clean, "2014-01-13") if bad_champion else clean
    result = run_experiments(champion_data, dcfg, fcfg, mcfg)
    result.metadata["approved"] = True  # training gates are tested in tests/model
    rcfg = load_registry_config(ROOT / "configs" / "registry.yaml")
    run_id, uri = registry.log_training_run(result, rcfg, settings)
    v1 = registry.register_version(run_id, uri, result.metadata, rcfg)
    registry.promote(v1, rcfg, "test champion")

    mon = load_monitoring_config(ROOT / "configs" / "monitoring.yaml")
    rt = mon.retraining
    gates_cfg = rt.gates.model_copy(update={"min_eval_rows": 50})
    mon = mon.model_copy(update={"retraining": rt.model_copy(
        update={"eval_days": 4, "gates": gates_cfg})})  # fmt: skip
    return {
        "settings": settings, "dcfg": dcfg, "fcfg": fcfg, "mcfg": mcfg, "mon": mon,
        "rcfg": rcfg, "raw": raw, "clean": clean, "v1": v1,
        "store": PredictionStore(settings.db_url), "report_dir": tmp_path / "reports",
    }  # fmt: skip


def _retrain(env: dict[str, Any], **kw: Any) -> pipeline.RetrainOutcome:
    args: dict[str, Any] = {
        "as_of": AS_OF, "trigger": TriggerResult(str(AS_OF), [MANUAL], ["test"]),
        "clean": env["clean"], "raw": env["raw"], "dcfg": env["dcfg"], "fcfg": env["fcfg"],
        "model_cfg": env["mcfg"], "mon_cfg": env["mon"], "rcfg": env["rcfg"],
        "settings": env["settings"], "store": env["store"], "report_dir": env["report_dir"],
    }  # fmt: skip
    args.update(kw)
    return pipeline.retrain(**args)


def _relaxed_abs(env: dict[str, Any]) -> Any:
    """Absolute-gate thresholds off: these tests exercise the RELATIVE gate (3 weeks of data
    cannot show real skill; the absolute gate is unit-tested separately)."""
    rt = env["mon"].retraining
    g = rt.gates.model_copy(update={"min_skill_vs_persistence": -10.0,
                                    "min_event_recall_vs_persistence": 0.0})  # fmt: skip
    return env["mon"].model_copy(update={"retraining": rt.model_copy(update={"gates": g})})


def _champion(env: dict[str, Any]) -> str:
    info = registry.get_version(env["rcfg"], alias=env["rcfg"].aliases.champion)
    assert info is not None
    return info.version


def test_windows_do_not_overlap(tmp_path: Path) -> None:
    dcfg = load_data_config(ROOT / "configs" / "data.yaml", Settings(home=tmp_path))
    w = pipeline.make_windows(pd.Timestamp("2016-05-31 23:00"), 30, dcfg)
    assert w.eval_start == pd.Timestamp("2016-05-02")
    assert w.eval_window == ["2016-05-02", "2016-05-31"]
    table = pd.DataFrame({"timestamp": pd.date_range("2016-04-01", "2016-05-31", freq="h"),
                          "station": "A"})  # fmt: skip
    table["target_time"] = table["timestamp"] + pd.Timedelta(hours=24)
    train, ev = pipeline.split_for_retraining(table, w, embargo_hours=24)
    assert train["target_time"].max() < w.eval_start  # no label inside the eval window
    assert ev["timestamp"].min() >= w.eval_start and ev["target_time"].max() <= w.as_of


def test_better_candidate_is_promoted_then_rolled_back(tmp_path: Path) -> None:
    env = _env(tmp_path, bad_champion=True)
    # The inflated champion flags every hour as an event, so its recall is trivially high; the
    # recall rule has its own unit test (tests/integration/test_registry.py).
    rcfg = env["rcfg"].model_copy(update={"promotion": env["rcfg"].promotion.model_copy(
        update={"max_event_recall_drop": 1.0})})  # fmt: skip
    env["rcfg"] = rcfg
    out = _retrain(env, mon_cfg=_relaxed_abs(env))

    assert out.decision == pipeline.PROMOTED, out.to_dict()
    assert [g.name for g in out.gates] == ["data", "absolute", "serving", "relative"]
    assert all(g.passed for g in out.gates)
    assert out.metrics["candidate"]["mae"] < out.metrics["champion"]["mae"]
    assert _champion(env) == out.candidate_version
    prev = registry.get_version(rcfg, alias=rcfg.aliases.previous)
    assert prev is not None and prev.version == env["v1"]

    # The promoted model carries its lineage and can be served (feature schema, approval).
    _, info = registry.load_model(rcfg, feature_columns(env["fcfg"]))
    assert info.metadata["retrained_from"] == env["v1"]
    assert info.metadata["data_cutoff"] == str(AS_OF)

    events = env["store"].read_retraining_events()
    assert events.iloc[0]["decision"] == pipeline.PROMOTED
    assert list((tmp_path / "reports").glob("retrain_*_promoted.json"))

    # Rollback: one command restores the previous champion and is recorded.
    restored = registry.rollback(rcfg, "test")
    pipeline.record_rollback(env["store"], restored, out.candidate_version, "test",
                             env["report_dir"])  # fmt: skip
    assert _champion(env) == env["v1"]
    assert env["store"].read_retraining_events().iloc[0]["decision"] == pipeline.ROLLED_BACK


def test_worse_candidate_is_registered_but_not_promoted(tmp_path: Path) -> None:
    env = _env(tmp_path)
    # Candidate learns from inflated labels; it is still scored on the REAL eval-window labels.
    out = _retrain(
        env, mon_cfg=_relaxed_abs(env), clean=_inflate_labels(env["clean"], "2014-01-18")
    )
    assert out.decision == pipeline.KEPT, out.to_dict()
    relative = next(g for g in out.gates if g.name == "relative")
    assert not relative.passed
    assert _champion(env) == env["v1"]  # the champion keeps serving
    cand = registry.get_version(env["rcfg"], version=out.candidate_version)
    assert cand is not None and env["rcfg"].aliases.challenger in cand.aliases


def test_candidate_failing_absolute_gate_is_never_registered(tmp_path: Path) -> None:
    env = _env(tmp_path)
    rt = env["mon"].retraining
    impossible = rt.gates.model_copy(update={"min_skill_vs_persistence": 0.99})
    mon = env["mon"].model_copy(update={"retraining": rt.model_copy(update={"gates": impossible})})
    out = _retrain(env, mon_cfg=mon)
    assert out.decision == pipeline.REJECTED
    assert out.run_id is not None and out.candidate_version is None  # logged, NOT registered
    assert [r["version"] for r in registry.list_versions(env["rcfg"])] == [int(env["v1"])]
    assert _champion(env) == env["v1"]


def test_corrupt_new_data_stops_retraining(tmp_path: Path) -> None:
    env = _env(tmp_path)
    raw = env["raw"].copy()
    ts = pd.to_datetime(raw[["year", "month", "day", "hour"]])
    raw.loc[ts > pd.Timestamp("2014-01-15"), "TEMP"] = 80.0  # SYNTHETIC: broken sensor (>50 °C)
    out = _retrain(env, raw=raw)
    assert out.decision == pipeline.REJECTED
    assert [g.name for g in out.gates] == ["data"] and not out.gates[0].passed
    assert out.run_id is None  # stopped before any training
    assert _champion(env) == env["v1"]


def test_errors_are_recorded_as_failed(tmp_path: Path) -> None:
    env = _env(tmp_path)
    out = _retrain(env, clean=env["clean"].drop(columns=["PM2.5"]))
    assert out.decision == pipeline.FAILED and out.reasons
    assert env["store"].read_retraining_events().iloc[0]["decision"] == pipeline.FAILED
