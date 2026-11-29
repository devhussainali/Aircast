"""MLflow registry lifecycle against a throwaway local backend: log -> register -> promote ->
load -> second version -> rollback, plus every refusal path."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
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
from aircast.features.build import TARGET, build_training_table, feature_columns
from aircast.models import registry
from aircast.models.train import TrainingResult, run_experiments
from tests.conftest import REAL_SAMPLE_DIR, ROOT

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> TrainingResult:
    """One small but REAL training run on the 3-week sample (shared by the module's tests)."""
    home = tmp_path_factory.mktemp("home")
    dcfg = load_data_config(ROOT / "configs" / "data.yaml", Settings(home=home))
    split = dcfg.split.model_copy(
        update={
            "train": ("2014-01-01", "2014-01-12"),
            "validation": ("2014-01-13", "2014-01-17"),
            "test": ("2014-01-18", "2014-01-21"),
            "replay": ("2014-02-01", "2014-02-28"),
        }
    )
    dcfg = dcfg.model_copy(update={"split": split})
    fcfg = load_feature_config(ROOT / "configs" / "features.yaml")
    m = load_model_config(ROOT / "configs" / "model.yaml")
    ridge = m.candidates["ridge"].model_copy(update={"n_iter": 0})
    mcfg = m.model_copy(
        update={
            "candidates": {"ridge": ridge},
            "min_skill_vs_persistence": -10.0,  # workflow test, not a quality test
            "min_event_recall_vs_persistence": 0.0,
        }
    )
    clean = preprocess(read_station_csvs(sorted(REAL_SAMPLE_DIR.glob("*.csv"))), dcfg)
    result = run_experiments(clean, dcfg, fcfg, mcfg)
    result.metadata["approved"] = True  # the gates themselves are tested in tests/model
    return result


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = Settings(home=tmp_path)
    registry.configure(s)
    return s


@pytest.fixture
def rcfg() -> RegistryConfig:
    return load_registry_config(ROOT / "configs" / "registry.yaml")


def _register(result: TrainingResult, rcfg: RegistryConfig, settings: Settings) -> str:
    run_id, model_uri = registry.log_training_run(result, rcfg, settings)
    return registry.register_version(run_id, model_uri, result.metadata, rcfg)


def _meta(mae: float, recall: float = 0.7, window: Any = ("a", "b"), **stations: float) -> dict:
    by_station = stations or {"A": mae, "B": mae}
    return {
        "approved": True,
        "eval_window": list(window),
        "test_metrics": {"mae": mae, "event_recall": recall, "mae_by_station": by_station},
    }


# ---------- promotion rules (pure logic) ----------


def test_first_approved_model_is_promoted(rcfg: RegistryConfig) -> None:
    assert registry.decide_promotion(_meta(40), None, rcfg).promote


def test_better_candidate_is_promoted(rcfg: RegistryConfig) -> None:
    d = registry.decide_promotion(_meta(38), _meta(40), rcfg)
    assert d.promote, d.reasons


def test_marginal_improvement_is_not_enough(rcfg: RegistryConfig) -> None:
    assert not registry.decide_promotion(_meta(39.5), _meta(40), rcfg).promote  # < 2% better


def test_different_eval_windows_never_auto_promote(rcfg: RegistryConfig) -> None:
    d = registry.decide_promotion(_meta(10, window=("x", "y")), _meta(40), rcfg)
    assert not d.promote and "windows differ" in d.reasons[0]


def test_recall_drop_blocks_promotion(rcfg: RegistryConfig) -> None:
    d = registry.decide_promotion(_meta(30, recall=0.5), _meta(40, recall=0.7), rcfg)
    assert not d.promote and any("recall" in r for r in d.reasons)


def test_single_station_degradation_blocks_promotion(rcfg: RegistryConfig) -> None:
    cand = _meta(35, A=20.0, B=50.0)  # better on average, but station B much worse
    champ = _meta(40, A=40.0, B=40.0)
    d = registry.decide_promotion(cand, champ, rcfg)
    assert not d.promote and any("stations" in r for r in d.reasons)


def test_unapproved_candidate_is_never_promoted(rcfg: RegistryConfig) -> None:
    m = _meta(1)
    m["approved"] = False
    assert not registry.decide_promotion(m, None, rcfg).promote


# ---------- registry lifecycle (real MLflow, local SQLite) ----------


def test_full_lifecycle(trained: TrainingResult, settings: Settings, rcfg: RegistryConfig) -> None:
    features = feature_columns(load_feature_config(ROOT / "configs" / "features.yaml"))

    v1 = _register(trained, rcfg, settings)
    info = registry.get_version(rcfg, version=v1)
    assert info is not None and info.approved
    assert rcfg.aliases.challenger in info.aliases
    assert info.tags["feature_schema_hash"] == registry.feature_schema_hash(features)

    registry.promote(v1, rcfg, "first model")
    model, loaded = registry.load_model(rcfg, features)
    assert loaded.version == v1
    X = trained.input_example
    np.testing.assert_allclose(model.predict(X), trained.model.predict(X))  # identical after load

    v2 = _register(trained, rcfg, settings)
    registry.promote(v2, rcfg, "second model")
    assert registry.get_version(rcfg, alias=rcfg.aliases.champion).version == v2
    assert registry.get_version(rcfg, alias=rcfg.aliases.previous).version == v1

    restored = registry.rollback(rcfg, "test rollback")
    assert restored == v1
    assert registry.get_version(rcfg, alias=rcfg.aliases.champion).version == v1
    assert registry.get_version(rcfg, alias=rcfg.aliases.previous) is None
    v2_info = registry.get_version(rcfg, version=v2)
    assert v2_info.tags["rollback_reason"] == "test rollback"

    rows = registry.list_versions(rcfg)
    assert [r["version"] for r in rows] == [int(v1), int(v2)]
    assert rows[1]["rolled_back"] is True
    assert rows[0]["aliases"] == rcfg.aliases.champion


def test_run_records_traceability_and_nested_candidates(
    trained: TrainingResult, settings: Settings, rcfg: RegistryConfig
) -> None:
    run_id, _ = registry.log_training_run(trained, rcfg, settings)
    run = MlflowClient().get_run(run_id)
    for key in ("git_commit", "git_dirty", "data_sha256", "feature_schema_hash", "approved"):
        assert key in run.data.tags
    assert "test_mae" in run.data.metrics and "val_mae" in run.data.metrics
    children = MlflowClient().search_runs(
        [run.info.experiment_id], filter_string=f"tags.mlflow.parentRunId = '{run_id}'"
    )
    assert {c.info.run_name for c in children} == {"persistence", "climatology", "ridge"}


def test_unapproved_run_is_not_registered(
    trained: TrainingResult, settings: Settings, rcfg: RegistryConfig
) -> None:
    rejected = copy.copy(trained)
    rejected.metadata = {**trained.metadata, "approved": False}
    run_id, model_uri = registry.log_training_run(rejected, rcfg, settings)
    with pytest.raises(registry.ModelRegistryError, match="quality gates"):
        registry.register_version(run_id, model_uri, rejected.metadata, rcfg)


def test_no_champion_means_load_fails(settings: Settings, rcfg: RegistryConfig) -> None:
    with pytest.raises(registry.ModelRegistryError, match="no model has alias"):
        registry.load_model(rcfg, ["station"])


def test_unapproved_or_mismatched_versions_are_refused(
    trained: TrainingResult, settings: Settings, rcfg: RegistryConfig
) -> None:
    features = list(trained.metadata["feature_columns"])
    v = _register(trained, rcfg, settings)
    registry.promote(v, rcfg, "x")

    with pytest.raises(registry.ModelRegistryError, match="feature schema"):
        registry.load_model(rcfg, [*features, "brand_new_feature"])  # code changed, model stale

    MlflowClient().set_model_version_tag(
        rcfg.registered_model_name, v, "validation_status", "rejected"
    )
    with pytest.raises(registry.ModelRegistryError, match="not approved"):
        registry.load_model(rcfg, features)
    with pytest.raises(registry.ModelRegistryError, match="not approved"):
        registry.promote(v, rcfg, "should fail")


def test_rollback_without_previous_fails(
    trained: TrainingResult, settings: Settings, rcfg: RegistryConfig
) -> None:
    registry.promote(_register(trained, rcfg, settings), rcfg, "only one")
    with pytest.raises(registry.ModelRegistryError, match="previous_champion"):
        registry.rollback(rcfg)


def test_input_example_is_real_rows(trained: TrainingResult) -> None:
    assert isinstance(trained.input_example, pd.DataFrame)
    assert set(trained.input_example["station"]) <= {"Dongsi", "Huairou"}


@pytest.mark.parametrize("family", ["ridge", "random_forest", "hist_gb", "hist_gb_mae"])
def test_every_candidate_family_can_be_logged_and_loaded(
    family: str, trained: TrainingResult, settings: Settings, rcfg: RegistryConfig
) -> None:
    """Catches serialization problems (e.g. skops trust lists) for EVERY model type we train,
    not only the one that happened to win."""
    from aircast.models.train import _build_candidate  # noqa: PLC0415

    fcfg = load_feature_config(ROOT / "configs" / "features.yaml")
    mcfg = load_model_config(ROOT / "configs" / "model.yaml")
    params = dict(mcfg.candidates[family].params)
    if "n_estimators" in params:
        params["n_estimators"] = 5
    if "max_iter" in params:
        params["max_iter"] = 10
    dcfg = load_data_config(ROOT / "configs" / "data.yaml", settings)
    clean = preprocess(read_station_csvs(sorted(REAL_SAMPLE_DIR.glob("*.csv"))), dcfg)
    table = build_training_table(clean, fcfg)  # the real 3-week sample
    X, y = table[feature_columns(fcfg)], table[TARGET]
    model = _build_candidate(family, params, fcfg, mcfg).fit(X, y)
    small = copy.copy(trained)
    small.model = model
    run_id, model_uri = registry.log_training_run(small, rcfg, settings)
    version = registry.register_version(run_id, model_uri, trained.metadata, rcfg)
    registry.promote(version, rcfg, f"{family} serialization test")
    loaded, _ = registry.load_model(rcfg, list(trained.metadata["feature_columns"]))
    np.testing.assert_allclose(loaded.predict(X), model.predict(X))
