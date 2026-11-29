"""Model tests on the REAL 3-week sample (fast enough for CI)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from aircast.config import (
    DataConfig,
    FeatureConfig,
    ModelConfig,
    load_feature_config,
    load_model_config,
)
from aircast.data.preprocess import preprocess
from aircast.features.build import TARGET, build_training_table, feature_columns
from aircast.models.baselines import ClimatologyRegressor, PersistenceRegressor
from aircast.models.evaluate import aqi_category, regression_metrics
from aircast.models.pipelines import build_estimator, expm1_clip
from aircast.models.train import (
    ExperimentResult,
    ModelQualityError,
    run_experiments,
    save_training_outputs,
    select_best,
)
from tests.conftest import ROOT


@pytest.fixture
def fcfg() -> FeatureConfig:
    return load_feature_config(ROOT / "configs" / "features.yaml")


@pytest.fixture
def small_mcfg() -> ModelConfig:
    """Real model config, shrunk so CI runs in seconds (fewer trees, tiny search)."""
    m = load_model_config(ROOT / "configs" / "model.yaml")
    c = dict(m.candidates)
    c["random_forest"] = c["random_forest"].model_copy(
        update={"params": {**c["random_forest"].params, "n_estimators": 20}, "n_iter": 0}
    )
    c["hist_gb"] = c["hist_gb"].model_copy(
        update={"params": {**c["hist_gb"].params, "max_iter": 100}, "n_iter": 2}
    )
    c["hist_gb_mae"] = c["hist_gb_mae"].model_copy(
        update={"params": {**c["hist_gb_mae"].params, "max_iter": 100}, "n_iter": 0}
    )
    # 3 weeks of data is far too little to beat persistence (we checked: it does not), so these
    # tests check the WORKFLOW, not model quality. The real bar applies to the full dataset.
    # model_copy skips validation on purpose: the config schema forbids negative values.
    return m.model_copy(
        update={
            "candidates": c,
            "min_skill_vs_persistence": -10.0,
            "min_event_recall_vs_persistence": 0.0,
        }
    )


@pytest.fixture
def sample_cfg(cfg: DataConfig) -> DataConfig:
    split = cfg.split.model_copy(
        update={
            "train": ("2014-01-01", "2014-01-12"),
            "validation": ("2014-01-13", "2014-01-17"),
            "test": ("2014-01-18", "2014-01-21"),
            "replay": ("2014-02-01", "2014-02-28"),
        }
    )
    return cfg.model_copy(update={"split": split})


@pytest.fixture
def clean(real_sample: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    return preprocess(real_sample, cfg)


def test_persistence_predicts_latest_observation() -> None:
    X = pd.DataFrame({"pm25_lag_0": [10.0, 200.0]})
    assert PersistenceRegressor().fit(X).predict(X).tolist() == [10.0, 200.0]


def test_climatology_falls_back_for_unseen_keys() -> None:
    X = pd.DataFrame({"station": ["A", "A"], "month": [1, 1], "hour": [0, 1]})
    m = ClimatologyRegressor().fit(X, [10.0, 30.0])
    unseen = pd.DataFrame({"station": ["A", "B"], "month": [2, 1], "hour": [1, 5]})
    assert m.predict(unseen).tolist() == [30.0, 20.0]  # station-hour mean, then global mean


def test_inverse_transform_never_negative() -> None:
    assert (expm1_clip(np.array([-5.0, -1.0, 0.0, 2.0])) >= 0).all()


def test_metrics_values() -> None:
    m = regression_metrics([10, 100, 200], [20, 90, 50], threshold=75, persistence_mae=100.0)
    assert m["mae"] == pytest.approx((10 + 10 + 150) / 3)
    assert m["event_recall"] == pytest.approx(0.5)  # 1 of 2 true events detected
    assert m["event_precision"] == pytest.approx(1.0)
    assert m["skill_vs_persistence"] == pytest.approx(1 - m["mae"] / 100)
    with pytest.raises(ValueError, match="NaN"):
        regression_metrics([1.0], [np.nan], threshold=75)


def test_aqi_categories_follow_hj633() -> None:
    cats = aqi_category(np.array([0, 35, 35.1, 75.5, 120, 151, 300])).astype(str).tolist()
    assert cats == ["Excellent", "Excellent", "Good", "Lightly polluted",
                    "Moderately polluted", "Heavily polluted", "Severely polluted"]  # fmt: skip


@pytest.mark.parametrize("name", ["ridge", "random_forest", "hist_gb"])
def test_each_candidate_fits_and_predicts_nonnegative(
    name: str, clean: pd.DataFrame, fcfg: FeatureConfig, small_mcfg: ModelConfig
) -> None:
    table = build_training_table(clean, fcfg)
    X, y = table[feature_columns(fcfg)], table[TARGET]
    est = build_estimator(name, small_mcfg.candidates[name].params, fcfg, 42, "log1p").fit(X, y)
    pred = est.predict(X)
    assert pred.shape == (len(X),)
    assert np.isfinite(pred).all() and (pred >= 0).all()


def test_unknown_station_is_rejected_by_pipeline(
    clean: pd.DataFrame, fcfg: FeatureConfig, small_mcfg: ModelConfig
) -> None:
    table = build_training_table(clean, fcfg)
    X, y = table[feature_columns(fcfg)], table[TARGET]
    est = build_estimator("ridge", {}, fcfg, 42, "log1p").fit(X, y)
    bad = X.head(2).copy()
    bad["station"] = "Atlantis"
    with pytest.raises(ValueError):
        est.predict(bad)


def test_training_is_reproducible(
    clean: pd.DataFrame, fcfg: FeatureConfig, small_mcfg: ModelConfig
) -> None:
    table = build_training_table(clean, fcfg)
    X, y = table[feature_columns(fcfg)], table[TARGET]
    params = small_mcfg.candidates["random_forest"].params
    a = build_estimator("random_forest", params, fcfg, 42, "log1p").fit(X, y).predict(X)
    b = build_estimator("random_forest", params, fcfg, 42, "log1p").fit(X, y).predict(X)
    # Multi-threaded tree building sums floats in varying order: identical up to ~1e-13.
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=0)


def test_run_experiments_end_to_end(
    clean: pd.DataFrame,
    sample_cfg: DataConfig,
    fcfg: FeatureConfig,
    small_mcfg: ModelConfig,
    tmp_path: Path,
) -> None:
    result = run_experiments(clean, sample_cfg, fcfg, small_mcfg)
    names = [r.name for r in result.experiments]
    assert names[:2] == ["persistence", "climatology"]
    assert set(names[2:]) == {"ridge", "random_forest", "hist_gb", "hist_gb_mae"}
    best_val = min(r.validation["mae"] for r in result.experiments if not r.is_baseline)
    assert result.metadata["validation_metrics"]["mae"] == best_val  # selection rule
    assert result.test is not None and "skill_vs_persistence" in result.test

    save_training_outputs(result, tmp_path / "model", tmp_path / "reports")
    loaded = joblib.load(tmp_path / "model" / "model.joblib")
    meta = json.loads((tmp_path / "model" / "metadata.json").read_text())
    table = build_training_table(clean, fcfg)
    X = table[feature_columns(fcfg)].head(50)
    np.testing.assert_allclose(loaded.predict(X), result.model.predict(X))  # save/load identical
    assert meta["feature_columns"] == feature_columns(fcfg)
    assert isinstance(meta["approved"], bool)
    assert (tmp_path / "reports" / "experiments.csv").exists()


def _result(name: str, mae: float, recall: float, skill: float, baseline: bool = False):
    v = {"mae": mae, "event_recall": recall, "skill_vs_persistence": skill}
    return ExperimentResult(name, {}, v, is_baseline=baseline)


def test_selection_prefers_lowest_mae_among_models_meeting_recall(small_mcfg: ModelConfig) -> None:
    mcfg = small_mcfg.model_copy(
        update={"min_event_recall_vs_persistence": 1.0, "min_skill_vs_persistence": 0.1}
    )
    results = [
        _result("persistence", 50, 0.5, 0.0, baseline=True),
        _result("low_mae_misses_events", 40, 0.3, 0.2),  # best MAE, but misses smog
        _result("balanced", 42, 0.6, 0.16),
        _result("worse", 45, 0.7, 0.10),
    ]
    assert select_best(results, mcfg).name == "balanced"
    results[2] = _result("balanced", 42, 0.4, 0.16)
    results[3] = _result("worse", 45, 0.45, 0.10)
    with pytest.raises(ModelQualityError, match="event recall"):
        select_best(results, mcfg)


def test_quality_gate_raises_when_no_model_beats_persistence(
    clean: pd.DataFrame, sample_cfg: DataConfig, fcfg: FeatureConfig, small_mcfg: ModelConfig
) -> None:
    impossible = small_mcfg.model_copy(update={"min_skill_vs_persistence": 0.99})
    with pytest.raises(ModelQualityError, match="skill"):
        run_experiments(clean, sample_cfg, fcfg, impossible, candidates=["ridge"])
