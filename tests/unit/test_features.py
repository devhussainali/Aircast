"""Feature engineering tests. The most important one: no feature may look into the future."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aircast.config import DataConfig, FeatureConfig, load_feature_config
from aircast.data.preprocess import OBSERVED_TARGET, preprocess
from aircast.features.build import (
    TARGET,
    TARGET_TIME,
    WIND_DEGREES,
    add_target,
    build_features,
    build_training_table,
    ensure_hourly_grid,
    feature_columns,
    numeric_feature_columns,
)
from aircast.features.forecast_proxy import FORECAST_INPUTS, SYNTHETIC, make_forecast_proxy
from aircast.features.split import assign_period, split_table
from tests.conftest import ROOT


@pytest.fixture
def fcfg() -> FeatureConfig:
    return load_feature_config(ROOT / "configs" / "features.yaml")


@pytest.fixture
def clean(real_sample: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    return preprocess(real_sample, cfg)


@pytest.fixture
def fc(clean: pd.DataFrame, fcfg: FeatureConfig) -> pd.DataFrame:
    return make_forecast_proxy(clean, fcfg)


def test_feature_columns_are_complete_and_unique(
    clean: pd.DataFrame, fcfg: FeatureConfig, fc: pd.DataFrame
) -> None:
    feats = build_features(clean, fcfg, fc)
    cols = feature_columns(fcfg)
    assert len(cols) == len(set(cols))
    assert set(cols) <= set(feats.columns)
    assert fcfg.min_history_hours == 25


def test_no_lookahead_changing_future_never_changes_past(
    clean: pd.DataFrame, fcfg: FeatureConfig, fc: pd.DataFrame
) -> None:
    """Corrupt every value after a cut-off; all features up to the cut-off must be identical."""
    cutoff = pd.Timestamp("2014-01-10 12:00")
    future = clean["timestamp"] > cutoff
    altered = clean.copy()
    numeric = [c for c in clean.columns if clean[c].dtype == "float64"]
    altered.loc[future, numeric] = altered.loc[future, numeric] * 7 + 100  # SYNTHETIC change
    altered.loc[future, "wd"] = "N"

    # Same forecast frame for both: here we test the OBSERVATION features only.
    a = build_features(clean, fcfg, fc)
    b = build_features(altered, fcfg, fc)
    past = a["timestamp"] <= cutoff
    pd.testing.assert_frame_equal(
        a.loc[past, numeric_feature_columns(fcfg)], b.loc[past, numeric_feature_columns(fcfg)]
    )


def test_lag_features_are_aligned(
    clean: pd.DataFrame, fcfg: FeatureConfig, fc: pd.DataFrame
) -> None:
    feats = build_features(clean, fcfg, fc)
    one = feats[feats["station"] == "Dongsi"].reset_index(drop=True)
    src = clean[clean["station"] == "Dongsi"].reset_index(drop=True)
    i = 100
    assert one.loc[i, "pm25_lag_0"] == src.loc[i, "PM2.5"] or np.isnan(src.loc[i, "PM2.5"])
    assert one.loc[i, "pm25_lag_24"] == src.loc[i - 24, "PM2.5"] or np.isnan(
        src.loc[i - 24, "PM2.5"]
    )


def test_target_is_measured_value_horizon_hours_later(
    clean: pd.DataFrame, fcfg: FeatureConfig, fc: pd.DataFrame
) -> None:
    t = add_target(build_features(clean, fcfg, fc), fcfg)
    one = t[t["station"] == "Huairou"].set_index("timestamp")
    ts = pd.Timestamp("2014-01-05 08:00")
    later = ts + pd.Timedelta(hours=fcfg.horizon_hours)
    assert one.loc[ts, TARGET_TIME] == later
    expected = one.loc[later, OBSERVED_TARGET]
    assert one.loc[ts, TARGET] == expected or (np.isnan(expected) and np.isnan(one.loc[ts, TARGET]))


def test_target_never_crosses_stations(
    clean: pd.DataFrame, fcfg: FeatureConfig, fc: pd.DataFrame
) -> None:
    t = add_target(build_features(clean, fcfg, fc), fcfg)
    last_hours = t.groupby("station").tail(fcfg.horizon_hours)
    assert last_hours[TARGET].isna().all()  # no "future" exists for the final 24h of a station


def test_training_table_excludes_rows_without_target_or_core_features(
    clean: pd.DataFrame, fcfg: FeatureConfig
) -> None:
    table = build_training_table(clean, fcfg)
    assert table[TARGET].notna().all()
    assert table[fcfg.required_features].notna().all().all()
    assert len(table) < len(clean)


def test_wind_encoding() -> None:
    assert len(WIND_DEGREES) == 16
    assert WIND_DEGREES["N"] == 0 and WIND_DEGREES["E"] == 90 and WIND_DEGREES["S"] == 180


def test_north_wind_blows_south(clean: pd.DataFrame, fcfg: FeatureConfig) -> None:
    df = clean.copy()
    df["wd"], df["WSPM"] = "N", 2.0
    feats = build_features(df, fcfg, make_forecast_proxy(df, fcfg))
    assert np.allclose(feats["wind_v"], -2.0) and np.allclose(feats["wind_u"], 0.0, atol=1e-9)


def test_heating_season_flag(clean: pd.DataFrame, fcfg: FeatureConfig, fc: pd.DataFrame) -> None:
    feats = build_features(clean, fcfg, fc)
    assert feats["heating_season"].eq(1).all()  # January is always heating season


def test_missing_hour_rows_are_restored_as_nan(
    clean: pd.DataFrame, fcfg: FeatureConfig, fc: pd.DataFrame
) -> None:
    gappy = clean.drop(index=clean.index[200:203])  # SYNTHETIC: an API client skipped 3 hours
    grid = ensure_hourly_grid(gappy)
    assert len(grid) == len(clean)
    feats = build_features(gappy, fcfg, fc)
    reference = build_features(clean, fcfg, fc)
    # lag_24 must still mean "24 HOURS ago", not "24 rows ago"
    key = ["station", "timestamp"]
    merged = reference[[*key, "pm25_lag_24"]].merge(feats[[*key, "pm25_lag_24"]], on=key)
    bad_window = merged["timestamp"].between(
        clean.loc[200, "timestamp"], clean.loc[202, "timestamp"] + pd.Timedelta(hours=24)
    )
    ok = merged[~bad_window]
    pd.testing.assert_series_equal(
        ok["pm25_lag_24_x"], ok["pm25_lag_24_y"], check_names=False, check_index=False
    )


def test_split_has_embargo_and_no_overlap(
    clean: pd.DataFrame, fcfg: FeatureConfig, cfg: DataConfig
) -> None:
    split = cfg.split.model_copy(
        update={
            "train": ("2014-01-01", "2014-01-10"),
            "validation": ("2014-01-11", "2014-01-16"),
            "test": ("2014-01-17", "2014-01-21"),
            "replay": ("2014-02-01", "2014-02-28"),
        }
    )
    table = build_training_table(clean, fcfg)
    parts = split_table(table, split, fcfg)
    for name, part in parts.items():
        if part.empty:
            continue
        start, end = (pd.Timestamp(d) for d in getattr(split, name))
        end += pd.Timedelta(hours=23)
        assert part["timestamp"].min() >= start
        assert part[TARGET_TIME].max() <= end  # label never leaks into the next period
        assert part["timestamp"].is_monotonic_increasing
    tr, va = parts["train"], parts["validation"]
    assert tr["timestamp"].max() < va["timestamp"].min()
    assert tr[TARGET_TIME].max() < va["timestamp"].min() + pd.Timedelta(hours=24)


def test_embargo_shorter_than_horizon_is_rejected(
    clean: pd.DataFrame, fcfg: FeatureConfig, cfg: DataConfig
) -> None:
    split = cfg.split.model_copy(update={"embargo_hours": 6})
    with pytest.raises(ValueError, match="embargo"):
        assign_period(build_training_table(clean, fcfg), split, fcfg)


def test_forecast_proxy_is_labelled_synthetic_and_reproducible(
    clean: pd.DataFrame, fcfg: FeatureConfig
) -> None:
    assert SYNTHETIC is True
    a, b = make_forecast_proxy(clean, fcfg), make_forecast_proxy(clean, fcfg)
    pd.testing.assert_frame_equal(a, b)  # fixed seed
    assert set(FORECAST_INPUTS) <= set(a.columns)


def test_forecast_proxy_without_noise_is_observed_weather_24h_later(
    clean: pd.DataFrame, fcfg: FeatureConfig
) -> None:
    exact = make_forecast_proxy(clean, fcfg, add_noise=False).set_index(["station", "timestamp"])
    obs = clean.set_index(["station", "timestamp"])
    t = pd.Timestamp("2014-01-05 08:00")
    later = t + pd.Timedelta(hours=fcfg.horizon_hours)
    assert exact.loc[("Dongsi", t), "fc_TEMP"] == obs.loc[("Dongsi", later), "TEMP"]
    noisy = make_forecast_proxy(clean, fcfg).set_index(["station", "timestamp"])
    diff = (noisy["fc_TEMP"] - exact["fc_TEMP"]).dropna()
    assert 1.0 < diff.std() < 2.0  # matches the configured 1.5 degC forecast error
    assert (noisy["fc_WSPM"].dropna() >= 0).all()
    known = noisy.dropna(subset=["fc_DEWP", "fc_TEMP"])  # last 24h have no "tomorrow" (NaN)
    assert len(known) > 0.9 * len(noisy)
    assert (known["fc_DEWP"] <= known["fc_TEMP"]).all()


def test_future_pm25_never_leaks_into_features(clean: pd.DataFrame, fcfg: FeatureConfig) -> None:
    """The forecast may use future WEATHER (that is what a forecast is) — never future PM2.5."""
    cutoff = pd.Timestamp("2014-01-10 12:00")
    altered = clean.copy()
    future = altered["timestamp"] > cutoff
    altered.loc[future, ["PM2.5", "pm25_observed"]] *= 5  # SYNTHETIC change to the target only
    a = build_features(clean, fcfg, make_forecast_proxy(clean, fcfg))
    b = build_features(altered, fcfg, make_forecast_proxy(altered, fcfg))
    past = a["timestamp"] <= cutoff
    cols = numeric_feature_columns(fcfg)
    pd.testing.assert_frame_equal(a.loc[past, cols], b.loc[past, cols])


def test_forecast_required_when_enabled(clean: pd.DataFrame, fcfg: FeatureConfig) -> None:
    with pytest.raises(ValueError, match="forecast"):
        build_features(clean, fcfg)
