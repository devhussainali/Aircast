from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aircast.config import DataConfig
from aircast.data.preprocess import IMPUTED_FLAG, OBSERVED_TARGET, impute_causal, preprocess
from tests.fixtures import synthetic


def _series_frame(values: list[float], station: str = "A") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station": station,
            "timestamp": pd.date_range("2014-01-01", periods=len(values), freq="h"),
            "PM2.5": values,
        }
    )


def test_ffill_respects_limit() -> None:
    nan = np.nan
    df = _series_frame([10, nan, nan, nan, nan, nan, 20])
    out = impute_causal(df, limit=3, columns=("PM2.5",))
    assert out["PM2.5"].tolist()[:4] == [10, 10, 10, 10]
    assert out["PM2.5"].iloc[4:6].isna().all()  # hours 4-5 of the outage stay missing


def test_ffill_never_crosses_station_boundary() -> None:
    df = pd.concat([_series_frame([1.0, 2.0], "A"), _series_frame([np.nan, 5.0], "B")])
    out = impute_causal(df.reset_index(drop=True), limit=3, columns=("PM2.5",))
    assert np.isnan(out.loc[2, "PM2.5"])  # B's first hour must not inherit A's last value


def test_imputation_is_causal() -> None:
    """Changing FUTURE values must not change any earlier imputed value."""
    base = _series_frame([5, np.nan, np.nan, 7, np.nan, 9, 11])
    changed = base.copy()
    changed.loc[3:, "PM2.5"] = [700, np.nan, 900, 1100]
    a = impute_causal(base, 3, ("PM2.5",))["PM2.5"].iloc[:3]
    b = impute_causal(changed, 3, ("PM2.5",))["PM2.5"].iloc[:3]
    pd.testing.assert_series_equal(a, b)


def test_preprocess_output_contract(real_sample: pd.DataFrame, cfg: DataConfig) -> None:
    out = preprocess(real_sample, cfg)
    assert len(out) == len(real_sample)
    assert {"timestamp", "station", OBSERVED_TARGET, IMPUTED_FLAG} <= set(out.columns)
    assert not {"No", "year", "month", "day", "hour"} & set(out.columns)
    assert out["timestamp"].is_monotonic_increasing is False  # two stations stacked
    for _, g in out.groupby("station"):
        assert g["timestamp"].is_monotonic_increasing
        assert g["timestamp"].diff().dropna().eq(pd.Timedelta(hours=1)).all()


def test_sentinels_become_missing_and_are_never_targets(
    real_sample: pd.DataFrame, cfg: DataConfig
) -> None:
    df = synthetic.set_values(real_sample, "PM2.5", 999.0, slice(50, 51))
    out = preprocess(df, cfg)
    row = out[
        (out["station"] == df.loc[50, "station"])
        & (out["timestamp"] == pd.Timestamp(2014, 1, 1) + pd.Timedelta(hours=50))
    ]
    assert row[OBSERVED_TARGET].isna().all()  # never used as a training target
    assert row[IMPUTED_FLAG].all()  # but the feature column was forward-filled
    assert (out["PM2.5"] < 999).all()


def test_imputed_flag_matches_observed_vs_filled(
    real_sample: pd.DataFrame, cfg: DataConfig
) -> None:
    out = preprocess(real_sample, cfg)
    expected = out[OBSERVED_TARGET].isna() & out["PM2.5"].notna()
    pd.testing.assert_series_equal(out[IMPUTED_FLAG], expected, check_names=False)
    assert out[IMPUTED_FLAG].sum() > 0  # the real sample has short gaps


@pytest.mark.parametrize("limit", [0, 1, 3])
def test_more_imputation_never_adds_missing(
    real_sample: pd.DataFrame, cfg: DataConfig, limit: int
) -> None:
    pre = cfg.preprocess.model_copy(update={"max_ffill_hours": limit})
    out = preprocess(real_sample, cfg.model_copy(update={"preprocess": pre}))
    assert out["PM2.5"].isna().sum() <= real_sample["PM2.5"].isna().sum()
