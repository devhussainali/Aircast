"""Stage 4 — Feature engineering (SHARED by training and the serving API).

Golden rule: **a feature at time t may only use data observed at or before t.** Every feature
here is a backward-looking shift or rolling window computed per station, and a unit test
proves that changing future rows never changes past features.

The one deliberate exception is the **weather forecast** for t+horizon (``fc_*`` columns):
a forecast is *issued* at time t, so using it at t is legitimate. Callers supply it; in
training it comes from the clearly-labelled proxy in ``forecast_proxy.py``.

The target is PM2.5 measured ``horizon_hours`` after t, taken from the *measured-only*
column so the model is never trained to predict an imputed value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aircast.config import FeatureConfig
from aircast.data.preprocess import OBSERVED_TARGET

TARGET = "target_pm25"
TARGET_TIME = "target_time"
KEYS = ["station", "timestamp"]
CATEGORICAL_FEATURES = ["station"]

# Wind direction -> degrees (direction the wind blows FROM, clockwise from north).
WIND_DEGREES: dict[str, float] = {
    d: i * 22.5
    for i, d in enumerate(
        ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
         "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    )
}  # fmt: skip

FORECAST_FEATURES = [
    "fc_TEMP",
    "fc_DEWP",
    "fc_PRES",
    "fc_WSPM",
    "fc_RAIN",
    "fc_wind_u",
    "fc_wind_v",
    "fc_dewp_spread",
    "fc_pres_change",
    "fc_temp_change",
]

_BASE_NUMERIC = ["PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]


def numeric_feature_columns(cfg: FeatureConfig) -> list[str]:
    cols = [f"pm25_lag_{lag}" for lag in cfg.pm25_lags]
    cols += [f"pm25_roll_mean_{w}" for w in cfg.rolling_windows]
    cols += ["pm25_roll_std_24", "pm25_roll_max_24", "pm25_diff_24", "pm25_pm10_ratio"]
    cols += _BASE_NUMERIC
    cols += ["co_diff_24", "pres_diff_24", "temp_diff_24", "dewp_spread", "rain_sum_24"]
    cols += [
        "wd_sin",
        "wd_cos",
        "wind_u",
        "wind_v",
        f"wind_u_mean_{cfg.wind_rolling_hours}",
        f"wind_v_mean_{cfg.wind_rolling_hours}",
    ]
    cols += [
        "hour",
        "month",
        "dayofweek",
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
        "dow_sin",
        "dow_cos",
        "heating_season",
    ]
    if cfg.forecast_weather.enabled:
        cols += FORECAST_FEATURES
    return cols  # fmt: skip


def feature_columns(cfg: FeatureConfig) -> list[str]:
    return CATEGORICAL_FEATURES + numeric_feature_columns(cfg)


def ensure_hourly_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex every station onto a complete hourly grid (missing hours become NaN rows).

    Shifts like ``shift(24)`` mean "24 rows back"; they only mean "24 hours back" if no row is
    missing. Training data is already complete, but API callers might skip an hour.
    """
    parts = []
    for station, group in df.groupby("station", sort=True):
        g = group.drop_duplicates("timestamp", keep="last").set_index("timestamp").sort_index()
        full = pd.date_range(g.index.min(), g.index.max(), freq="h", name="timestamp")
        g = g.reindex(full)
        g["station"] = station
        parts.append(g.reset_index())
    out = pd.concat(parts, ignore_index=True)
    out["station"] = out["station"].astype("string")
    return out


def _cyclical(values: pd.Series, period: float) -> tuple[pd.Series, pd.Series]:
    angle = 2 * np.pi * values / period
    return np.sin(angle), np.cos(angle)


def _heating(ts: pd.Series, cfg: FeatureConfig) -> pd.Series:
    md = ts.dt.month * 100 + ts.dt.day
    start = int(cfg.heating_season.start_month_day.replace("-", ""))
    end = int(cfg.heating_season.end_month_day.replace("-", ""))
    flag: pd.Series = ((md >= start) | (md <= end)).astype("int8")
    return flag


def _add_forecast_features(out: pd.DataFrame, forecast: pd.DataFrame) -> pd.DataFrame:
    """Join forecast inputs (keyed by station + issue time t) and derive forecast features."""
    fc = forecast[[*KEYS, "fc_TEMP", "fc_DEWP", "fc_PRES", "fc_WSPM", "fc_RAIN", "fc_wd_deg"]]
    fc = fc.astype({"station": "string"})
    out = out.merge(fc, on=KEYS, how="left", validate="one_to_one")
    rad = np.deg2rad(out["fc_wd_deg"])
    out["fc_wind_u"] = -out["fc_WSPM"] * np.sin(rad)
    out["fc_wind_v"] = -out["fc_WSPM"] * np.cos(rad)
    out["fc_dewp_spread"] = out["fc_TEMP"] - out["fc_DEWP"]
    out["fc_pres_change"] = out["fc_PRES"] - out["PRES"]  # pressure rising = clearing weather
    out["fc_temp_change"] = out["fc_TEMP"] - out["TEMP"]
    return out


def build_features(
    clean: pd.DataFrame, cfg: FeatureConfig, forecast: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Compute features for every row.

    ``clean``: preprocessed observations (station, timestamp, pollutant and weather columns).
    ``forecast``: weather forecast for t+horizon per (station, t); required when
    ``forecast_weather.enabled``.
    """
    if cfg.forecast_weather.enabled and forecast is None:
        raise ValueError("forecast_weather is enabled: a forecast frame must be provided")
    df = ensure_hourly_grid(clean)
    g = df.groupby("station", sort=False)
    pm = g["PM2.5"]
    out = df[KEYS].copy()

    for lag in cfg.pm25_lags:
        out[f"pm25_lag_{lag}"] = pm.shift(lag)
    for w in cfg.rolling_windows:
        out[f"pm25_roll_mean_{w}"] = pm.transform(
            lambda s, w=w: s.rolling(w, min_periods=w // 2).mean()
        )
    out["pm25_roll_std_24"] = pm.transform(lambda s: s.rolling(24, min_periods=12).std())
    out["pm25_roll_max_24"] = pm.transform(lambda s: s.rolling(24, min_periods=12).max())
    out["pm25_diff_24"] = df["PM2.5"] - pm.shift(24)
    out["pm25_pm10_ratio"] = df["PM2.5"] / df["PM10"].where(df["PM10"] > 0)

    for col in _BASE_NUMERIC:
        out[col] = df[col]
    out["co_diff_24"] = df["CO"] - g["CO"].shift(24)
    out["pres_diff_24"] = df["PRES"] - g["PRES"].shift(24)
    out["temp_diff_24"] = df["TEMP"] - g["TEMP"].shift(24)
    out["dewp_spread"] = df["TEMP"] - df["DEWP"]  # small spread = humid, stagnant air
    out["rain_sum_24"] = g["RAIN"].transform(lambda s: s.rolling(24, min_periods=12).sum())

    deg = df["wd"].map(WIND_DEGREES).astype("float64")
    rad = np.deg2rad(deg)
    out["wd_sin"], out["wd_cos"] = np.sin(rad), np.cos(rad)
    # Meteorological convention: u/v point where the wind blows TO.
    out["wind_u"] = -df["WSPM"] * np.sin(rad)
    out["wind_v"] = -df["WSPM"] * np.cos(rad)
    wr = cfg.wind_rolling_hours
    for comp in ("u", "v"):
        out[f"wind_{comp}_mean_{wr}"] = out.groupby("station", sort=False)[
            f"wind_{comp}"
        ].transform(lambda s, wr=wr: s.rolling(wr, min_periods=1).mean())

    ts = out["timestamp"]
    out["hour"], out["month"], out["dayofweek"] = ts.dt.hour, ts.dt.month, ts.dt.day_of_week
    out["hour_sin"], out["hour_cos"] = _cyclical(out["hour"], 24)
    out["month_sin"], out["month_cos"] = _cyclical(out["month"] - 1, 12)
    out["dow_sin"], out["dow_cos"] = _cyclical(out["dayofweek"], 7)
    out["heating_season"] = _heating(ts, cfg)

    if OBSERVED_TARGET in df.columns:  # training data carries the measured-only column
        out[OBSERVED_TARGET] = df[OBSERVED_TARGET]
    if cfg.forecast_weather.enabled and forecast is not None:
        out = _add_forecast_features(out, forecast)
    return out[
        [
            *KEYS,
            *numeric_feature_columns(cfg),
            *([OBSERVED_TARGET] if OBSERVED_TARGET in df else []),
        ]
    ]


def add_target(features: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Attach the label: measured PM2.5 ``horizon`` hours later at the same station."""
    out = features.copy()
    h = cfg.horizon_hours
    out[TARGET] = out.groupby("station", sort=False)[OBSERVED_TARGET].shift(-h)
    out[TARGET_TIME] = out["timestamp"] + pd.Timedelta(hours=h)
    return out


def usable_rows(df: pd.DataFrame, cfg: FeatureConfig, need_target: bool = True) -> pd.Series:
    """Rows with all required features (and a measured target, for training)."""
    mask = df[cfg.required_features].notna().all(axis=1)
    if need_target:
        mask &= df[TARGET].notna()
    return mask


def build_training_table(
    clean: pd.DataFrame, cfg: FeatureConfig, forecast: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Features + target for every usable row.

    If forecasts are enabled and none are given, the SYNTHETIC-noise proxy is generated.
    """
    if cfg.forecast_weather.enabled and forecast is None:
        from aircast.features.forecast_proxy import make_forecast_proxy  # noqa: PLC0415

        forecast = make_forecast_proxy(clean, cfg)
    table = add_target(build_features(clean, cfg, forecast), cfg)
    return table[usable_rows(table, cfg)].reset_index(drop=True)
