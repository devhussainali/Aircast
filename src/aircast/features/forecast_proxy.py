"""Weather-forecast PROXY — contains SYNTHETIC noise. Read this before trusting any metric.

Why this exists
---------------
Real 24-hour air-quality forecasts combine recent pollution with a *weather forecast* for the
next day (wind clearing the smog, rain washing it out, stagnant humid air trapping it). Our
diagnostics showed exactly this: without forecast weather the model barely beats "tomorrow =
today"; with it, skill rises from ~17% to ~45% on validation.

The UCI dataset contains no archived weather forecasts. So for training, evaluation and the
replay simulation we build a stand-in:

    forecast(t -> t+24)  =  weather OBSERVED at t+24  +  synthetic forecast error

* The observed part is real data.
* The noise is SYNTHETIC (fixed seed), sized like typical 24-hour weather-forecast errors
  (assumed values in ``configs/features.yaml``). Real forecast errors are larger in extreme
  weather and correlated over time; our independent noise is simpler, so reported accuracy is
  an **optimistic estimate** of what the system would achieve with a real weather service.

The live API does not use this module: callers send a real weather forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aircast.config import FeatureConfig
from aircast.features.build import KEYS, WIND_DEGREES, ensure_hourly_grid

SYNTHETIC = True
FORECAST_INPUTS = ["fc_TEMP", "fc_DEWP", "fc_PRES", "fc_WSPM", "fc_RAIN", "fc_wd_deg"]


def make_forecast_proxy(
    clean: pd.DataFrame, cfg: FeatureConfig, add_noise: bool = True
) -> pd.DataFrame:
    """Return one forecast row per (station, issue time t) describing the weather at t+horizon."""
    grid = ensure_hourly_grid(clean)
    h = cfg.horizon_hours
    g = grid.groupby("station", sort=False)
    out = grid[KEYS].copy()
    for col in ("TEMP", "DEWP", "PRES", "WSPM", "RAIN"):
        out[f"fc_{col}"] = g[col].shift(-h)
    deg = grid["wd"].map(WIND_DEGREES).astype("float64")
    out["fc_wd_deg"] = deg.groupby(grid["station"], sort=False).shift(-h)
    if not add_noise:
        return out

    n = cfg.forecast_weather.proxy_noise
    rng = np.random.default_rng(n.seed)
    size = len(out)
    out["fc_TEMP"] += rng.normal(0, n.temp_sd, size)
    out["fc_DEWP"] += rng.normal(0, n.dewp_sd, size)
    out["fc_DEWP"] = np.minimum(out["fc_DEWP"], out["fc_TEMP"])  # dew point cannot exceed temp
    out["fc_PRES"] += rng.normal(0, n.pres_sd, size)
    out["fc_WSPM"] = np.clip(out["fc_WSPM"] + rng.normal(0, n.wspm_sd, size), 0, None)
    out["fc_RAIN"] = out["fc_RAIN"] * rng.lognormal(0, n.rain_log_sd, size)
    out["fc_wd_deg"] = (out["fc_wd_deg"] + rng.normal(0, n.wind_dir_sd_deg, size)) % 360
    return out
