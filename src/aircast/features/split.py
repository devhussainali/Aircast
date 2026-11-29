"""Stage 5 — Leakage-safe, time-based train/validation/test/replay split.

A row belongs to a period only if BOTH its forecast time ``timestamp`` and its label time
``target_time`` fall inside that period. This automatically drops the last ``horizon`` hours
of each period — the *embargo* — whose labels would come from the next period.
"""

from __future__ import annotations

import pandas as pd

from aircast.config import FeatureConfig, SplitConfig
from aircast.features.build import TARGET_TIME

PERIODS = ("train", "validation", "test", "replay")


def _bounds(period: tuple[str, str]) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(period[0])
    end = pd.Timestamp(period[1]) + pd.Timedelta(hours=23)  # inclusive end date
    return start, end


def assign_period(table: pd.DataFrame, split: SplitConfig, fcfg: FeatureConfig) -> pd.Series:
    if split.embargo_hours < fcfg.horizon_hours:
        raise ValueError(
            f"embargo ({split.embargo_hours}h) must be >= forecast horizon ({fcfg.horizon_hours}h)"
        )
    period = pd.Series(pd.NA, index=table.index, dtype="string")
    for name, bounds in split.periods().items():
        start, end = _bounds(bounds)
        inside = table["timestamp"].between(start, end) & table[TARGET_TIME].between(start, end)
        # Extra embargo beyond the horizon, if configured.
        inside &= table["timestamp"] <= end - pd.Timedelta(hours=split.embargo_hours)
        period[inside] = name
    return period


def split_table(
    table: pd.DataFrame, split: SplitConfig, fcfg: FeatureConfig
) -> dict[str, pd.DataFrame]:
    """Return one frame per period, each sorted by time (required for TimeSeriesSplit)."""
    period = assign_period(table, split, fcfg)
    return {
        name: table[period == name].sort_values(["timestamp", "station"]).reset_index(drop=True)
        for name in PERIODS
    }
