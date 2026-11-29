"""Stage 3 — Preprocessing (cleaning).

Turns validated raw rows into a clean, hourly, per-station table:

1. Build a proper ``timestamp`` and drop the calendar/row-number columns.
2. Replace suspicious values (sensor caps such as PM2.5 = 999) with missing values.
3. Keep ``pm25_observed``: the cleaned *measured* PM2.5. This is the only column used to
   build training targets, so a model is never trained to predict an imputed number.
4. Fill gaps **causally** (carry the last observation forward for at most N hours).
   We deliberately do *not* interpolate, because interpolation looks at the next value —
   information from the future that the live API will never have. Using the same causal rule
   in training and serving avoids training/serving skew.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from aircast.config import NUMERIC_COLUMNS, TARGET_SOURCE, DataConfig
from aircast.data.validate import build_timestamp, suspicious_mask
from aircast.logging_utils import get_logger

log = get_logger(__name__)

OBSERVED_TARGET = "pm25_observed"
IMPUTED_FLAG = "pm25_imputed"
IMPUTABLE: tuple[str, ...] = (*NUMERIC_COLUMNS, "wd")


def impute_causal(
    df: pd.DataFrame, limit: int, columns: tuple[str, ...] = IMPUTABLE
) -> pd.DataFrame:
    """Carry each station's last observation forward for at most ``limit`` hours.

    Rows must be sorted by station and time. This is strictly causal: the value at time t only
    depends on values at or before t. (A rule like "only fill gaps shorter than 3h" sounds
    cleaner but is NOT causal — at time t you cannot know yet how long a gap will last.)
    The first ``limit`` hours of a long outage get filled, the rest stay missing.
    """
    out = df.copy()
    if limit == 0:
        return out
    grouped = out.groupby("station", sort=False)
    for col in columns:
        out[col] = grouped[col].ffill(limit=limit)
    return out


def preprocess(raw: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Clean the raw UCI table (calendar columns -> timestamp, then :func:`clean_frame`)."""
    df = raw.copy()
    df["timestamp"] = build_timestamp(df)
    df = df.drop(columns=[c for c in ("No", "year", "month", "day", "hour") if c in df.columns])
    return clean_frame(df, cfg)


def clean_frame(df: pd.DataFrame, cfg: DataConfig, verbose: bool = True) -> pd.DataFrame:
    """Cleaning shared by training (whole dataset) and the API (one request's window).

    Input: rows with ``station``, ``timestamp`` and the raw measurement columns.
    """
    df = df.copy()
    # Physically impossible values should not exist (validation blocks them), but be defensive.
    for col, (lo, hi) in cfg.validation.physical_ranges.items():
        df.loc[(df[col] < lo) | (df[col] > hi), col] = float("nan")

    masks = suspicious_mask(df, cfg)
    for col, m in masks.items():
        df.loc[m, col] = float("nan")
    if verbose:
        counts = {c: int(m.sum()) for c, m in masks.items()}
        log.info("suspicious values set to missing: %s", counts)

    df = df.sort_values(["station", "timestamp"], kind="stable").reset_index(drop=True)
    df[OBSERVED_TARGET] = df[TARGET_SOURCE]
    df = impute_causal(df, cfg.preprocess.max_ffill_hours)
    df[IMPUTED_FLAG] = df[OBSERVED_TARGET].isna() & df[TARGET_SOURCE].notna()
    df["station"] = df["station"].astype("string")
    df["wd"] = df["wd"].astype("string")
    cols = ["station", "timestamp", *NUMERIC_COLUMNS, "wd", OBSERVED_TARGET, IMPUTED_FLAG]
    return df[cols]


def save_clean(df: pd.DataFrame, cfg: DataConfig) -> Path:
    out_dir = cfg.paths.interim_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "clean.parquet"
    df.to_parquet(path, index=False)
    summary = {
        "rows": len(df),
        "stations": int(df["station"].nunique()),
        "start": str(df["timestamp"].min()),
        "end": str(df["timestamp"].max()),
        "missing_after_impute": {c: int(df[c].isna().sum()) for c in IMPUTABLE},
        "pm25_imputed_rows": int(df[IMPUTED_FLAG].sum()),
        "pm25_observed_missing": int(df[OBSERVED_TARGET].isna().sum()),
    }
    (out_dir / "preprocess_summary.json").write_text(json.dumps(summary, indent=2))
    return path
