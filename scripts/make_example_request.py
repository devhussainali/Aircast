"""Build an example /predict request from REAL data (and print the truth 24 h later).

Observations are real UCI measurements. The forecast block comes from the forecast proxy
(observed weather at t+24 + SYNTHETIC noise), exactly as used in training.

Usage:
    PYTHONPATH=src uv run python scripts/make_example_request.py \
        --station Dongsi --issued "2016-12-19 12:00" --out examples/predict_request.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from aircast.config import load_data_config, load_feature_config
from aircast.data.ingest import load_raw
from aircast.features.forecast_proxy import make_forecast_proxy

COLS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]


def _clean(v: object) -> object:
    return None if isinstance(v, float) and math.isnan(v) else v


def build(station: str, issued: pd.Timestamp, hours: int) -> tuple[dict, float | None]:
    dcfg, fcfg = load_data_config(), load_feature_config()
    clean = pd.read_parquet(dcfg.paths.interim_dir / "clean.parquet")
    raw = load_raw(dcfg)
    raw["timestamp"] = pd.to_datetime(raw[["year", "month", "day", "hour"]])
    start = issued - pd.Timedelta(hours=hours - 1)
    win = raw[(raw["station"] == station) & raw["timestamp"].between(start, issued)]
    observations = [
        {
            "timestamp": row["timestamp"].isoformat(),
            **{c: _clean(row[c]) for c in COLS},
            "wd": None if pd.isna(row["wd"]) else str(row["wd"]),
        }
        for _, row in win.iterrows()
    ]
    one = clean[clean["station"] == station]
    proxy = make_forecast_proxy(one, fcfg).set_index("timestamp").loc[issued]
    forecast = {"TEMP": round(float(proxy.fc_TEMP), 2), "DEWP": round(float(proxy.fc_DEWP), 2),
                "PRES": round(float(proxy.fc_PRES), 2), "WSPM": round(float(proxy.fc_WSPM), 2),
                "RAIN": round(float(proxy.fc_RAIN), 2),
                "wind_dir_deg": round(float(proxy.fc_wd_deg), 1)}  # fmt: skip
    target = one.set_index("timestamp")["pm25_observed"].get(issued + pd.Timedelta(hours=24))
    truth = None if target is None or pd.isna(target) else float(target)
    return {"station": station, "observations": observations, "forecast": forecast}, truth


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--station", default="Dongsi")
    ap.add_argument("--issued", default="2016-12-19 12:00")
    ap.add_argument("--hours", type=int, default=48)
    ap.add_argument("--out", type=Path, default=Path("examples/predict_request.json"))
    args = ap.parse_args()
    req, truth = build(args.station, pd.Timestamp(args.issued), args.hours)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(req, indent=2))
    print(f"wrote {args.out} ({len(req['observations'])} observations)")
    print(f"measured PM2.5 24 h later (ground truth): {truth}")


if __name__ == "__main__":
    main()
