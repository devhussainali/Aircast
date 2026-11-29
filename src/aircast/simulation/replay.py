"""Production replay: send the never-used replay year through the LIVE API, month by month.

What is real and what is simulated:
* REAL: every observation sent to the API, and every "ground truth" value, are measured UCI
  data from Mar 2016-Feb 2017. None of it was used for any modelling decision.
* SIMULATED: only the *timing*. A month of traffic is sent in minutes instead of a month,
  and the measured PM2.5 is written to ``ground_truth`` after the month's forecasts, mimicking
  the 24-hour delay before the truth is known.
* The weather-forecast block comes from the forecast proxy (observed weather at t+24 plus
  SYNTHETIC noise), the same as in training. See ``features/forecast_proxy.py``.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from aircast.config import NUMERIC_COLUMNS, DataConfig, FeatureConfig, MonitoringConfig
from aircast.data.ingest import load_raw
from aircast.data.preprocess import OBSERVED_TARGET
from aircast.features.forecast_proxy import make_forecast_proxy
from aircast.logging_utils import get_logger
from aircast.serving.prediction_store import PredictionStore

log = get_logger(__name__)


def month_bounds(month: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(f"{month}-01")
    end = start + pd.offsets.MonthEnd(1) + pd.Timedelta(hours=23)
    return start, end


def replay_months(dcfg: DataConfig) -> list[str]:
    start, end = (pd.Timestamp(d) for d in dcfg.split.replay)
    return [p.strftime("%Y-%m") for p in pd.period_range(start, end, freq="M")]


def _none(v: Any) -> Any:
    return None if isinstance(v, float) and math.isnan(v) else v


@dataclass
class ReplayResult:
    month: str
    attempted: int = 0
    succeeded: int = 0
    failed: Counter[str] = field(default_factory=Counter)
    skipped_no_forecast: int = 0
    truth_rows: int = 0
    seconds: float = 0.0
    model_versions: Counter[str] = field(default_factory=Counter)

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "failed": dict(self.failed),
                "model_versions": dict(self.model_versions)}  # fmt: skip


class Replayer:
    """Builds real API requests for any replay month and sends them to a running API."""

    def __init__(
        self,
        dcfg: DataConfig,
        fcfg: FeatureConfig,
        mcfg: MonitoringConfig,
        store: PredictionStore,
        api_url: str,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self.dcfg, self.fcfg, self.cfg, self.store = dcfg, fcfg, mcfg.replay, store
        self.api_url = api_url.rstrip("/")
        self._client = client  # injectable (tests pass FastAPI's TestClient)
        clean = pd.read_parquet(dcfg.paths.interim_dir / "clean.parquet")
        raw = load_raw(dcfg)
        raw["timestamp"] = pd.to_datetime(raw[["year", "month", "day", "hour"]])
        # Per-station, time-indexed raw records (what a real client would send).
        self._obs: dict[str, pd.DataFrame] = {
            str(s): g.set_index("timestamp").sort_index()[[*NUMERIC_COLUMNS, "wd"]]
            for s, g in raw.groupby("station")
        }
        self._proxy = make_forecast_proxy(clean, fcfg).set_index(["station", "timestamp"])
        self._truth = clean[["station", "timestamp", OBSERVED_TARGET]].rename(
            columns={OBSERVED_TARGET: "pm25"}
        )

    @classmethod
    def from_frames(
        cls,
        dcfg: DataConfig,
        fcfg: FeatureConfig,
        mcfg: MonitoringConfig,
        store: PredictionStore,
        api_url: str,
        *,
        observations: pd.DataFrame,
        forecast: pd.DataFrame,
        truth: pd.DataFrame,
    ) -> Replayer:
        """Build from pre-extracted tables (the dashboard bundle) instead of the full dataset.

        ``observations``: station, timestamp, raw numeric columns, wd. ``forecast``: the
        forecast-proxy rows (station, timestamp, fc_*). ``truth``: station, timestamp, pm25.
        """
        self = cls.__new__(cls)
        self.dcfg, self.fcfg, self.cfg, self.store = dcfg, fcfg, mcfg.replay, store
        self.api_url = api_url.rstrip("/")
        self._client = None
        self._obs = {
            str(s): g.set_index("timestamp").sort_index()[[*NUMERIC_COLUMNS, "wd"]]
            for s, g in observations.groupby("station")
        }
        self._proxy = forecast.set_index(["station", "timestamp"])
        self._truth = truth[["station", "timestamp", "pm25"]]
        return self

    def tables(self, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, pd.DataFrame]:
        """The slices needed to rebuild requests for issue times in [start, end]."""
        lo = start - pd.Timedelta(hours=self.cfg.history_hours)
        obs = pd.concat(
            [g.loc[lo:end].reset_index().assign(station=s) for s, g in self._obs.items()],
            ignore_index=True,
        )
        proxy = self._proxy.reset_index()
        proxy = proxy[proxy["timestamp"].between(start, end)]
        t = self._truth
        truth = t[t["timestamp"].between(start, end + pd.Timedelta(hours=self.fcfg.horizon_hours))]
        return {"observations": obs, "forecast": proxy.reset_index(drop=True),
                "truth": truth.reset_index(drop=True)}  # fmt: skip

    def stations(self) -> list[str]:
        return sorted(self._obs)

    def measured(self, station: str, ts: pd.Timestamp) -> float | None:
        """The real measured PM2.5 at ``ts`` (None if the sensor had no measurement)."""
        t = self._truth
        hit = t[(t["station"] == station) & (t["timestamp"] == ts)]["pm25"]
        return None if hit.empty or pd.isna(hit.iloc[0]) else float(hit.iloc[0])

    def build_request(self, station: str, issued: pd.Timestamp) -> dict[str, Any] | None:
        key = (station, issued)
        if key not in self._proxy.index:
            return None
        fc = self._proxy.loc[key]  # type: ignore[index]
        if pd.isna(fc[["fc_TEMP", "fc_DEWP", "fc_PRES", "fc_WSPM", "fc_wd_deg"]]).any():
            return None  # no weather 24 h later in the data -> no forecast to send
        start = issued - pd.Timedelta(hours=self.cfg.history_hours - 1)
        win = self._obs[station].loc[start:issued]
        observations = [
            {
                "timestamp": ts.isoformat(),
                **{c: _none(row[c]) for c in NUMERIC_COLUMNS},
                "wd": None if pd.isna(row["wd"]) else str(row["wd"]),
            }
            for ts, row in zip(win.index, win.to_dict(orient="records"), strict=True)
        ]
        return {
            "station": station,
            "observations": observations,
            "forecast": {
                "TEMP": float(fc["fc_TEMP"]), "DEWP": float(fc["fc_DEWP"]),
                "PRES": float(fc["fc_PRES"]), "WSPM": float(fc["fc_WSPM"]),
                "RAIN": float(0.0 if pd.isna(fc["fc_RAIN"]) else fc["fc_RAIN"]),
                "wind_dir_deg": float(fc["fc_wd_deg"]) % 360,
            },
        }  # fmt: skip

    def _send(
        self, client: httpx.Client, batch: list[dict[str, Any]], result: ReplayResult
    ) -> None:
        headers = {"X-AirCast-Source": self.cfg.source_tag}
        r = client.post(f"{self.api_url}/predict/batch", json={"items": batch}, headers=headers)
        if r.status_code == 200:
            preds = r.json()["predictions"]
            result.succeeded += len(preds)
            result.model_versions.update(p["model"]["version"] for p in preds)
            return
        # One invalid item rejects the whole batch: retry item by item to isolate failures.
        for item in batch:
            single = client.post(f"{self.api_url}/predict", json=item, headers=headers)
            if single.status_code == 200:
                result.succeeded += 1
                result.model_versions[single.json()["model"]["version"]] += 1
            else:
                result.failed[str(single.status_code)] += 1

    def replay_month(self, month: str) -> ReplayResult:
        start, end = month_bounds(month)
        lo, hi = (pd.Timestamp(d) for d in self.dcfg.split.replay)
        if start < lo or end > hi + pd.Timedelta(hours=23):
            raise ValueError(f"{month} is outside the replay period {self.dcfg.split.replay}")
        result = ReplayResult(month)
        t0 = time.perf_counter()
        issue_times = pd.date_range(start, end, freq=f"{self.cfg.issue_every_hours}h")
        batch: list[dict[str, Any]] = []
        context = (
            contextlib.nullcontext(self._client)
            if self._client is not None
            else httpx.Client(timeout=self.cfg.timeout_s)
        )
        with context as client:
            health = client.get(f"{self.api_url}/health")
            if health.status_code != 200:
                raise RuntimeError(f"API not ready: {health.status_code} {health.text[:200]}")
            for issued in issue_times:
                for station in sorted(self._obs):
                    req = self.build_request(station, issued)
                    if req is None:
                        result.skipped_no_forecast += 1
                        continue
                    result.attempted += 1
                    batch.append(req)
                    if len(batch) >= self.cfg.batch_size:
                        self._send(client, batch, result)
                        batch = []
            if batch:
                self._send(client, batch, result)

        # The measured truth "arrives": every hour of the month, plus the first day of the
        # next month (targets of the month's last forecasts).
        t = self._truth
        arrived = t[(t["timestamp"] >= start) & (t["timestamp"] <= end + pd.Timedelta(hours=24))]
        result.truth_rows = self.store.add_ground_truth(arrived)
        result.seconds = round(time.perf_counter() - t0, 1)
        log.info("replayed %s: %s", month, json.dumps(result.to_dict()))
        return result


def save_replay_result(result: ReplayResult, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "replay.json"
    path.write_text(json.dumps(result.to_dict(), indent=2))
    return path
