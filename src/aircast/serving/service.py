"""Model service: owns the loaded champion model and turns API requests into predictions.

Guarantees:
* Only the registry's ``champion`` is ever served, and only if approved and feature-compatible
  (enforced by ``registry.load_model``). With no such model the API answers 503.
* The champion alias is re-checked every ``model_refresh_seconds``. If someone promotes or
  rolls back, the API switches within that interval and never keeps serving a stale model
  without noticing. ``/health`` also reports a mismatch.
* Requests are cleaned and featurized by the SAME functions used in training.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from aircast.config import NUMERIC_COLUMNS, DataConfig, FeatureConfig, RegistryConfig, Settings
from aircast.data.preprocess import clean_frame
from aircast.features.build import build_features, feature_columns
from aircast.logging_utils import get_logger
from aircast.models import registry
from aircast.models.evaluate import aqi_category
from aircast.serving.schemas import PredictRequest

log = get_logger(__name__)

# Request field (Pydantic attribute) -> column name used by the data pipeline.
_OBS_COLUMNS = {
    "pm25": "PM2.5", "pm10": "PM10", "so2": "SO2", "no2": "NO2", "co": "CO", "o3": "O3",
    "temp": "TEMP", "pres": "PRES", "dewp": "DEWP", "rain": "RAIN", "wspm": "WSPM", "wd": "wd",
}  # fmt: skip


class ServiceUnavailableError(RuntimeError):
    """No approved model is loaded (maps to HTTP 503)."""


class InvalidRequestError(ValueError):
    """The request is well-formed but cannot be forecast (maps to HTTP 422)."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass
class Forecast:
    value: float
    issued_at: datetime
    target_time: datetime
    features: dict[str, Any]
    aqi_category: str
    alert: bool


class ModelService:
    def __init__(
        self, settings: Settings, dcfg: DataConfig, fcfg: FeatureConfig, rcfg: RegistryConfig
    ) -> None:
        self.settings, self.dcfg, self.fcfg, self.rcfg = settings, dcfg, fcfg, rcfg
        self.features = feature_columns(fcfg)
        self.model: Any = None
        self.info: registry.VersionInfo | None = None
        self.loaded_at: datetime | None = None
        self.load_error: str | None = None
        self._last_check = 0.0
        self._lock = threading.Lock()

    # ---------- model lifecycle ----------

    @property
    def min_history_hours(self) -> int:
        """Hours of observations a request needs so serving features equal training features:
        the longest lag/window (25 h) plus the forward-fill reach (3 h)."""
        return self.fcfg.min_history_hours + self.dcfg.preprocess.max_ffill_hours

    @property
    def ready(self) -> bool:
        return self.model is not None and self.info is not None

    def load(self) -> bool:
        """(Re)load the champion. On failure the previous model is dropped (fail closed)."""
        with self._lock:
            self._last_check = time.monotonic()
            try:
                registry.configure(self.settings)
                model, info = registry.load_model(self.rcfg, self.features)
            except Exception as exc:
                self.model, self.info, self.load_error = None, None, str(exc)
                log.error("model load failed: %s", exc)
                return False
            self.model, self.info, self.load_error = model, info, None
            self.loaded_at = datetime.now(UTC)
            log.info("serving %s version %s", self.rcfg.registered_model_name, info.version)
            return True

    def registry_champion_version(self) -> str | None:
        try:
            info = registry.get_version(self.rcfg, alias=self.rcfg.aliases.champion)
        except Exception:
            return None
        return info.version if info else None

    def maybe_refresh(self) -> None:
        interval = self.settings.model_refresh_seconds
        if interval <= 0 or time.monotonic() - self._last_check < interval:
            return
        self._last_check = time.monotonic()
        current = self.registry_champion_version()
        loaded = self.info.version if self.info else None
        if current != loaded:
            log.warning("champion changed in registry (%s -> %s); reloading", loaded, current)
            self.load()

    # ---------- prediction ----------

    def _validate_domain(self, req: PredictRequest) -> None:
        assert self.info is not None
        errors: list[str] = []
        stations = self.info.metadata.get("stations", [])
        if req.station not in stations:
            errors.append(f"unknown station {req.station!r}; known: {stations}")
        first, last = req.observations[0].timestamp, req.observations[-1].timestamp
        span = int((last - first).total_seconds() // 3600) + 1
        if span < self.min_history_hours:
            errors.append(
                f"need at least {self.min_history_hours} hours of observations ending at the "
                f"forecast issue time; got a span of {span} hours"
            )
        ranges = self.dcfg.validation.physical_ranges
        for obs in req.observations:
            for attr, col in _OBS_COLUMNS.items():
                value = getattr(obs, attr)
                if col in ranges and value is not None:
                    lo, hi = ranges[col]
                    if not lo <= value <= hi:
                        errors.append(f"{obs.timestamp} {col}={value} outside [{lo}, {hi}]")
        if errors:
            raise InvalidRequestError(errors[:20])

    def predict(self, req: PredictRequest) -> Forecast:
        self.maybe_refresh()
        model, info = self.model, self.info  # local refs: a concurrent reload cannot mix them
        if model is None or info is None:
            raise ServiceUnavailableError(self.load_error or "no approved model loaded")
        self._validate_domain(req)

        rows = [
            {"timestamp": o.timestamp, **{col: getattr(o, a) for a, col in _OBS_COLUMNS.items()}}
            for o in req.observations
        ]
        obs = pd.DataFrame(rows)
        obs["station"] = req.station
        for col in NUMERIC_COLUMNS:
            obs[col] = pd.to_numeric(obs[col], errors="coerce").astype("float64")
        obs["wd"] = obs["wd"].astype("string")
        obs["timestamp"] = pd.to_datetime(obs["timestamp"])
        clean = clean_frame(obs, self.dcfg, verbose=False)

        issued = pd.Timestamp(obs["timestamp"].max())
        fc = req.forecast
        forecast = pd.DataFrame(
            [{"station": req.station, "timestamp": issued, "fc_TEMP": fc.temp, "fc_DEWP": fc.dewp,
              "fc_PRES": fc.pres, "fc_WSPM": fc.wspm, "fc_RAIN": fc.rain,
              "fc_wd_deg": fc.wind_dir_deg}]
        )  # fmt: skip
        feats = build_features(clean, self.fcfg, forecast)
        row = feats[feats["timestamp"] == issued]
        missing = [c for c in self.fcfg.required_features if row[c].isna().any()]
        if missing:
            raise InvalidRequestError(
                [f"cannot forecast: required features missing at {issued} ({missing}). The latest "
                 f"PM2.5 must be measured within the last {self.dcfg.preprocess.max_ffill_hours} "
                 "hours and 24 h rolling values need at least 12 measured hours."]
            )  # fmt: skip
        X = row[self.features]
        value = float(np.asarray(model.predict(X), dtype="float64")[0])
        if not np.isfinite(value):
            raise RuntimeError("model returned a non-finite value")
        value = max(value, 0.0)
        record = {str(k): (None if pd.isna(v) else v) for k, v in X.iloc[0].to_dict().items()}
        return Forecast(
            value=value,
            issued_at=issued.to_pydatetime(),
            target_time=(issued + pd.Timedelta(hours=self.fcfg.horizon_hours)).to_pydatetime(),
            features=record,
            aqi_category=str(aqi_category(np.array([value])).iloc[0]),
            alert=value > self.fcfg.event_threshold,
        )
