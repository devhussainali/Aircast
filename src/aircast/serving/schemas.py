"""API request/response contracts (Pydantic).

Pydantic checks the *shape* of every request before our code sees it: types, required
fields and basic bounds. Wrong input gets a clear HTTP 422 instead of a crash or, worse, a
silently wrong prediction. Domain rules that come from config (physical ranges, known
stations, history length) are checked in ``service.py``.
"""

from __future__ import annotations

import itertools
import math
from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

BEIJING = ZoneInfo("Asia/Shanghai")

WindDirection = Literal[
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
]  # fmt: skip


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class Observation(_Base):
    """One hourly measurement at the station. Missing sensor values may be null."""

    timestamp: datetime = Field(description="Beijing local time, on the hour")
    pm25: float | None = Field(None, alias="PM2.5", ge=0)
    pm10: float | None = Field(None, alias="PM10", ge=0)
    so2: float | None = Field(None, alias="SO2", ge=0)
    no2: float | None = Field(None, alias="NO2", ge=0)
    co: float | None = Field(None, alias="CO", ge=0)
    o3: float | None = Field(None, alias="O3", ge=0)
    temp: float | None = Field(None, alias="TEMP")
    pres: float | None = Field(None, alias="PRES")
    dewp: float | None = Field(None, alias="DEWP")
    rain: float | None = Field(None, alias="RAIN", ge=0)
    wd: WindDirection | None = None
    wspm: float | None = Field(None, alias="WSPM", ge=0)

    @field_validator("timestamp")
    @classmethod
    def _on_the_hour(cls, v: datetime) -> datetime:
        if v.minute or v.second or v.microsecond:
            raise ValueError("timestamps must be on the hour (e.g. 2016-03-01T13:00:00)")
        # The dataset uses Beijing local time without a zone. Zone-aware inputs are converted.
        if v.tzinfo is not None:
            v = v.astimezone(BEIJING).replace(tzinfo=None)
        return v


class WeatherForecast(_Base):
    """Weather forecast for the TARGET time (24 h after the last observation)."""

    temp: float = Field(alias="TEMP", ge=-40, le=50, description="degC")
    dewp: float = Field(alias="DEWP", ge=-60, le=40, description="degC")
    pres: float = Field(alias="PRES", ge=900, le=1100, description="hPa")
    wspm: float = Field(alias="WSPM", ge=0, le=50, description="m/s")
    rain: float = Field(0.0, alias="RAIN", ge=0, le=200, description="mm in that hour")
    wind_dir_deg: float = Field(ge=0, lt=360, description="direction wind blows FROM, degrees")

    @model_validator(mode="after")
    def _dewpoint(self) -> WeatherForecast:
        if self.dewp > self.temp:
            raise ValueError("dew point cannot exceed temperature")
        return self


class PredictRequest(_Base):
    station: str = Field(examples=["Dongsi"])
    observations: list[Observation] = Field(min_length=1, max_length=24 * 7)
    forecast: WeatherForecast

    @model_validator(mode="after")
    def _ordered_unique_hours(self) -> PredictRequest:
        ts = [o.timestamp for o in self.observations]
        if any(b <= a for a, b in itertools.pairwise(ts)):
            raise ValueError("observations must be strictly increasing in time (no duplicates)")
        return self


class BatchPredictRequest(_Base):
    items: list[PredictRequest] = Field(min_length=1, max_length=100)


class ModelRef(_Base):
    name: str
    version: str
    alias: str


class PredictResponse(_Base):
    prediction_id: str
    station: str
    issued_at: datetime = Field(description="time of the last observation used")
    target_time: datetime
    pm25_forecast: float = Field(ge=0, description="ug/m3")
    aqi_category: str
    high_pollution_alert: bool
    event_threshold: float
    model: ModelRef

    @field_validator("pm25_forecast")
    @classmethod
    def _finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("model produced a non-finite prediction")
        return v


class BatchPredictResponse(_Base):
    predictions: list[PredictResponse]


class HealthResponse(_Base):
    status: Literal["ok", "degraded", "unavailable"]
    model_loaded: bool
    model_version: str | None = None
    registry_champion_version: str | None = None
    database_ok: bool
    detail: str | None = None


class ModelInfoResponse(_Base):
    name: str
    version: str
    alias: str
    model_family: str
    run_id: str
    loaded_at: datetime
    train_window: list[str]
    eval_window: list[str] | None
    horizon_hours: int
    event_threshold: float
    stations: list[str]
    n_features: int
    feature_columns: list[str]
    validation_metrics: dict[str, float]
    test_metrics: dict[str, float]
    tags: dict[str, str]
    min_history_hours: int
