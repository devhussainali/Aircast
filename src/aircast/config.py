"""Typed configuration loading.

Two kinds of configuration:

* **Settings** come from environment variables (prefix ``AIRCAST_``) or a ``.env`` file. They
  describe *where* things run (paths, URLs, tokens). Secrets only ever live here.
* **Project configs** are version-controlled YAML files in ``configs/``. They describe *what*
  the pipeline does (data source, thresholds, split dates). Pydantic validates them on load,
  so a typo in a YAML file fails loudly instead of silently changing behaviour.
"""

from __future__ import annotations

import itertools
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Columns as they appear in the raw UCI CSV files.
POLLUTANTS: tuple[str, ...] = ("PM2.5", "PM10", "SO2", "NO2", "CO", "O3")
WEATHER: tuple[str, ...] = ("TEMP", "PRES", "DEWP", "RAIN", "WSPM")
NUMERIC_COLUMNS: tuple[str, ...] = POLLUTANTS + WEATHER
TARGET_SOURCE = "PM2.5"


class Settings(BaseSettings):
    """Runtime settings read from the environment."""

    model_config = SettingsConfigDict(env_prefix="AIRCAST_", env_file=".env", extra="ignore")

    home: Path = Field(default_factory=Path.cwd, description="Project root directory")
    config_dir: Path | None = None
    # MLflow tracking server / backend store. Default: a local SQLite file in the project.
    # In Docker this points at the MLflow service, e.g. http://mlflow:5000
    mlflow_tracking_uri: str | None = None
    # Operational database (prediction log, ground truth, monitoring). Default: local SQLite.
    database_url: str | None = None
    # Protects POST /admin/reload. Unset = the endpoint is disabled. Never commit a real value.
    admin_token: SecretStr | None = None
    # How often (seconds) the API re-checks which version holds the champion alias. 0 = never.
    model_refresh_seconds: int = 60
    # Where the dashboard finds the prediction API.
    api_url: str = "http://127.0.0.1:8000"
    # Dashboard "bundle mode" (Streamlit Cloud): read a committed snapshot and run the champion
    # in-process instead of calling the API / MLflow / database. Unset = live backends.
    bundle_dir: Path | None = None
    log_level: str = "INFO"
    log_format: str = "text"  # "text" for humans, "json" for containers/log shippers

    @property
    def configs_path(self) -> Path:
        return self.config_dir or self.home / "configs"

    @property
    def tracking_uri(self) -> str:
        return self.mlflow_tracking_uri or f"sqlite:///{self.home.resolve() / 'mlflow.db'}"

    @property
    def db_url(self) -> str:
        return self.database_url or f"sqlite:///{self.home.resolve() / 'aircast.db'}"

    @property
    def artifact_root(self) -> Path:
        """Where a *local* backend stores artifacts (ignored when using a tracking server)."""
        return self.home.resolve() / "mlartifacts"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceConfig(_Strict):
    name: str
    doi: str
    license: str
    url: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    zip_name: str
    inner_zip: str
    csv_glob: str
    download_timeout_s: int = 120
    download_retries: int = 3


class PathsConfig(_Strict):
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    validation_report_dir: Path


class TimeConfig(_Strict):
    start: str
    end: str


class SuspiciousRule(_Strict):
    min_sentinel: float | None = None
    above: float | None = None


class ValidationConfig(_Strict):
    physical_ranges: dict[str, tuple[float, float]]
    max_out_of_range_fraction: float = Field(ge=0, le=1)
    max_missing_fraction: dict[str, float]
    suspicious: dict[str, SuspiciousRule] = Field(default_factory=dict)
    long_gap_hours: int = 24

    @field_validator("max_missing_fraction")
    @classmethod
    def _needs_default(cls, v: dict[str, float]) -> dict[str, float]:
        if "default" not in v:
            raise ValueError("max_missing_fraction must define a 'default' entry")
        return v

    def missing_limit(self, column: str) -> float:
        return self.max_missing_fraction.get(column, self.max_missing_fraction["default"])


class PreprocessConfig(_Strict):
    max_ffill_hours: int = Field(ge=0, le=24)


class SplitConfig(_Strict):
    train: tuple[str, str]
    validation: tuple[str, str]
    test: tuple[str, str]
    replay: tuple[str, str]
    embargo_hours: int = Field(ge=0)

    def periods(self) -> dict[str, tuple[str, str]]:
        return {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
            "replay": self.replay,
        }

    @model_validator(mode="after")
    def _ordered(self) -> SplitConfig:
        bounds = list(self.periods().values())
        for (_, prev_end), (next_start, _) in itertools.pairwise(bounds):
            if prev_end >= next_start:
                raise ValueError(
                    f"split periods overlap or are unordered: {prev_end} >= {next_start}"
                )
        return self


class DataConfig(_Strict):
    source: SourceConfig
    paths: PathsConfig
    stations: list[str] = Field(min_length=1)
    time: TimeConfig
    wind_directions: list[str] = Field(min_length=16, max_length=16)
    validation: ValidationConfig
    preprocess: PreprocessConfig
    split: SplitConfig

    def resolve(self, root: Path) -> DataConfig:
        """Return a copy whose relative paths are anchored at ``root``."""
        p = self.paths
        resolved = PathsConfig(
            raw_dir=root / p.raw_dir,
            interim_dir=root / p.interim_dir,
            processed_dir=root / p.processed_dir,
            validation_report_dir=root / p.validation_report_dir,
        )
        return self.model_copy(update={"paths": resolved})


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as fh:
        content = yaml.safe_load(fh)
    if not isinstance(content, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return content


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def load_data_config(path: Path | None = None, settings: Settings | None = None) -> DataConfig:
    settings = settings or get_settings()
    path = path or settings.configs_path / "data.yaml"
    return DataConfig.model_validate(load_yaml(path)).resolve(settings.home)


class HeatingSeason(_Strict):
    start_month_day: str = Field(pattern=r"^\d{2}-\d{2}$")
    end_month_day: str = Field(pattern=r"^\d{2}-\d{2}$")


class ProxyNoiseConfig(_Strict):
    seed: int
    temp_sd: float = Field(ge=0)
    dewp_sd: float = Field(ge=0)
    pres_sd: float = Field(ge=0)
    wspm_sd: float = Field(ge=0)
    rain_log_sd: float = Field(ge=0)
    wind_dir_sd_deg: float = Field(ge=0)


class ForecastWeatherConfig(_Strict):
    enabled: bool
    proxy_noise: ProxyNoiseConfig


class FeatureConfig(_Strict):
    horizon_hours: int = Field(ge=1, le=72)
    pm25_lags: list[int] = Field(min_length=1)
    rolling_windows: list[int] = Field(min_length=1)
    wind_rolling_hours: int = Field(ge=1)
    heating_season: HeatingSeason
    required_features: list[str]
    event_threshold: float
    forecast_weather: ForecastWeatherConfig

    @property
    def min_history_hours(self) -> int:
        """Hourly rows needed before t to compute every feature at t (lags, 24h diffs)."""
        return max([*self.pm25_lags, *self.rolling_windows, 24]) + 1


class CandidateConfig(_Strict):
    estimator: str | None = None  # model family; defaults to the candidate's name
    target_transform: Literal["none", "log1p"] | None = None  # overrides tuning default
    params: dict[str, Any] = Field(default_factory=dict)
    search: dict[str, list[Any]] = Field(default_factory=dict)
    n_iter: int = Field(default=0, ge=0)


class TuningConfig(_Strict):
    cv_splits: int = Field(ge=2)
    target_transform: Literal["none", "log1p"] = "log1p"


class ModelConfig(_Strict):
    random_seed: int
    primary_metric: Literal["mae"] = "mae"
    min_skill_vs_persistence: float = Field(ge=0, lt=1)
    min_event_recall_vs_persistence: float = Field(default=1.0, ge=0, le=2)
    tuning: TuningConfig
    candidates: dict[str, CandidateConfig] = Field(min_length=1)


def load_feature_config(
    path: Path | None = None, settings: Settings | None = None
) -> FeatureConfig:
    settings = settings or get_settings()
    return FeatureConfig.model_validate(load_yaml(path or settings.configs_path / "features.yaml"))


def load_model_config(path: Path | None = None, settings: Settings | None = None) -> ModelConfig:
    settings = settings or get_settings()
    return ModelConfig.model_validate(load_yaml(path or settings.configs_path / "model.yaml"))


class AliasConfig(_Strict):
    champion: str
    challenger: str
    previous: str


class PromotionRules(_Strict):
    min_relative_mae_improvement: float = Field(ge=0, lt=1)
    max_station_mae_degradation: float = Field(ge=0)
    max_event_recall_drop: float = Field(ge=0, le=1)


class RegistryConfig(_Strict):
    experiment_name: str
    registered_model_name: str
    aliases: AliasConfig
    promotion: PromotionRules


def load_registry_config(
    path: Path | None = None, settings: Settings | None = None
) -> RegistryConfig:
    settings = settings or get_settings()
    return RegistryConfig.model_validate(load_yaml(path or settings.configs_path / "registry.yaml"))


class ReplayConfig(_Strict):
    issue_every_hours: int = Field(ge=1, le=24)
    batch_size: int = Field(ge=1, le=100)
    history_hours: int = Field(ge=1)
    source_tag: str
    timeout_s: int = 120


class ReferenceConfig(_Strict):
    sample_rows: int = Field(ge=100)
    seed: int


class DriftConfig(_Strict):
    exclude_features: list[str]
    seasonal_drift_share_alert: float = Field(gt=0, le=1)
    calibration_margin: float = Field(ge=0)
    abnormal_share_alert: float = Field(gt=0, le=1)


class PerformanceConfig(_Strict):
    min_labelled_rows: int = Field(ge=1)
    min_skill_vs_persistence: float
    min_event_recall_vs_persistence: float = Field(ge=0)


class RetrainTriggerConfig(_Strict):
    performance_verdicts: list[str]
    drift_verdicts: list[str]
    drift_min_new_labelled_days: int = Field(ge=0)
    schedule_days: int = Field(ge=1)


class RetrainGateConfig(_Strict):
    min_skill_vs_persistence: float
    min_event_recall_vs_persistence: float = Field(ge=0)
    min_eval_rows: int = Field(ge=1)
    golden_rows: int = Field(ge=1)
    golden_rtol: float = Field(gt=0)


class RetrainingConfig(_Strict):
    triggers: RetrainTriggerConfig
    eval_days: int = Field(ge=1)
    gates: RetrainGateConfig


class MonitoringConfig(_Strict):
    replay: ReplayConfig
    reference: ReferenceConfig
    drift: DriftConfig
    performance: PerformanceConfig
    retraining: RetrainingConfig


def load_monitoring_config(
    path: Path | None = None, settings: Settings | None = None
) -> MonitoringConfig:
    settings = settings or get_settings()
    return MonitoringConfig.model_validate(
        load_yaml(path or settings.configs_path / "monitoring.yaml")
    )
