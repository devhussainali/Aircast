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
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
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
    log_level: str = "INFO"
    log_format: str = "text"  # "text" for humans, "json" for containers/log shippers

    @property
    def configs_path(self) -> Path:
        return self.config_dir or self.home / "configs"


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
