"""Data validation tests: real data must pass; each kind of (SYNTHETIC) corruption must fail."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from aircast.config import DataConfig
from aircast.data.validate import ValidationReport, validate_raw, write_report
from tests.fixtures import synthetic


def _failed(report: ValidationReport, severity: str = "error") -> set[str]:
    return {c.name for c in report.failed(severity)}  # type: ignore[arg-type]


@pytest.fixture
def lenient_cfg(cfg: DataConfig) -> DataConfig:
    """A 3-week window is noisier than the 4-year dataset (NO2 is 7.1% missing in this real
    sample), so short-window tests use a 10% limit instead of the production 5%."""
    v = cfg.validation.model_copy(update={"max_missing_fraction": {"default": 0.10}})
    return cfg.model_copy(update={"validation": v})


def test_real_sample_passes(real_sample: pd.DataFrame, lenient_cfg: DataConfig) -> None:
    report = validate_raw(real_sample, lenient_cfg)
    assert report.passed, report.summary()


def test_real_sample_trips_strict_missing_limit(real_sample: pd.DataFrame, cfg: DataConfig) -> None:
    """Real-world finding: in Jan 2014 the NO2 sensors were down more than usual (7.1%),
    above the production 5% limit — the strict config must catch this."""
    report = validate_raw(real_sample, cfg)
    check = next(c for c in report.checks if c.name == "missing_fraction")
    assert set(check.details["over_limit"]) == {"NO2"}
    assert not report.passed


@pytest.mark.parametrize(
    ("corrupt", "expected_failure"),
    [
        (lambda d: synthetic.drop_column(d, "TEMP"), "required_columns"),
        (synthetic.duplicate_rows, "unique_station_timestamp"),
        (synthetic.remove_hours, "hourly_grid_complete"),
        (synthetic.unknown_station, "schema"),
        (lambda d: synthetic.set_values(d, "PM2.5", -5.0, slice(0, 3)), "physical_ranges"),
        (lambda d: synthetic.set_values(d, "PRES", 1500.0, slice(0, 1)), "physical_ranges"),
        (lambda d: synthetic.set_values(d, "wd", "UP", slice(0, 2)), "schema"),
        (lambda d: synthetic.set_values(d, "month", 13, slice(0, 1)), "schema"),
        (
            lambda d: synthetic.set_values(d, "TEMP", float("nan"), slice(0, 200)),
            "missing_fraction",
        ),
        (lambda d: synthetic.set_values(d, "year", 2020, slice(0, 1)), "timestamps_in_range"),
    ],
    ids=[
        "missing-column",
        "duplicates",
        "missing-hours",
        "unknown-station",
        "negative-pm25",
        "impossible-pressure",
        "bad-wind-dir",
        "bad-month",
        "too-many-nans",
        "out-of-range-ts",
    ],
)
def test_synthetic_corruption_is_caught(
    real_sample: pd.DataFrame, lenient_cfg: DataConfig, corrupt, expected_failure: str
) -> None:
    report = validate_raw(corrupt(real_sample), lenient_cfg)
    assert not report.passed
    assert expected_failure in _failed(report)


def test_sentinel_values_warn_but_do_not_block(
    real_sample: pd.DataFrame, lenient_cfg: DataConfig
) -> None:
    df = synthetic.set_values(real_sample, "PM2.5", 999.0, slice(0, 2))
    report = validate_raw(df, lenient_cfg)
    assert report.passed
    assert report.status == "PASSED_WITH_WARNINGS"
    suspicious = next(c for c in report.checks if c.name == "suspicious_values")
    assert suspicious.details["counts"]["PM2.5"] == 2


def test_long_target_gap_is_warned(real_sample: pd.DataFrame, lenient_cfg: DataConfig) -> None:
    df = synthetic.set_values(real_sample, "PM2.5", float("nan"), slice(100, 130))  # 30h outage
    report = validate_raw(df, lenient_cfg)
    assert "PM2.5_gaps_over_24h" in _failed(report, "warning")


def test_empty_frame_fails(real_sample: pd.DataFrame, cfg: DataConfig) -> None:
    assert not validate_raw(real_sample.iloc[0:0], cfg).passed


def test_report_is_written_as_json(
    real_sample: pd.DataFrame, lenient_cfg: DataConfig, tmp_path: Path
) -> None:
    path = write_report(validate_raw(real_sample, lenient_cfg), tmp_path / "r" / "report.json")
    content = json.loads(path.read_text())
    assert content["status"] in {"PASSED", "PASSED_WITH_WARNINGS"}
    assert {c["name"] for c in content["checks"]} >= {"schema", "missing_fraction"}
