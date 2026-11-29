"""End-to-end: the CLI runs ingest -> validate -> preprocess on a UCI-shaped zip of real data."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import pytest
import yaml

from aircast import cli, config
from aircast.data.ingest import sha256_of
from aircast.logging_utils import JsonFormatter
from tests.conftest import ROOT
from tests.unit.test_ingest import _make_uci_style_zip

pytestmark = pytest.mark.integration


@pytest.fixture
def project(tmp_path: Path, real_sample_paths: list[Path], monkeypatch) -> Path:
    """A throwaway project dir whose config points at a zip built from the real sample."""
    zip_path = _make_uci_style_zip(
        tmp_path / "uci.zip", real_sample_paths, "PRSA2017_Data_20130301-20170228.zip"
    )
    raw = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text())
    raw["source"]["sha256"] = sha256_of(zip_path)
    raw["validation"]["max_missing_fraction"] = {"default": 0.10}  # short window, see tests
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "data.yaml").write_text(yaml.safe_dump(raw))
    monkeypatch.setenv("AIRCAST_HOME", str(tmp_path))
    config.get_settings.cache_clear()
    yield tmp_path
    config.get_settings.cache_clear()


def test_cli_pipeline_end_to_end(project: Path) -> None:
    assert cli.main(["ingest", "--source-zip", str(project / "uci.zip")]) == 0
    assert cli.main(["validate"]) == 0
    report = json.loads((project / "reports/validation/raw_validation.json").read_text())
    assert report["passed"] is True
    assert cli.main(["preprocess"]) == 0
    clean = pd.read_parquet(project / "data/interim/clean.parquet")
    assert len(clean) == 1008
    assert set(clean["station"]) == {"Dongsi", "Huairou"}


def test_preprocess_refuses_invalid_data(project: Path) -> None:
    assert cli.main(["ingest", "--source-zip", str(project / "uci.zip")]) == 0
    # SYNTHETIC corruption: inject an impossible negative concentration into a raw file
    csv = next((project / "data/raw/csv").glob("*Dongsi*.csv"))
    df = pd.read_csv(csv, keep_default_na=False, dtype=str)  # edit the file as raw text
    df.loc[0, "PM2.5"] = "-50"
    df.to_csv(csv, index=False)
    assert cli.main(["validate"]) == 1
    assert cli.main(["preprocess"]) == 1
    assert not (project / "data/interim/clean.parquet").exists()


def test_cli_reports_failures_with_exit_code_2(project: Path) -> None:
    assert cli.main(["validate"]) == 2  # nothing ingested yet -> FileNotFoundError, logged


def test_json_log_format_includes_extra_fields() -> None:
    record = logging.makeLogRecord(
        {"name": "x", "levelname": "INFO", "msg": "hello %s", "args": ("you",), "rows": 5}
    )
    payload = json.loads(JsonFormatter().format(record))
    assert payload["msg"] == "hello you"
    assert payload["rows"] == 5


def test_real_sample_fixture_untouched() -> None:
    # guard: tests above must only modify copies, never the committed real fixture
    src = ROOT / "tests/fixtures/real_sample/PRSA_Data_Dongsi_20130301-20170228.csv"
    assert "-50" not in src.read_text().splitlines()[1]
