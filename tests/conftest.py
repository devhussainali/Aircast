from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from aircast.config import DataConfig, Settings, load_data_config
from aircast.data.ingest import read_station_csvs

ROOT = Path(__file__).resolve().parents[1]
REAL_SAMPLE_DIR = ROOT / "tests" / "fixtures" / "real_sample"


@pytest.fixture
def cfg(tmp_path: Path) -> DataConfig:
    """Project data config with all paths redirected into a temp dir."""
    return load_data_config(ROOT / "configs" / "data.yaml", Settings(home=tmp_path))


@pytest.fixture
def real_sample_paths() -> list[Path]:
    paths = sorted(REAL_SAMPLE_DIR.glob("PRSA_Data_*.csv"))
    assert paths, "real sample fixture missing; run scripts/make_test_fixture.py"
    return paths


@pytest.fixture
def real_sample(real_sample_paths: list[Path]) -> pd.DataFrame:
    """3 weeks x 2 stations of REAL UCI data (Dongsi, Huairou; Jan 2014)."""
    return read_station_csvs(real_sample_paths)
