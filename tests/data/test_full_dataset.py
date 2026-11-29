"""Checks against the FULL ingested dataset. Skipped automatically if it is not present."""

from __future__ import annotations

import pytest

from aircast.config import Settings, load_data_config
from aircast.data.ingest import load_raw
from aircast.data.preprocess import OBSERVED_TARGET, preprocess
from aircast.data.validate import validate_raw
from tests.conftest import ROOT

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def full_cfg():
    cfg = load_data_config(ROOT / "configs" / "data.yaml", Settings(home=ROOT))
    if not (cfg.paths.raw_dir / "csv").exists():
        pytest.skip("full dataset not ingested (run `make data`)")
    return cfg


def test_full_dataset_passes_validation(full_cfg) -> None:
    raw = load_raw(full_cfg)
    report = validate_raw(raw, full_cfg)
    assert report.passed, report.summary()
    assert len(raw) == 12 * 35_064


def test_full_dataset_preprocess_reconciles(full_cfg) -> None:
    raw = load_raw(full_cfg)
    out = preprocess(raw, full_cfg)
    # every originally-missing PM2.5 + every sentinel is missing in the observed target
    assert (
        out[OBSERVED_TARGET].isna().sum() == raw["PM2.5"].isna().sum() + (raw["PM2.5"] >= 999).sum()
    )
