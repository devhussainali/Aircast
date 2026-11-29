from pathlib import Path

import pytest
from pydantic import ValidationError

from aircast.config import DataConfig, Settings, load_data_config, load_yaml

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def raw_cfg() -> dict:
    return load_yaml(ROOT / "configs" / "data.yaml")


def test_data_config_loads_and_resolves_paths(tmp_path: Path) -> None:
    cfg = load_data_config(ROOT / "configs" / "data.yaml", Settings(home=tmp_path))
    assert len(cfg.stations) == 12
    assert cfg.paths.raw_dir == tmp_path / "data" / "raw"
    assert cfg.validation.missing_limit("CO") == 0.08
    assert cfg.validation.missing_limit("TEMP") == cfg.validation.max_missing_fraction["default"]


def test_unknown_key_is_rejected(raw_cfg: dict) -> None:
    raw_cfg["source"]["typo_field"] = 1
    with pytest.raises(ValidationError):
        DataConfig.model_validate(raw_cfg)


def test_bad_checksum_format_is_rejected(raw_cfg: dict) -> None:
    raw_cfg["source"]["sha256"] = "not-a-hash"
    with pytest.raises(ValidationError):
        DataConfig.model_validate(raw_cfg)


def test_overlapping_splits_are_rejected(raw_cfg: dict) -> None:
    raw_cfg["split"]["validation"] = [
        "2014-08-01",
        "2015-08-31",
    ]  # overlaps train (ends 2014-08-31)
    with pytest.raises(ValidationError, match="overlap"):
        DataConfig.model_validate(raw_cfg)
