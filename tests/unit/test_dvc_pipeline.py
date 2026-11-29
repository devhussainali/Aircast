"""Static checks that dvc.yaml stays in sync with the code (fast, no DVC run needed)."""

from __future__ import annotations

import shlex

import pytest
import yaml

from aircast.cli import COMMANDS
from aircast.config import load_yaml
from tests.conftest import ROOT

DVC = yaml.safe_load((ROOT / "dvc.yaml").read_text())
STAGES = DVC["stages"]


def test_expected_stage_order() -> None:
    assert list(STAGES) == ["ingest", "validate", "preprocess", "train"]


@pytest.mark.parametrize("stage", list(STAGES))
def test_stage_command_is_a_real_cli_command(stage: str) -> None:
    prog, sub, *_ = shlex.split(STAGES[stage]["cmd"])
    assert prog == "aircast" and sub in COMMANDS


@pytest.mark.parametrize("stage", list(STAGES))
def test_code_and_config_dependencies_exist(stage: str) -> None:
    for dep in STAGES[stage].get("deps", []):
        if dep.startswith(("src/", "configs/")):
            assert (ROOT / dep).exists(), f"{stage}: missing dependency {dep}"
    for entry in STAGES[stage].get("params", []):
        for path, keys in entry.items():
            cfg = load_yaml(ROOT / path)
            for key in keys or []:
                assert key in cfg, f"{stage}: {path} has no key {key!r}"


def test_every_stage_consumes_an_upstream_output() -> None:
    """No stage silently reads data that DVC does not know about."""
    produced: set[str] = {"data/raw/beijing_multi_site_air_quality.zip"}  # `dvc add`-ed source
    for name, stage in STAGES.items():
        data_deps = [d for d in stage["deps"] if d.startswith("data/")]
        assert data_deps, f"{name} has no data dependency"
        for dep in data_deps:
            assert dep in produced, f"{name} depends on {dep}, which no earlier stage produces"
        for out in stage.get("outs", []):
            produced.add(out if isinstance(out, str) else next(iter(out)))


def test_source_dataset_is_versioned() -> None:
    pointer = yaml.safe_load((ROOT / "data/raw/beijing_multi_site_air_quality.zip.dvc").read_text())
    assert pointer["outs"][0]["size"] == 8_192_212
