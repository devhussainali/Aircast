"""CLI wiring tests: registry commands against a real (temp) MLflow; process launchers checked
for the exact arguments they pass (without starting servers)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from aircast import cli, config
from aircast.models import registry
from tests.api.test_api import env  # noqa: F401  (trained, registered, promoted model)
from tests.conftest import ROOT

pytestmark = pytest.mark.integration


@pytest.fixture
def cli_env(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch):  # noqa: F811
    """Point the CLI at the temp project used by the API tests (its MLflow registry)."""
    monkeypatch.setenv("AIRCAST_HOME", str(env["settings"].home))
    monkeypatch.setenv("AIRCAST_CONFIG_DIR", str(ROOT / "configs"))
    config.get_settings.cache_clear()
    yield env
    config.get_settings.cache_clear()
    registry.configure(env["settings"])


def test_models_list_and_info(cli_env: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["models", "list"]) == 0
    out = capsys.readouterr().out
    assert '"status": "approved"' in out and "champion" in out
    assert cli.main(["models", "info", "--alias", "champion"]) == 0
    assert '"validation_status": "approved"' in capsys.readouterr().out
    assert cli.main(["models", "info", "--alias", "nonexistent"]) == 1


def test_models_promote_and_rollback(cli_env: dict[str, Any], capsys) -> None:
    rcfg = cli_env["rcfg"]
    before = registry.get_version(rcfg, alias="champion").version
    run_id, uri = registry.log_training_run(cli_env["result"], rcfg, cli_env["settings"])
    new = registry.register_version(run_id, uri, cli_env["result"].metadata, rcfg)
    assert cli.main(["models", "promote", "--version", new, "--reason", "cli test"]) == 0
    assert registry.get_version(rcfg, alias="champion").version == new
    assert cli.main(["models", "rollback", "--reason", "cli test"]) == 0
    assert f"champion is now version {before}" in capsys.readouterr().out
    assert registry.get_version(rcfg, alias="champion").version == before


def test_promote_requires_version(cli_env: dict[str, Any]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["models", "promote"])


def test_serve_starts_uvicorn_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}
    import uvicorn  # noqa: PLC0415

    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.update(app=app, **kw))
    assert cli.main(["serve", "--host", "0.0.0.0", "--port", "9123"]) == 0
    assert calls["app"] == "aircast.serving.app:create_app_from_env"
    assert calls["factory"] is True and calls["port"] == 9123 and calls["access_log"] is False


def test_dashboard_launches_streamlit_without_importing_page(monkeypatch) -> None:
    import subprocess  # noqa: PLC0415

    seen: list[list[str]] = []
    monkeypatch.setattr(subprocess, "call", lambda cmd: seen.append(cmd) or 0)
    sys.modules.pop("aircast.dashboard.app", None)
    assert cli.main(["dashboard", "--port", "8599"]) == 0
    cmd = seen[0]
    assert cmd[1:4] == ["-m", "streamlit", "run"]
    assert Path(cmd[4]).name == "app.py" and "8599" in cmd
    assert "aircast.dashboard.app" not in sys.modules  # page was located, not executed


def test_monitor_without_predictions_explains(cli_env: dict[str, Any]) -> None:
    with pytest.raises(SystemExit, match="replay"):
        cli.main(["monitor", "--month", "2016-03"])


def test_unknown_command_is_rejected() -> None:
    with pytest.raises(SystemExit):
        cli.main(["does-not-exist"])
