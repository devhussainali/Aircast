"""Container tests (opt-in): AIRCAST_DOCKER_TESTS=1 make test-docker

They need a running Docker daemon and the image built by `make docker-build`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import uuid

import pytest

IMAGE = os.environ.get("AIRCAST_IMAGE", "aircast:local")

pytestmark = [
    pytest.mark.docker,
    pytest.mark.skipif(
        os.environ.get("AIRCAST_DOCKER_TESTS") != "1" or shutil.which("docker") is None,
        reason="set AIRCAST_DOCKER_TESTS=1 (and have docker on PATH) to run container tests",
    ),
]


def _docker(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check,
                          timeout=180)  # fmt: skip


def _run(cmd: str) -> str:
    return _docker("run", "--rm", "--entrypoint", "sh", IMAGE, "-c", cmd).stdout.strip()


def test_image_runs_as_non_root() -> None:
    assert _run("id -u") == "10001"
    inspect = json.loads(_docker("image", "inspect", IMAGE).stdout)[0]["Config"]
    assert inspect["User"] == "aircast"


def test_image_has_healthcheck_and_default_command() -> None:
    cfg = json.loads(_docker("image", "inspect", IMAGE).stdout)[0]["Config"]
    assert "/health" in " ".join(cfg["Healthcheck"]["Test"])
    assert cfg["Cmd"][:2] == ["aircast", "serve"]


def test_image_contains_no_secrets_data_or_tests() -> None:
    listing = _run("ls -A /app; ls -A /app/data/raw /app/state")
    for forbidden in (".env", ".git", "tests", "mlflow.db", "aircast.db", ".csv", ".zip"):
        assert forbidden not in listing, f"{forbidden} must not be baked into the image"


def test_image_records_provenance() -> None:
    env = _run("env")
    assert "AIRCAST_GIT_COMMIT=" in env and "AIRCAST_GIT_COMMIT=unknown" not in env


def test_cli_and_dependencies_work_in_container() -> None:
    out = _run("aircast --help && python -c 'import aircast, sklearn, mlflow, fastapi; print(1)'")
    assert "serve" in out and out.endswith("1")


def test_api_container_without_model_reports_503() -> None:
    """Fail closed: with an empty registry the API must say so, not serve anything."""
    name = f"aircast-test-{uuid.uuid4().hex[:8]}"
    _docker("run", "-d", "--name", name, "-p", "127.0.0.1::8000",
            "-e", "AIRCAST_MLFLOW_TRACKING_URI=sqlite:////app/state/empty.db", IMAGE)  # fmt: skip
    try:
        port = _docker("port", name, "8000/tcp").stdout.strip().rsplit(":", 1)[1]
        status, body = None, ""
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                status = 200
                break
            except urllib.error.HTTPError as exc:
                status, body = exc.code, exc.read().decode()
                break
            except (urllib.error.URLError, ConnectionError):
                time.sleep(1)
        assert status == 503
        assert "no model has alias" in body
    finally:
        _docker("rm", "-f", name, check=False)
