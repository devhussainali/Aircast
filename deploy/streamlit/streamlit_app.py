"""Streamlit Community Cloud entrypoint for the AirCast dashboard.

Deploy settings: repository = this repo, branch = main, main file path =
``deploy/streamlit/streamlit_app.py``, Python 3.12. Dependencies come from the
``requirements.txt`` next to this file (Community Cloud looks here before the repo root).

The cloud has no API, MLflow server or database, so the dashboard runs in *bundle mode*: it
reads the committed snapshot in ``deploy/streamlit/bundle`` (``make streamlit-bundle``) and runs
the champion model in-process with the same serving code as the API.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("AIRCAST_HOME", str(ROOT))
os.environ.setdefault("AIRCAST_CONFIG_DIR", str(ROOT / "configs"))
os.environ.setdefault("AIRCAST_BUNDLE_DIR", str(Path(__file__).resolve().parent / "bundle"))
os.environ.setdefault("AIRCAST_LOG_LEVEL", "WARNING")

runpy.run_path(str(ROOT / "src" / "aircast" / "dashboard" / "app.py"), run_name="__main__")
