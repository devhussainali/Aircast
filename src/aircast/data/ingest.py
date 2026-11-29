"""Stage 1 — Data ingestion.

Responsibilities:
1. Obtain the UCI zip (download, or copy a local file you already have).
2. Verify its SHA-256 checksum against ``configs/data.yaml`` — the guarantee that everyone who
   runs this project trains on byte-identical data.
3. Extract the 12 station CSVs (the UCI zip contains a second, inner zip).
4. Write ``manifest.json`` describing exactly what was ingested.
"""

from __future__ import annotations

import fnmatch
import hashlib
import io
import json
import shutil
import time
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from aircast.config import NUMERIC_COLUMNS, DataConfig
from aircast.logging_utils import get_logger

log = get_logger(__name__)

RAW_COLUMNS: tuple[str, ...] = (
    "No",
    "year",
    "month",
    "day",
    "hour",
    *NUMERIC_COLUMNS[:6],
    *NUMERIC_COLUMNS[6:10],
    "wd",
    "WSPM",
    "station",
)


class DataIntegrityError(RuntimeError):
    """The data on disk is not the data the configuration promises."""


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, dest: Path, timeout_s: int, retries: int) -> None:
    """Stream ``url`` to ``dest`` atomically (via a ``.part`` file), retrying on failure."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            log.info("downloading %s (attempt %d/%d)", url, attempt, retries)
            req = urllib.request.Request(url, headers={"User-Agent": "aircast-ingest/0.1"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out)
            tmp.replace(dest)
            return
        except OSError as exc:  # URLError and socket timeouts are OSErrors
            log.warning("download failed: %s", exc)
            tmp.unlink(missing_ok=True)
            if attempt == retries:
                raise
            time.sleep(2**attempt)


def _extract_csvs(outer_zip: Path, inner_name: str, pattern: str, out_dir: Path) -> list[Path]:
    """Extract CSVs matching ``pattern`` from the inner zip.

    Only the *basename* of each member is used, so a malicious archive cannot write outside
    ``out_dir`` ("zip slip").
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with zipfile.ZipFile(outer_zip) as outer:
        if inner_name not in outer.namelist():
            raise DataIntegrityError(f"{inner_name!r} not found inside {outer_zip.name}")
        with zipfile.ZipFile(io.BytesIO(outer.read(inner_name))) as inner:
            for member in inner.infolist():
                name = Path(member.filename).name
                if member.is_dir() or not fnmatch.fnmatch(name, pattern):
                    continue
                target = out_dir / name
                target.write_bytes(inner.read(member))
                written.append(target)
    if not written:
        raise DataIntegrityError(f"no files matching {pattern!r} in {inner_name}")
    return sorted(written)


def ingest(cfg: DataConfig, source_zip: Path | None = None, force: bool = False) -> dict[str, Any]:
    raw_dir = cfg.paths.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / cfg.source.zip_name
    csv_dir = raw_dir / "csv"
    manifest_path = raw_dir / "manifest.json"

    if source_zip is not None:
        log.info("copying local zip %s", source_zip)
        shutil.copyfile(source_zip, zip_path)
    elif not zip_path.exists():
        download(
            cfg.source.url, zip_path, cfg.source.download_timeout_s, cfg.source.download_retries
        )
    else:
        log.info("reusing existing %s", zip_path)

    actual = sha256_of(zip_path)
    if actual != cfg.source.sha256:
        raise DataIntegrityError(
            f"checksum mismatch for {zip_path.name}: expected {cfg.source.sha256}, got {actual}"
        )
    log.info("checksum verified (%s…)", actual[:12])

    if manifest_path.exists() and not force:
        manifest: dict[str, Any] = json.loads(manifest_path.read_text())
        if manifest.get("sha256") == actual and all(
            (csv_dir / f["name"]).exists() for f in manifest["files"]
        ):
            log.info("raw data already extracted; nothing to do (use --force to redo)")
            return manifest

    files = _extract_csvs(zip_path, cfg.source.inner_zip, cfg.source.csv_glob, csv_dir)
    entries = []
    for f in files:
        with f.open() as fh:
            rows = sum(1 for _ in fh) - 1  # minus header
        entries.append({"name": f.name, "rows": rows, "sha256": sha256_of(f)})
    manifest = {
        "source": cfg.source.name,
        "doi": cfg.source.doi,
        "license": cfg.source.license,
        "url": cfg.source.url,
        "sha256": actual,
        "ingested_at": datetime.now(UTC).isoformat(),
        "files": entries,
        "total_rows": sum(e["rows"] for e in entries),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def read_station_csvs(paths: list[Path]) -> pd.DataFrame:
    """Read raw station CSVs with explicit dtypes (no guessing)."""
    dtypes: dict[str, str] = {c: "float64" for c in NUMERIC_COLUMNS}
    dtypes.update({"wd": "string", "station": "string"})
    frames = [pd.read_csv(p, dtype=dtypes, na_values=["NA"], keep_default_na=False) for p in paths]
    return pd.concat(frames, ignore_index=True)


def load_raw(cfg: DataConfig) -> pd.DataFrame:
    csv_dir = cfg.paths.raw_dir / "csv"
    paths = sorted(csv_dir.glob(cfg.source.csv_glob))
    if not paths:
        raise FileNotFoundError(f"no raw CSVs in {csv_dir}; run `aircast ingest` first")
    df = read_station_csvs(paths)
    log.info("loaded %d raw rows from %d files", len(df), len(paths))
    return df
