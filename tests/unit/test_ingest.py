from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest

from aircast.config import DataConfig
from aircast.data.ingest import DataIntegrityError, download, ingest, load_raw, sha256_of


def _make_uci_style_zip(dest: Path, csvs: list[Path], inner_name: str, extra: dict | None = None):
    """Build a zip with the same nested layout as the UCI download."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as inner:
        for p in csvs:
            inner.write(p, f"PRSA_Data_20130301-20170228/{p.name}")
        for name, content in (extra or {}).items():
            inner.writestr(name, content)
    with zipfile.ZipFile(dest, "w") as outer:
        outer.writestr(inner_name, buf.getvalue())
        outer.writestr("data.csv", "unrelated")
    return dest


@pytest.fixture
def uci_zip(tmp_path: Path, real_sample_paths: list[Path], cfg: DataConfig) -> Path:
    return _make_uci_style_zip(tmp_path / "src.zip", real_sample_paths, cfg.source.inner_zip)


def _with_sha(cfg: DataConfig, zip_path: Path) -> DataConfig:
    return cfg.model_copy(
        update={"source": cfg.source.model_copy(update={"sha256": sha256_of(zip_path)})}
    )


def test_ingest_extracts_and_writes_manifest(cfg: DataConfig, uci_zip: Path) -> None:
    cfg = _with_sha(cfg, uci_zip)
    manifest = ingest(cfg, source_zip=uci_zip)
    assert manifest["total_rows"] == 1008
    assert {f["name"] for f in manifest["files"]} == {
        "PRSA_Data_Dongsi_20130301-20170228.csv",
        "PRSA_Data_Huairou_20130301-20170228.csv",
    }
    on_disk = json.loads((cfg.paths.raw_dir / "manifest.json").read_text())
    assert on_disk["sha256"] == cfg.source.sha256
    assert len(load_raw(cfg)) == 1008


def test_second_ingest_is_a_noop(cfg: DataConfig, uci_zip: Path) -> None:
    cfg = _with_sha(cfg, uci_zip)
    first = ingest(cfg, source_zip=uci_zip)
    second = ingest(cfg)  # reuses the zip already in data/raw
    assert first["ingested_at"] == second["ingested_at"]


def test_checksum_mismatch_stops_ingestion(cfg: DataConfig, uci_zip: Path) -> None:
    # cfg still has the real UCI checksum, which this test zip does not match
    with pytest.raises(DataIntegrityError, match="checksum mismatch"):
        ingest(cfg, source_zip=uci_zip)
    assert not (cfg.paths.raw_dir / "csv").exists()


def test_zip_slip_member_cannot_escape_raw_dir(
    cfg: DataConfig, tmp_path: Path, real_sample_paths: list[Path]
) -> None:
    evil = "../../PRSA_Data_Evil_20130301-20170228.csv"
    z = _make_uci_style_zip(
        tmp_path / "evil.zip", real_sample_paths, cfg.source.inner_zip, {evil: "x"}
    )
    ingest(_with_sha(cfg, z), source_zip=z)
    assert (cfg.paths.raw_dir / "csv" / "PRSA_Data_Evil_20130301-20170228.csv").exists()
    assert not (cfg.paths.raw_dir.parent / "PRSA_Data_Evil_20130301-20170228.csv").exists()


def test_missing_inner_zip_is_reported(cfg: DataConfig, tmp_path: Path) -> None:
    z = tmp_path / "wrong.zip"
    with zipfile.ZipFile(z, "w") as outer:
        outer.writestr("something_else.zip", b"")
    with pytest.raises(DataIntegrityError, match="not found"):
        ingest(_with_sha(cfg, z), source_zip=z)


def test_download_from_url_is_atomic(tmp_path: Path, uci_zip: Path) -> None:
    dest = tmp_path / "downloaded.zip"
    download(uci_zip.as_uri(), dest, timeout_s=5, retries=1)  # file:// URL, no network needed
    assert sha256_of(dest) == sha256_of(uci_zip)
    assert not dest.with_suffix(".zip.part").exists()


def test_download_failure_raises_and_cleans_up(tmp_path: Path) -> None:
    dest = tmp_path / "x.zip"
    with pytest.raises(OSError):
        download((tmp_path / "missing.zip").as_uri(), dest, timeout_s=5, retries=1)
    assert not dest.exists()
    assert not dest.with_suffix(".zip.part").exists()


def test_load_raw_without_ingest_explains_what_to_do(cfg: DataConfig) -> None:
    with pytest.raises(FileNotFoundError, match="aircast ingest"):
        load_raw(cfg)
