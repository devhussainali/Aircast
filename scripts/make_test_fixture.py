"""Regenerate tests/fixtures/real_sample/ — a small slice of the REAL UCI data for fast tests/CI.

Slice: stations Dongsi (urban) + Huairou (suburban), 2014-01-01 00:00 to 2014-01-21 23:00.
Usage: uv run python scripts/make_test_fixture.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "csv"
OUT = ROOT / "tests" / "fixtures" / "real_sample"
STATIONS = ["Dongsi", "Huairou"]

OUT.mkdir(parents=True, exist_ok=True)
for station in STATIONS:
    src = SRC / f"PRSA_Data_{station}_20130301-20170228.csv"
    df = pd.read_csv(src, keep_default_na=False)  # keep "NA" text exactly as in the source
    mask = (df["year"] == 2014) & (df["month"] == 1) & (df["day"] <= 21)
    df[mask].to_csv(OUT / src.name, index=False)
    print(f"{src.name}: {int(mask.sum())} rows")
