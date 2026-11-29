"""Stdlib-only profile of the Beijing Multi-Site Air Quality CSVs (Phase 1 evidence)."""

import csv
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

root = Path(sys.argv[1])
files = sorted(root.rglob("PRSA_Data_*.csv"))
print(f"files: {len(files)}")
num_cols = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
missing: Counter = Counter()
vals: dict = defaultdict(list)
wd: Counter = Counter()
rows = 0
per_station: dict = {}
yearly_pm: dict = defaultdict(list)
season_pm: dict = defaultdict(list)
dup_keys = 0
header = None
for f in files:
    seen = set()
    n = 0
    with f.open(newline="") as fh:
        r = csv.DictReader(fh)
        header = r.fieldnames
        for row in r:
            n += 1
            key = (row["year"], row["month"], row["day"], row["hour"])
            if key in seen:
                dup_keys += 1
            seen.add(key)
            for c in num_cols:
                v = row[c]
                if v in ("NA", ""):
                    missing[c] += 1
                else:
                    vals[c].append(float(v))
            if row["wd"] in ("NA", ""):
                missing["wd"] += 1
            else:
                wd[row["wd"]] += 1
            if row["PM2.5"] not in ("NA", ""):
                pm = float(row["PM2.5"])
                m = int(row["month"])
                yr = int(row["year"]) if m >= 3 else int(row["year"]) - 1  # Mar-Feb "data year"
                yearly_pm[yr].append(pm)
                season_pm[
                    "heating (Nov-Mar)" if m in (11, 12, 1, 2, 3) else "non-heating (Apr-Oct)"
                ].append(pm)
    per_station[f.stem.split("_")[2]] = n
    rows += n
print("header:", header)
print(f"rows: {rows}  duplicate timestamps within station: {dup_keys}")
print("rows per station:", per_station)
print("\nmissing (count, %):")
for c in [*num_cols, "wd"]:
    print(f"  {c:6s} {missing[c]:6d}  {100 * missing[c] / rows:5.2f}%")
print("\nnumeric summary (min / median / mean / p99 / max):")
for c in num_cols:
    v = sorted(vals[c])
    p99 = v[int(0.99 * (len(v) - 1))]
    med, mean = statistics.median(v), statistics.fmean(v)
    print(f"  {c:6s} {v[0]:9.1f} {med:9.1f} {mean:9.1f} {p99:9.1f} {v[-1]:9.1f}")
print("\nwind direction categories:", len(wd), dict(wd.most_common()))
print("\nPM2.5 by data-year (Mar-Feb): mean / median / share > 75 ug/m3")
for y in sorted(yearly_pm):
    v = yearly_pm[y]
    share = 100 * sum(x > 75 for x in v) / len(v)
    print(f"  {y}-{y + 1}: {statistics.fmean(v):6.1f} {statistics.median(v):6.1f} {share:5.1f}%")
print("\nPM2.5 by season: mean / share > 75")
for s, v in season_pm.items():
    print(f"  {s}: {statistics.fmean(v):6.1f} {100 * sum(x > 75 for x in v) / len(v):5.1f}%")
