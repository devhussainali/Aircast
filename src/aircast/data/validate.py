"""Stage 2 — Data validation.

Validation answers: *"Is this data fit to train or predict on?"* before any model sees it.

Every check produces a :class:`CheckResult` with a severity:

* ``error``   — the data is broken (wrong schema, impossible values, too many gaps).
                Any failed error check fails the whole report and stops the pipeline.
* ``warning`` — the data is usable but something deserves attention (sensor caps, long
                outages). Warnings are reported, never silently ignored, but do not block.

The same function validates the original dataset *and* every new batch before retraining.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

from aircast.config import NUMERIC_COLUMNS, TARGET_SOURCE, DataConfig
from aircast.logging_utils import get_logger

log = get_logger(__name__)
Severity = Literal["error", "warning"]
KEY = ["station", "timestamp"]


@dataclass
class CheckResult:
    name: str
    severity: Severity
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    n_rows: int
    checks: list[CheckResult]
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks if c.severity == "error")

    @property
    def status(self) -> str:
        if not self.passed:
            return "FAILED"
        return "PASSED_WITH_WARNINGS" if any(not c.passed for c in self.checks) else "PASSED"

    def failed(self, severity: Severity | None = None) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed and severity in (None, c.severity)]

    def summary(self) -> str:
        errs = [c.name for c in self.failed("error")]
        warns = [c.name for c in self.failed("warning")]
        return f"{len(self.checks)} checks, errors={errs}, warnings={warns}"

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "passed": self.passed, **asdict(self)}


def raw_schema(cfg: DataConfig) -> pa.DataFrameSchema:
    """Column-level contract: names, types, allowed categories, calendar fields."""
    numeric = {c: pa.Column("float64", nullable=True) for c in NUMERIC_COLUMNS}
    return pa.DataFrameSchema(
        {
            "year": pa.Column(int, pa.Check.in_range(2000, 2100)),
            "month": pa.Column(int, pa.Check.in_range(1, 12)),
            "day": pa.Column(int, pa.Check.in_range(1, 31)),
            "hour": pa.Column(int, pa.Check.in_range(0, 23)),
            **numeric,
            "wd": pa.Column("string", pa.Check.isin(cfg.wind_directions), nullable=True),
            "station": pa.Column("string", pa.Check.isin(cfg.stations)),
        },
        strict=False,  # extra columns such as the row counter "No" are allowed
        coerce=False,
    )


def build_timestamp(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df[["year", "month", "day", "hour"]], errors="coerce")


def _check_schema(df: pd.DataFrame, cfg: DataConfig) -> CheckResult:
    try:
        raw_schema(cfg).validate(df, lazy=True)
        return CheckResult("schema", "error", True)
    except SchemaErrors as exc:
        cases = exc.failure_cases
        sample = cases.head(20).astype(str).to_dict(orient="records")
        return CheckResult("schema", "error", False, {"n_failures": len(cases), "sample": sample})


def _check_timestamps(df: pd.DataFrame, ts: pd.Series, cfg: DataConfig) -> list[CheckResult]:
    invalid = int(ts.isna().sum())
    lo, hi = pd.Timestamp(cfg.time.start), pd.Timestamp(cfg.time.end)
    outside = int(((ts < lo) | (ts > hi)).sum())
    dupes = int(pd.DataFrame({"station": df["station"], "timestamp": ts}).duplicated(KEY).sum())

    # Completeness: each station must have one row for every hour between its first and last.
    gaps: dict[str, int] = {}
    for station, group in ts.groupby(df["station"]):
        s = group.dropna()
        if s.empty:
            continue
        expected = int((s.max() - s.min()) / pd.Timedelta(hours=1)) + 1
        missing_rows = expected - s.nunique()
        if missing_rows:
            gaps[str(station)] = missing_rows
    return [
        CheckResult("timestamps_parse", "error", invalid == 0, {"invalid": invalid}),
        CheckResult(
            "timestamps_in_range",
            "error",
            outside == 0,
            {"outside": outside, "range": [cfg.time.start, cfg.time.end]},
        ),
        CheckResult("unique_station_timestamp", "error", dupes == 0, {"duplicates": dupes}),
        CheckResult("hourly_grid_complete", "error", not gaps, {"missing_rows_by_station": gaps}),
    ]


def _check_missing(df: pd.DataFrame, cfg: DataConfig) -> CheckResult:
    fractions = {c: float(df[c].isna().mean()) for c in (*NUMERIC_COLUMNS, "wd")}
    over = {c: round(f, 5) for c, f in fractions.items() if f > cfg.validation.missing_limit(c)}
    return CheckResult(
        "missing_fraction",
        "error",
        not over,
        {"fractions": {c: round(f, 5) for c, f in fractions.items()}, "over_limit": over},
    )


def _check_physical_ranges(df: pd.DataFrame, cfg: DataConfig) -> CheckResult:
    v = cfg.validation
    bad: dict[str, dict[str, float]] = {}
    for col, (lo, hi) in v.physical_ranges.items():
        values = df[col].dropna()
        n_bad = int(((values < lo) | (values > hi)).sum())
        frac = n_bad / max(len(values), 1)
        if frac > v.max_out_of_range_fraction:
            bad[col] = {
                "count": n_bad,
                "fraction": round(frac, 6),
                "min": float(values.min()),
                "max": float(values.max()),
            }
    return CheckResult("physical_ranges", "error", not bad, {"violations": bad})


def suspicious_mask(df: pd.DataFrame, cfg: DataConfig) -> dict[str, pd.Series]:
    """Boolean masks of suspicious-but-possible values (shared with preprocessing)."""
    masks: dict[str, pd.Series] = {}
    for col, rule in cfg.validation.suspicious.items():
        m = pd.Series(False, index=df.index)
        if rule.min_sentinel is not None:
            m |= df[col] >= rule.min_sentinel
        if rule.above is not None:
            m |= df[col] > rule.above
        masks[col] = m.fillna(False).astype(bool)
    return masks


def _check_suspicious(df: pd.DataFrame, cfg: DataConfig) -> CheckResult:
    counts = {c: int(m.sum()) for c, m in suspicious_mask(df, cfg).items()}
    return CheckResult(
        "suspicious_values",
        "warning",
        not any(counts.values()),
        {"counts": counts, "action": "set to missing during preprocessing"},
    )


def _check_target_gaps(df: pd.DataFrame, ts: pd.Series, cfg: DataConfig) -> CheckResult:
    limit = cfg.validation.long_gap_hours
    frame = pd.DataFrame({"station": df["station"], "ts": ts, "na": df[TARGET_SOURCE].isna()})
    frame = frame.sort_values(["station", "ts"])
    long_gaps: dict[str, int] = {}
    longest = 0
    for station, g in frame.groupby("station"):
        na = g["na"].to_numpy()
        # run-length encode the missing mask
        edges = np.flatnonzero(np.diff(np.r_[0, na.astype(int), 0]))
        lengths = edges[1::2] - edges[::2]
        if lengths.size:
            longest = max(longest, int(lengths.max()))
        n_long = int((lengths > limit).sum())
        if n_long:
            long_gaps[str(station)] = n_long
    return CheckResult(
        f"{TARGET_SOURCE}_gaps_over_{limit}h",
        "warning",
        not long_gaps,
        {"long_gaps_by_station": long_gaps, "longest_gap_hours": longest},
    )


def validate_raw(df: pd.DataFrame, cfg: DataConfig) -> ValidationReport:
    if df.empty:
        return ValidationReport(0, [CheckResult("non_empty", "error", False)])
    schema = _check_schema(df, cfg)
    checks = [CheckResult("non_empty", "error", True, {"rows": len(df)}), schema]
    # Later checks assume the columns exist with the right types; stop early if they don't.
    required = {"year", "month", "day", "hour", "wd", "station", *NUMERIC_COLUMNS}
    if missing := required - set(df.columns):
        checks.append(CheckResult("required_columns", "error", False, {"missing": sorted(missing)}))
        return ValidationReport(len(df), checks)
    ts = build_timestamp(df)
    checks += _check_timestamps(df, ts, cfg)
    checks += [
        _check_missing(df, cfg),
        _check_physical_ranges(df, cfg),
        _check_suspicious(df, cfg),
        _check_target_gaps(df, ts, cfg),
    ]
    report = ValidationReport(len(df), checks)
    for c in report.failed():
        level = log.error if c.severity == "error" else log.warning
        level("validation check %s failed: %s", c.name, json.dumps(c.details, default=str)[:500])
    return report


def write_report(report: ValidationReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2, default=str))
    return path
