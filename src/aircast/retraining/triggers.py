"""Retraining triggers: decide WHEN to try retraining (never whether to promote).

Three independent triggers, any one fires (thresholds in ``configs/monitoring.yaml``):

* **performance**: the latest monitoring verdict *for the current champion* is a degradation
  verdict. It is measured on real labels against persistence on the same rows.
* **drift + evidence**: the latest verdict *for the current champion* is a calibrated drift
  alert, and enough new labelled days exist for a candidate to learn from.
* **schedule**: enough data time has passed since the champion's data cutoff or the last
  retraining attempt, whichever is later.

Time is **data time** (the newest labelled hour), not wall-clock time. The replay sends a
month in minutes, so wall-clock time would be meaningless. In live use the two coincide.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from aircast.config import RetrainingConfig

PERFORMANCE, DRIFT, SCHEDULE, MANUAL = "performance", "drift", "schedule", "manual"


@dataclass
class TriggerResult:
    as_of: str
    fired: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)

    @property
    def should_retrain(self) -> bool:
        return bool(self.fired)

    @property
    def label(self) -> str:
        return "+".join(self.fired) if self.fired else "none"

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "should_retrain": self.should_retrain}


def data_cutoff(metadata: dict[str, Any]) -> pd.Timestamp:
    """Newest data a model version 'knows': its explicit cutoff, or the end of the window it
    was evaluated on (the initial model was deployed right after its test period)."""
    if metadata.get("data_cutoff"):
        return pd.Timestamp(metadata["data_cutoff"])
    window = metadata.get("eval_window") or metadata.get("train_window")
    if not window:
        raise ValueError("model metadata has no data_cutoff, eval_window or train_window")
    end = pd.Timestamp(window[-1])
    # A date-only window end ("2016-02-29") covers the whole day.
    return end + pd.Timedelta(hours=23) if end == end.normalize() else end


def last_attempt_as_of(
    events: pd.DataFrame, before: pd.Timestamp | None = None
) -> pd.Timestamp | None:
    """Data time of the most recent retraining attempt at or before ``before`` (rollbacks are
    not attempts). Attempts recorded at a LATER data time (e.g. when an earlier month is
    replayed again) are ignored."""
    if events.empty:
        return None
    stamps = []
    for _, ev in events.iterrows():
        if ev.get("decision") == "rolled_back":
            continue
        as_of = json.loads(ev["details_json"] or "{}").get("as_of")
        if as_of and (before is None or pd.Timestamp(as_of) <= before):
            stamps.append(pd.Timestamp(as_of))
    return max(stamps) if stamps else None


def new_labelled_days(truth: pd.DataFrame, since: pd.Timestamp, as_of: pd.Timestamp) -> int:
    """Distinct calendar days with at least one measured PM2.5 in (since, as_of]."""
    if truth.empty:
        return 0
    ts = pd.to_datetime(truth["timestamp"])
    ok = truth["pm25"].notna() & (ts > since) & (ts <= as_of)
    return int(ts[ok].dt.normalize().nunique())


def evaluate_triggers(
    *,
    as_of: pd.Timestamp,
    champion_version: str,
    champion_metadata: dict[str, Any],
    monitoring_runs: pd.DataFrame,
    ground_truth: pd.DataFrame,
    retraining_events: pd.DataFrame,
    cfg: RetrainingConfig,
) -> TriggerResult:
    t = cfg.triggers
    result = TriggerResult(as_of=str(as_of))
    cutoff = data_cutoff(champion_metadata)
    labelled_days = new_labelled_days(ground_truth, cutoff, as_of)
    result.checks["champion_version"] = champion_version
    result.checks["champion_data_cutoff"] = str(cutoff)
    result.checks["new_labelled_days"] = labelled_days

    # Monitoring verdicts only count for the version that is champion NOW: a degraded month
    # of a model that has since been replaced says nothing about the current one.
    latest: dict[str, Any] | None = None
    if not monitoring_runs.empty:
        runs = monitoring_runs[monitoring_runs["month"] <= as_of.strftime("%Y-%m")]
        if not runs.empty:
            latest = {str(k): v for k, v in runs.sort_values("month").iloc[-1].items()}
    if latest is not None:
        result.checks["latest_monitoring"] = {
            k: latest.get(k) for k in ("month", "model_version", "verdict")
        }
    current = latest is not None and str(latest.get("model_version")) == str(champion_version)
    verdict = str(latest["verdict"]) if current and latest is not None else None

    if verdict in t.performance_verdicts:
        result.fired.append(PERFORMANCE)
        result.reasons.append(f"monitoring verdict {verdict} for champion v{champion_version}")
    if verdict in t.drift_verdicts:
        if labelled_days >= t.drift_min_new_labelled_days:
            result.fired.append(DRIFT)
            result.reasons.append(f"drift alert ({verdict}) with {labelled_days} new labelled days")
        else:
            result.checks["drift_waiting_for_labels"] = (
                f"{labelled_days} < {t.drift_min_new_labelled_days} labelled days"
            )

    last = last_attempt_as_of(retraining_events, before=as_of)
    since = max(cutoff, last) if last is not None else cutoff
    age_days = (as_of - since) / pd.Timedelta(days=1)
    result.checks["days_since_cutoff_or_last_attempt"] = round(age_days, 2)
    if age_days >= t.schedule_days:
        result.fired.append(SCHEDULE)
        result.reasons.append(f"{age_days:.0f} days since {since} (limit {t.schedule_days})")
    return result
