"""Retraining pipeline: candidate vs champion on the same unseen recent window.

Protocol, fixed in advance:

1. ``as_of`` is the newest labelled hour. Only labels with ``target_time <= as_of`` are used,
   so nothing from the future enters, even though ``clean.parquet`` holds the whole dataset.
2. The last ``eval_days`` before ``as_of`` are the **evaluation window**. Neither model trained
   on it. The candidate trains on an **expanding window**: everything from the configured train
   start up to the evaluation window, with the same embargo as the original split.
3. The candidate re-fits the champion's model family with the champion's tuned hyperparameters.
   This is a *refresh*, not a new model search; ``make train`` remains the way to research
   new models.
4. Gates (see ``gates.py``) decide: rejected / registered-but-kept-as-challenger / promoted.
5. What is gated is exactly what is deployed. The candidate is not refit on the evaluation
   window afterwards, because that model would never have been checked.

Every attempt is logged to MLflow (tag ``retraining=true``), written to ``reports/retraining``,
and recorded in the ``retraining_events`` table that the dashboard shows.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from aircast.config import (
    DataConfig,
    FeatureConfig,
    ModelConfig,
    MonitoringConfig,
    RegistryConfig,
    Settings,
)
from aircast.data.validate import build_timestamp, validate_raw
from aircast.features.build import TARGET, TARGET_TIME, build_training_table, feature_columns
from aircast.logging_utils import get_logger
from aircast.models import registry
from aircast.models import train as train_mod
from aircast.models.evaluate import regression_metrics
from aircast.retraining import gates
from aircast.retraining.triggers import TriggerResult, data_cutoff
from aircast.serving.prediction_store import PredictionStore

log = get_logger(__name__)

PROMOTED, KEPT, REJECTED, FAILED, ROLLED_BACK = (
    "promoted",
    "kept_champion",
    "rejected",
    "failed",
    "rolled_back",
)


@dataclass
class RetrainOutcome:
    decision: str
    as_of: str
    trigger: str
    champion_version_before: str | None = None
    candidate_version: str | None = None
    run_id: str | None = None
    eval_window: list[str] | None = None
    gates: list[gates.GateResult] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    trigger_details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "as_of": self.as_of,
            "trigger": self.trigger,
            "champion_version_before": self.champion_version_before,
            "candidate_version": self.candidate_version,
            "run_id": self.run_id,
            "eval_window": self.eval_window,
            "gates": [g.to_dict() for g in self.gates],
            "metrics": self.metrics,
            "reasons": self.reasons,
            "trigger_details": self.trigger_details,
        }


@dataclass
class Windows:
    train_start: pd.Timestamp
    eval_start: pd.Timestamp
    as_of: pd.Timestamp

    @property
    def eval_window(self) -> list[str]:
        return [self.eval_start.strftime("%Y-%m-%d"), self.as_of.strftime("%Y-%m-%d")]


def make_windows(as_of: pd.Timestamp, eval_days: int, dcfg: DataConfig) -> Windows:
    as_of = pd.Timestamp(as_of).floor("h")
    eval_start = (as_of + pd.Timedelta(hours=1) - pd.Timedelta(days=eval_days)).floor("D")
    return Windows(pd.Timestamp(dcfg.split.train[0]), eval_start, as_of)


def split_for_retraining(
    table: pd.DataFrame, w: Windows, embargo_hours: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, eval) rows. A row belongs to a period only if its forecast time AND its label
    time fall inside it, plus the embargo before the evaluation window."""
    ts, tt = table["timestamp"], table[TARGET_TIME]
    train_end = w.eval_start - pd.Timedelta(hours=1)
    train = table[
        (ts >= w.train_start)
        & (tt <= train_end)
        & (ts <= train_end - pd.Timedelta(hours=embargo_hours))
    ]
    evaluation = table[(ts >= w.eval_start) & (tt <= w.as_of)]
    order = ["timestamp", "station"]
    return (
        train.sort_values(order).reset_index(drop=True),
        evaluation.sort_values(order).reset_index(drop=True),
    )


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


def _metrics(y: pd.Series, pred: np.ndarray, thr: float, stations: pd.Series,
             persistence_mae: float | None = None) -> dict[str, Any]:  # fmt: skip
    return regression_metrics(y, pred, thr, stations, persistence_mae)


def _record(store: PredictionStore, outcome: RetrainOutcome, started: datetime,
            report_dir: Path) -> None:  # fmt: skip
    details = outcome.to_dict()
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp(outcome.as_of).strftime("%Y%m%dT%H%M")
    path = report_dir / f"retrain_{stamp}_{outcome.decision}.json"
    path.write_text(json.dumps(details, indent=2, default=str))
    store.save_retraining_event(
        {
            "started_at": started,
            "finished_at": _now(),
            "trigger": outcome.trigger[:64],
            "champion_version_before": outcome.champion_version_before,
            "candidate_version": outcome.candidate_version,
            "decision": outcome.decision,
        },
        details,
    )
    log.info("retraining %s (as of %s): %s; report %s", outcome.decision, outcome.as_of,
             "; ".join(outcome.reasons), path)  # fmt: skip


def retrain(
    *,
    as_of: pd.Timestamp,
    trigger: TriggerResult,
    clean: pd.DataFrame,
    raw: pd.DataFrame,
    dcfg: DataConfig,
    fcfg: FeatureConfig,
    model_cfg: ModelConfig,
    mon_cfg: MonitoringConfig,
    rcfg: RegistryConfig,
    settings: Settings,
    store: PredictionStore,
    report_dir: Path,
    params_override: dict[str, Any] | None = None,
) -> RetrainOutcome:
    """Run one retraining attempt and record it. Never raises: errors become ``failed``."""
    started = _now()
    outcome = RetrainOutcome(FAILED, str(pd.Timestamp(as_of)), trigger.label,
                             trigger_details=trigger.to_dict())  # fmt: skip
    try:
        _retrain(
            outcome, as_of=pd.Timestamp(as_of), clean=clean, raw=raw, dcfg=dcfg, fcfg=fcfg,
            model_cfg=model_cfg, mon_cfg=mon_cfg, rcfg=rcfg, settings=settings,
            params_override=params_override,
        )  # fmt: skip
    except Exception as exc:
        log.exception("retraining failed")
        outcome.decision = FAILED
        outcome.reasons.append(f"{type(exc).__name__}: {exc}")
    _record(store, outcome, started, report_dir)
    return outcome


def _retrain(  # noqa: PLR0915 (one linear, documented protocol; reads top to bottom)
    out: RetrainOutcome,
    *,
    as_of: pd.Timestamp,
    clean: pd.DataFrame,
    raw: pd.DataFrame,
    dcfg: DataConfig,
    fcfg: FeatureConfig,
    model_cfg: ModelConfig,
    mon_cfg: MonitoringConfig,
    rcfg: RegistryConfig,
    settings: Settings,
    params_override: dict[str, Any] | None,
) -> None:
    gcfg = mon_cfg.retraining.gates
    registry.configure(settings)
    features = feature_columns(fcfg)
    champion_model, champion = registry.load_model(rcfg, features)
    out.champion_version_before = champion.version
    cutoff = data_cutoff(champion.metadata)

    # ---- gate 1: data. The data that arrived since the champion's cutoff must validate.
    ts = build_timestamp(raw)
    new_raw = raw[(ts > cutoff) & (ts <= as_of)]
    report = validate_raw(new_raw, dcfg)
    g = gates.data_gate(report.passed, f"{len(new_raw)} new raw rows: {report.summary()}")
    out.gates.append(g)
    if not g.passed:
        out.decision = REJECTED
        out.reasons.append("data gate failed: new data did not pass validation")
        return

    # ---- windows and features (same shared feature code as training and serving)
    w = make_windows(as_of, mon_cfg.retraining.eval_days, dcfg)
    out.eval_window = w.eval_window
    table = build_training_table(clean[clean["timestamp"] <= as_of], fcfg)
    train, evaluation = split_for_retraining(table, w, dcfg.split.embargo_hours)
    if train.empty or evaluation.empty:
        out.decision = REJECTED
        out.reasons.append(f"not enough data: {len(train)} train / {len(evaluation)} eval rows")
        return
    X_tr, y_tr = train[features], train[TARGET]
    X_ev, y_ev = evaluation[features], evaluation[TARGET]
    thr = fcfg.event_threshold

    # ---- candidate: the champion's family + tuned params, refit on the expanding window
    name = str(champion.metadata["model_name"])
    if name not in model_cfg.candidates:
        raise ValueError(f"champion family {name!r} is not in configs/model.yaml")
    params = {**champion.metadata.get("params", {}), **(params_override or {})}
    t0 = time.perf_counter()
    candidate = train_mod._build_candidate(name, params, fcfg, model_cfg).fit(X_tr, y_tr)
    fit_seconds = time.perf_counter() - t0

    # ---- score candidate, champion and persistence on the SAME rows
    stations = evaluation["station"]
    pers = _metrics(y_ev, X_ev["pm25_lag_0"].to_numpy(dtype="float64"), thr, stations)
    cand_pred = np.asarray(candidate.predict(X_ev), dtype="float64")
    cand = _metrics(y_ev, cand_pred, thr, stations, pers["mae"])
    champ_pred = np.asarray(champion_model.predict(X_ev), dtype="float64")
    champ = _metrics(y_ev, champ_pred, thr, stations, pers["mae"])
    out.metrics = {"candidate": cand, "champion": champ, "persistence": pers,
                   "n_train_rows": len(train), "n_eval_rows": len(evaluation),
                   "fit_seconds": round(fit_seconds, 1)}  # fmt: skip
    log.info("eval %s: candidate MAE %.2f | champion v%s MAE %.2f | persistence MAE %.2f",
             w.eval_window, cand["mae"], champion.version, champ["mae"], pers["mae"])  # fmt: skip

    # ---- gate 2: absolute
    g_abs = gates.absolute_gate(cand_pred, cand, pers, gcfg)
    out.gates.append(g_abs)

    metadata = {
        "approved": g_abs.passed,
        "min_skill_vs_persistence": gcfg.min_skill_vs_persistence,
        "model_name": name,
        "estimator_family": model_cfg.candidates[name].estimator or name,
        "target_transform": model_cfg.candidates[name].target_transform
        or model_cfg.tuning.target_transform,
        "params": params,
        "feature_columns": features,
        "horizon_hours": fcfg.horizon_hours,
        "event_threshold": thr,
        "stations": sorted(train["station"].unique().tolist()),
        "train_window": [str(train["timestamp"].min()), str(train["timestamp"].max())],
        "eval_window": w.eval_window,
        "data_cutoff": str(as_of),
        "n_train_rows": len(train),
        "selection_metric": "retraining_refit",
        "retrained_from": champion.version,
        "trigger": out.trigger,
        "validation_metrics": cand,
        "test_metrics": cand,
        "champion_metrics_same_window": champ,
        "data_sha256": train_mod._data_sha(dcfg),
        "git_commit": train_mod._git_commit(),
        "git_dirty": train_mod._git_dirty(),
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(UTC).isoformat(),
        "random_seed": model_cfg.random_seed,
    }
    result = train_mod.TrainingResult(
        experiments=[
            train_mod.ExperimentResult("persistence", {}, pers, is_baseline=True),
            train_mod.ExperimentResult(
                f"champion_v{champion.version}", {}, champ, is_baseline=True
            ),
            train_mod.ExperimentResult(name, params, cand, fit_seconds=fit_seconds),
        ],
        selected=name,
        selected_params=params,
        model=candidate,
        test=cand,
        test_baselines={"persistence": pers, "champion": champ},
        metadata=metadata,
        input_example=X_tr.head(5).reset_index(drop=True),
    )
    run_id, model_uri = registry.log_training_run(
        result, rcfg, settings, run_name=f"retrain-{name}-{as_of:%Y%m%d}",
        extra_tags={"retraining": "true", "trigger": out.trigger,
                    "retrained_from": champion.version},
    )  # fmt: skip
    out.run_id = run_id
    if not g_abs.passed:
        out.decision = REJECTED
        out.reasons.append("absolute gate failed; run logged in MLflow but NOT registered")
        return

    version = registry.register_version(run_id, model_uri, metadata, rcfg)
    out.candidate_version = version

    # ---- gate 4: serving. Load it back exactly as the API does and compare golden rows.
    golden = X_ev.sample(n=min(gcfg.golden_rows, len(X_ev)), random_state=model_cfg.random_seed)
    loaded, _ = registry.load_model(rcfg, features, alias=rcfg.aliases.challenger)
    g_srv = gates.serving_gate(loaded.predict(golden), candidate.predict(golden), gcfg.golden_rtol)
    out.gates.append(g_srv)
    if not g_srv.passed:
        registry.reject_version(version, rcfg, "serving gate failed: " + "; ".join(g_srv.reasons))
        out.decision = REJECTED
        out.reasons.append("serving gate failed; version marked rejected")
        return

    # ---- gate 3: relative, same window for both models
    decision = registry.decide_promotion(
        metadata,
        {"approved": True, "eval_window": w.eval_window, "test_metrics": champ},
        rcfg,
    )
    out.gates.append(gates.GateResult("relative", decision.promote, decision.reasons))
    if decision.promote:
        reason = f"retraining ({out.trigger}): " + "; ".join(decision.reasons)
        registry.promote(version, rcfg, reason)
        out.decision = PROMOTED
        out.reasons.append(f"v{version} promoted over v{champion.version}")
    else:
        out.decision = KEPT
        out.reasons.append(f"v{version} stays {rcfg.aliases.challenger}; champion "
                           f"v{champion.version} keeps serving")  # fmt: skip


def record_rollback(store: PredictionStore, restored: str, previous: str | None,
                    reason: str, report_dir: Path) -> None:  # fmt: skip
    """Rollbacks are part of the retraining history too."""
    now = _now()
    outcome = RetrainOutcome(ROLLED_BACK, str(pd.Timestamp(now)), "manual_rollback",
                             champion_version_before=previous, candidate_version=restored,
                             reasons=[reason])  # fmt: skip
    _record(store, outcome, now, report_dir)
