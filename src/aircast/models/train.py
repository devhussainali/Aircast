"""Stages 6-10 — Baselines, model experiments, tuning, evaluation and selection.

Protocol (fixed in advance, so results cannot be cherry-picked):

1. Fit baselines and candidates on TRAIN. Hyperparameters are tuned with ``TimeSeriesSplit``
   *inside* TRAIN (each fold validates on data later than it trained on).
2. Score everything on VALIDATION. The candidate with the lowest validation MAE wins —
   but only if it beats persistence by ``min_skill_vs_persistence``; otherwise training fails.
3. Refit the winner on TRAIN+VALIDATION and score it ONCE on TEST, the number we report.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from aircast.config import DataConfig, FeatureConfig, ModelConfig
from aircast.features.build import TARGET, build_training_table, feature_columns
from aircast.features.split import split_table
from aircast.logging_utils import get_logger
from aircast.models.evaluate import regression_metrics
from aircast.models.pipelines import BASELINES, build_estimator, search_space

log = get_logger(__name__)


class ModelQualityError(RuntimeError):
    """No candidate met the minimum quality bar."""


@dataclass
class ExperimentResult:
    name: str
    params: dict[str, Any]
    validation: dict[str, Any]
    cv_mae: float | None = None
    fit_seconds: float = 0.0
    is_baseline: bool = False

    def summary_row(self) -> dict[str, Any]:
        v = self.validation
        return {
            "model": self.name,
            "baseline": self.is_baseline,
            "cv_mae": None if self.cv_mae is None else round(self.cv_mae, 3),
            "val_mae": round(v["mae"], 3),
            "val_rmse": round(v["rmse"], 3),
            "val_r2": round(v["r2"], 4),
            "val_skill": round(v.get("skill_vs_persistence", 0.0), 4),
            "val_event_recall": round(v["event_recall"], 4),
            "val_event_precision": round(v["event_precision"], 4),
            "fit_seconds": round(self.fit_seconds, 1),
        }


@dataclass
class TrainingResult:
    experiments: list[ExperimentResult]
    selected: str
    selected_params: dict[str, Any]
    model: BaseEstimator
    test: dict[str, Any] | None
    test_baselines: dict[str, dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)
    input_example: pd.DataFrame | None = None  # a few real rows, logged with the model


def _xy(df: pd.DataFrame, fcfg: FeatureConfig) -> tuple[pd.DataFrame, pd.Series]:
    return df[feature_columns(fcfg)], df[TARGET]


def _fit_candidate(
    name: str, X: pd.DataFrame, y: pd.Series, fcfg: FeatureConfig, mcfg: ModelConfig
) -> tuple[BaseEstimator, dict[str, Any], float | None]:
    ccfg = mcfg.candidates[name]
    est = _build_candidate(name, ccfg.params, fcfg, mcfg)
    if not ccfg.search or ccfg.n_iter == 0:
        return est.fit(X, y), dict(ccfg.params), None
    space = search_space(est, ccfg.search)
    n_combos = int(np.prod([len(v) for v in space.values()]))
    search = RandomizedSearchCV(
        est,
        space,
        n_iter=min(ccfg.n_iter, n_combos),
        cv=TimeSeriesSplit(n_splits=mcfg.tuning.cv_splits),
        scoring="neg_mean_absolute_error",
        random_state=mcfg.random_seed,
        refit=True,
        n_jobs=1,  # the models themselves are multi-threaded
    )
    search.fit(X, y)
    best = {k.split("__")[-1]: v for k, v in search.best_params_.items()}
    return search.best_estimator_, {**ccfg.params, **best}, float(-search.best_score_)


def _build_candidate(
    name: str, params: dict[str, Any], fcfg: FeatureConfig, mcfg: ModelConfig
) -> BaseEstimator:
    ccfg = mcfg.candidates[name]
    family = ccfg.estimator or name
    transform = ccfg.target_transform or mcfg.tuning.target_transform
    return build_estimator(family, params, fcfg, mcfg.random_seed, transform)


def select_best(results: list[ExperimentResult], mcfg: ModelConfig) -> ExperimentResult:
    """Lowest validation MAE among candidates that satisfy every constraint.

    1. Event recall >= ``min_event_recall_vs_persistence`` x persistence's recall
       (an early-warning system must not miss more pollution events than the naive forecast).
    2. MAE skill vs persistence >= ``min_skill_vs_persistence``.
    """
    persistence = next(r for r in results if r.name == "persistence")
    min_recall = mcfg.min_event_recall_vs_persistence * persistence.validation["event_recall"]
    models = [r for r in results if not r.is_baseline]
    eligible = [r for r in models if r.validation["event_recall"] >= min_recall]
    if not eligible:
        raise ModelQualityError(
            f"no candidate reaches event recall >= {min_recall:.3f} (persistence-relative): "
            + ", ".join(f"{r.name}={r.validation['event_recall']:.3f}" for r in models)
        )
    best = min(eligible, key=lambda r: r.validation["mae"])
    skill = best.validation["skill_vs_persistence"]
    if skill < mcfg.min_skill_vs_persistence:
        raise ModelQualityError(
            f"best model {best.name} has skill {skill:.3f} < required "
            f"{mcfg.min_skill_vs_persistence:.3f} vs persistence"
        )
    return best


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=True, timeout=5)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _git_commit() -> str | None:
    # Inside a container there is no .git; the image records its commit at build time.
    return _git("rev-parse", "HEAD") or os.environ.get("AIRCAST_GIT_COMMIT") or None


# Paths whose content determines the model. Generated reports and dvc.lock are excluded: DVC
# rewrites them *during* a run, which would otherwise always mark the run as dirty.
_CODE_PATHS = ("src", "configs", "pyproject.toml", "uv.lock", "dvc.yaml")


def _git_dirty() -> bool | None:
    """True if code/config differ from the recorded commit (then the commit alone is not
    enough to reproduce the model)."""
    status = _git("status", "--porcelain", "--untracked-files=no", "--", *_CODE_PATHS)
    if status is not None:
        return bool(status)
    baked = os.environ.get("AIRCAST_GIT_DIRTY", "").lower()
    return {"true": True, "false": False}.get(baked)  # unknown -> None


def _data_sha(dcfg: DataConfig) -> str | None:
    manifest = dcfg.paths.raw_dir / "manifest.json"
    return json.loads(manifest.read_text()).get("sha256") if manifest.exists() else None


def run_experiments(
    clean: pd.DataFrame,
    dcfg: DataConfig,
    fcfg: FeatureConfig,
    mcfg: ModelConfig,
    candidates: list[str] | None = None,
) -> TrainingResult:
    table = build_training_table(clean, fcfg)
    parts = split_table(table, dcfg.split, fcfg)
    train, val, test = parts["train"], parts["validation"], parts["test"]
    if train.empty or val.empty:
        raise ValueError("train and validation periods must both contain rows")
    log.info("rows: train=%d validation=%d test=%d", len(train), len(val), len(test))
    X_tr, y_tr = _xy(train, fcfg)
    X_va, y_va = _xy(val, fcfg)
    thr = fcfg.event_threshold

    results: list[ExperimentResult] = []
    persistence_mae: float | None = None
    for name in BASELINES:
        est = build_estimator(name, {}, fcfg, mcfg.random_seed, "none").fit(X_tr, y_tr)
        metrics = regression_metrics(y_va, est.predict(X_va), thr, val["station"], persistence_mae)
        persistence_mae = persistence_mae or metrics["mae"]
        metrics["skill_vs_persistence"] = 1.0 - metrics["mae"] / persistence_mae
        results.append(ExperimentResult(name, {}, metrics, is_baseline=True))
        log.info("baseline %-12s val MAE=%.2f", name, metrics["mae"])

    for name in candidates or list(mcfg.candidates):
        t0 = time.perf_counter()
        est, params, cv_mae = _fit_candidate(name, X_tr, y_tr, fcfg, mcfg)
        elapsed = time.perf_counter() - t0
        metrics = regression_metrics(y_va, est.predict(X_va), thr, val["station"], persistence_mae)
        results.append(ExperimentResult(name, params, metrics, cv_mae, elapsed))
        log.info("model %-14s val MAE=%.2f skill=%.3f (%.0fs) params=%s", name, metrics["mae"],
                 metrics["skill_vs_persistence"], elapsed, params)  # fmt: skip

    best = select_best(results, mcfg)
    log.info("selected %s (validation MAE %.2f)", best.name, best.validation["mae"])

    # Refit the winner (with its tuned params, no new search) on train+validation.
    full = pd.concat([train, val], ignore_index=True)
    X_full, y_full = _xy(full, fcfg)
    final = _build_candidate(best.name, best.params, fcfg, mcfg).fit(X_full, y_full)

    test_metrics: dict[str, Any] | None = None
    test_baselines: dict[str, dict[str, Any]] = {}
    if not test.empty:
        X_te, y_te = _xy(test, fcfg)
        for name in BASELINES:
            b = build_estimator(name, {}, fcfg, mcfg.random_seed, "none").fit(X_full, y_full)
            test_baselines[name] = regression_metrics(y_te, b.predict(X_te), thr, test["station"])
        p_mae = test_baselines["persistence"]["mae"]
        test_metrics = regression_metrics(y_te, final.predict(X_te), thr, test["station"], p_mae)
        log.info("TEST (touched once): MAE=%.2f skill=%.3f", test_metrics["mae"],
                 test_metrics["skill_vs_persistence"])  # fmt: skip

    # Acceptance check on TEST (not used for *selection*, only pass/fail): the model must also
    # beat persistence on the untouched period, or it is not approved for deployment.
    passes_test_gate = (
        test_metrics is None
        or test_metrics["skill_vs_persistence"] >= mcfg.min_skill_vs_persistence
    )
    if not passes_test_gate:
        log.error("model %s FAILS the test-period quality gate (skill %.3f < %.3f): NOT approved",
                  best.name, test_metrics["skill_vs_persistence"] if test_metrics else float("nan"),
                  mcfg.min_skill_vs_persistence)  # fmt: skip

    metadata = {
        "approved": passes_test_gate,
        "min_skill_vs_persistence": mcfg.min_skill_vs_persistence,
        "model_name": best.name,
        "estimator_family": mcfg.candidates[best.name].estimator or best.name,
        "target_transform": mcfg.candidates[best.name].target_transform
        or mcfg.tuning.target_transform,
        "selection_constraints": {
            "min_skill_vs_persistence": mcfg.min_skill_vs_persistence,
            "min_event_recall_vs_persistence": mcfg.min_event_recall_vs_persistence,
        },
        "params": best.params,
        "feature_columns": feature_columns(fcfg),
        "horizon_hours": fcfg.horizon_hours,
        "event_threshold": thr,
        "stations": sorted(full["station"].unique().tolist()),
        "train_window": [str(full["timestamp"].min()), str(full["timestamp"].max())],
        # Metrics are only comparable between models evaluated on the same window.
        "eval_window": list(dcfg.split.test),
        "n_train_rows": len(full),
        "selection_metric": "validation_mae",
        "validation_metrics": best.validation,
        "test_metrics": test_metrics,
        "data_sha256": _data_sha(dcfg),
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "trained_at": datetime.now(UTC).isoformat(),
        "random_seed": mcfg.random_seed,
    }
    return TrainingResult(results, best.name, best.params, final, test_metrics, test_baselines,
                          metadata, X_full.head(5).reset_index(drop=True))  # fmt: skip


def save_training_outputs(result: TrainingResult, report_dir: Path) -> None:
    """Write human-readable reports. The MODEL itself lives only in the MLflow registry, so
    there is exactly one place the API can load it from."""
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metadata.json").write_text(json.dumps(result.metadata, indent=2, default=str))
    # Small flat metrics file: tracked by DVC (`dvc metrics show / diff`).
    flat = {
        "selected": result.selected,
        "approved": result.metadata["approved"],
        "val_mae": result.metadata["validation_metrics"]["mae"],
        **{f"test_{k}": v for k, v in (result.test or {}).items() if isinstance(v, float)},
    }
    (report_dir / "metrics.json").write_text(json.dumps(flat, indent=2))

    rows = [r.summary_row() for r in result.experiments]
    pd.DataFrame(rows).to_csv(report_dir / "experiments.csv", index=False)
    payload = {
        "selected": result.selected,
        "experiments": [r.__dict__ for r in result.experiments],
        "test": result.test,
        "test_baselines": result.test_baselines,
    }
    (report_dir / "experiments.json").write_text(json.dumps(payload, indent=2, default=str))


def refit_clone(estimator: BaseEstimator, X: pd.DataFrame, y: pd.Series) -> BaseEstimator:
    """Fresh, unfitted copy fitted on new data (used by retraining)."""
    return clone(estimator).fit(X, y)
