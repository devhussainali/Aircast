"""Experiment tracking and model registry (MLflow).

Vocabulary, in plain language:

* **Run**: one training execution. It stores parameters, metrics and files ("artifacts").
* **Registered model**: a named slot ("aircast-pm25") that holds numbered *versions*.
* **Alias**: a movable label on one version. The API loads ``champion``, so promoting or rolling
  back means moving a label, with no code change and no redeploy.
* **Tags**: key/value notes on a version, such as ``validation_status=approved``. The API
  refuses any version that is not tagged approved.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import sklearn

from aircast.config import RegistryConfig, Settings
from aircast.logging_utils import get_logger
from aircast.models.train import TrainingResult

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature

log = get_logger(__name__)
for noisy in ("mlflow", "alembic"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

APPROVED = "approved"

# MLflow saves scikit-learn models with *skops* (not pickle): loading can only rebuild types on
# an allow-list, so a tampered model file cannot run arbitrary code. These are the only extra
# types our pipelines need; anything else fails loudly at log time.
#
# Tree (RandomForest) and TreePredictor (HistGradientBoosting) are flagged by skops because a
# *maliciously crafted* file could make predict() read out-of-bounds memory. We trust them ONLY
# because every model in our registry is produced by our own training pipeline; never register
# model files from elsewhere. Access to the registry/artifact store must be restricted accordingly.
SKOPS_TRUSTED_TYPES = [
    "aircast.models.pipelines.expm1_clip",
    "numpy.dtype",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.tree._tree.Tree",
]


class ModelRegistryError(RuntimeError):
    """The registry is not in a state that allows the requested operation."""


@dataclass
class PromotionDecision:
    promote: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class VersionInfo:
    version: str
    run_id: str
    aliases: list[str]
    tags: dict[str, str]
    metadata: dict[str, Any]

    @property
    def approved(self) -> bool:
        return self.tags.get("validation_status") == APPROVED


def feature_schema_hash(columns: list[str]) -> str:
    """Fingerprint of the feature list. The API compares it with the code it is running."""
    return hashlib.sha256(json.dumps(columns).encode()).hexdigest()[:16]


def configure(settings: Settings) -> MlflowClient:
    mlflow.set_tracking_uri(settings.tracking_uri)
    return MlflowClient()


def _experiment_id(name: str, settings: Settings) -> str:
    exp = mlflow.get_experiment_by_name(name)
    if exp is not None:
        return str(exp.experiment_id)
    # With a local SQLite backend, pin artifacts inside the project. A tracking server manages
    # its own artifact store, so we let it choose.
    location = (
        settings.artifact_root.as_uri() if settings.tracking_uri.startswith("sqlite") else None
    )
    return str(mlflow.create_experiment(name, artifact_location=location))


def _scalar_metrics(prefix: str, metrics: dict[str, Any] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in (metrics or {}).items():
        if isinstance(v, int | float):
            out[f"{prefix}_{k}"] = float(v)
        elif k == "mae_by_station" and isinstance(v, dict):
            out.update({f"{prefix}_mae_{s}": float(m) for s, m in v.items()})
    return out


def log_training_run(
    result: TrainingResult,
    rcfg: RegistryConfig,
    settings: Settings,
    extra_artifacts: list[Path] | None = None,
    *,
    run_name: str | None = None,
    extra_tags: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Log one training execution: a parent run plus one nested run per candidate model.

    Returns ``(run_id, model_uri)``.
    """
    client = configure(settings)
    exp_id = _experiment_id(rcfg.experiment_name, settings)
    meta = result.metadata
    tags = {
        "approved": str(meta["approved"]).lower(),
        "selected_model": result.selected,
        "git_commit": str(meta.get("git_commit")),
        "git_dirty": str(meta.get("git_dirty")),
        "data_sha256": str(meta.get("data_sha256")),
        "feature_schema_hash": feature_schema_hash(meta["feature_columns"]),
        **(extra_tags or {}),
    }
    with mlflow.start_run(
        experiment_id=exp_id, run_name=run_name or f"train-{result.selected}", tags=tags
    ) as run:
        for exp in result.experiments:
            with mlflow.start_run(experiment_id=exp_id, run_name=exp.name, nested=True):
                mlflow.set_tag("baseline", str(exp.is_baseline).lower())
                mlflow.log_params({f"model.{k}": v for k, v in exp.params.items()})
                metrics = _scalar_metrics("val", exp.validation)
                if exp.cv_mae is not None:
                    metrics["cv_mae"] = exp.cv_mae
                metrics["fit_seconds"] = exp.fit_seconds
                mlflow.log_metrics(metrics)

        mlflow.log_params({f"model.{k}": v for k, v in result.selected_params.items()})
        mlflow.log_params(
            {
                "model_name": meta["model_name"],
                "estimator_family": meta["estimator_family"],
                "target_transform": meta["target_transform"],
                "horizon_hours": meta["horizon_hours"],
                "n_features": len(meta["feature_columns"]),
                "n_train_rows": meta["n_train_rows"],
                "train_window": " -> ".join(meta["train_window"]),
                "random_seed": meta["random_seed"],
            }
        )
        mlflow.log_metrics(_scalar_metrics("val", meta["validation_metrics"]))
        mlflow.log_metrics(_scalar_metrics("test", meta["test_metrics"]))
        for name, m in result.test_baselines.items():
            mlflow.log_metric(f"test_{name}_mae", float(m["mae"]))

        example = result.input_example
        signature = infer_signature(example, result.model.predict(example))
        model_info = mlflow.sklearn.log_model(
            result.model,
            name="model",
            signature=signature,
            input_example=example,
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
            # Explicit requirements: no slow, guess-based environment inference.
            pip_requirements=[f"scikit-learn=={sklearn.__version__}", f"pandas=={pd.__version__}"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metadata.json"
            path.write_text(json.dumps(meta, indent=2, default=str))
            mlflow.log_artifact(str(path))
        for extra in extra_artifacts or []:
            if extra.exists():
                mlflow.log_artifact(str(extra), artifact_path="context")
        run_id: str = run.info.run_id
    log.info("logged MLflow run %s (experiment %s)", run_id, rcfg.experiment_name)
    del client
    return run_id, str(model_info.model_uri)


def register_version(
    run_id: str, model_uri: str, metadata: dict[str, Any], rcfg: RegistryConfig
) -> str:
    """Register the run's model as a new version. Refuses models that failed the quality gates."""
    if not metadata.get("approved"):
        raise ModelRegistryError(f"run {run_id} did not pass the quality gates; not registering")
    client = MlflowClient()
    mv = mlflow.register_model(model_uri, rcfg.registered_model_name)
    test = metadata.get("test_metrics") or {}
    version_tags = {
        "validation_status": APPROVED,
        "run_id": run_id,
        "model_name": metadata["model_name"],
        "feature_schema_hash": feature_schema_hash(metadata["feature_columns"]),
        "eval_window": "test:" + json.dumps(metadata.get("eval_window")),
        "test_mae": f"{test.get('mae', float('nan')):.4f}",
        "test_skill_vs_persistence": f"{test.get('skill_vs_persistence', float('nan')):.4f}",
        "data_sha256": str(metadata.get("data_sha256")),
        "git_commit": str(metadata.get("git_commit")),
        "git_dirty": str(metadata.get("git_dirty")),
        "trained_at": str(metadata.get("trained_at")),
    }
    for k, v in version_tags.items():
        client.set_model_version_tag(rcfg.registered_model_name, mv.version, k, v)
    client.set_registered_model_alias(rcfg.registered_model_name, rcfg.aliases.challenger,
                                      mv.version)  # fmt: skip
    log.info("registered %s version %s (alias %s)", rcfg.registered_model_name, mv.version,
             rcfg.aliases.challenger)  # fmt: skip
    return str(mv.version)


def _metadata_for_run(run_id: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        local = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="metadata.json", dst_path=tmp
        )
        content: dict[str, Any] = json.loads(Path(local).read_text())
    return content


def get_version(
    rcfg: RegistryConfig, alias: str | None = None, version: str | None = None
) -> VersionInfo | None:
    client = MlflowClient()
    try:
        if alias is not None:
            mv = client.get_model_version_by_alias(rcfg.registered_model_name, alias)
        else:
            mv = client.get_model_version(rcfg.registered_model_name, str(version))
    except MlflowException:
        return None
    return VersionInfo(
        version=str(mv.version),
        run_id=str(mv.run_id),
        aliases=list(mv.aliases),
        tags=dict(mv.tags),
        metadata=_metadata_for_run(str(mv.run_id)),
    )


def decide_promotion(
    candidate: dict[str, Any], champion: dict[str, Any] | None, rcfg: RegistryConfig
) -> PromotionDecision:
    """Apply the promotion rules from ``configs/registry.yaml`` to two models' metadata."""
    if not candidate.get("approved"):
        return PromotionDecision(False, ["candidate did not pass the quality gates"])
    if champion is None:
        return PromotionDecision(True, ["no current champion; first approved model"])

    window_c, window_p = candidate.get("eval_window"), champion.get("eval_window")
    if window_c != window_p:
        return PromotionDecision(
            False,
            [f"evaluation windows differ ({window_c} vs {window_p}); a same-window comparison "
             "is required (the retraining pipeline evaluates both models on one window)"],
        )  # fmt: skip
    rules = rcfg.promotion
    c, p = candidate["test_metrics"], champion["test_metrics"]
    reasons: list[str] = []
    ok = True
    needed = p["mae"] * (1 - rules.min_relative_mae_improvement)
    if c["mae"] <= needed:
        reasons.append(f"MAE {c['mae']:.2f} <= {needed:.2f} (champion {p['mae']:.2f})")
    else:
        ok = False
        reasons.append(f"MAE {c['mae']:.2f} not better than required {needed:.2f}")
    if c["event_recall"] < p["event_recall"] - rules.max_event_recall_drop:
        ok = False
        reasons.append(f"event recall dropped {p['event_recall']:.3f} -> {c['event_recall']:.3f}")
    worse = {
        s: (m, p["mae_by_station"][s])
        for s, m in c.get("mae_by_station", {}).items()
        if s in p.get("mae_by_station", {})
        and m > p["mae_by_station"][s] * (1 + rules.max_station_mae_degradation)
    }
    if worse:
        ok = False
        reasons.append(f"stations degraded beyond limit: {sorted(worse)}")
    return PromotionDecision(ok, reasons)


def promote(version: str, rcfg: RegistryConfig, reason: str) -> None:
    """Move ``champion`` to ``version``; the old champion becomes ``previous_champion``."""
    client = MlflowClient()
    name, a = rcfg.registered_model_name, rcfg.aliases
    target = get_version(rcfg, version=version)
    if target is None:
        raise ModelRegistryError(f"version {version} does not exist")
    if not target.approved:
        raise ModelRegistryError(f"version {version} is not approved; refusing to promote")
    current = get_version(rcfg, alias=a.champion)
    if current is not None and current.version == version:
        log.info("version %s is already champion", version)
        return
    if current is not None:
        client.set_registered_model_alias(name, a.previous, current.version)
    client.set_registered_model_alias(name, a.champion, version)
    if a.challenger in target.aliases:
        client.delete_registered_model_alias(name, a.challenger)
    client.set_model_version_tag(name, version, "promoted_at", datetime.now(UTC).isoformat())
    client.set_model_version_tag(name, version, "promotion_reason", reason)
    log.info("promoted version %s to %s (%s)", version, a.champion, reason)


def rollback(rcfg: RegistryConfig, reason: str = "manual rollback") -> str:
    """Make ``previous_champion`` the champion again. Returns the restored version."""
    client = MlflowClient()
    name, a = rcfg.registered_model_name, rcfg.aliases
    previous = get_version(rcfg, alias=a.previous)
    current = get_version(rcfg, alias=a.champion)
    if previous is None:
        raise ModelRegistryError("no previous_champion to roll back to")
    client.set_registered_model_alias(name, a.champion, previous.version)
    client.delete_registered_model_alias(name, a.previous)
    if current is not None:
        client.set_model_version_tag(name, current.version, "rolled_back_at",
                                     datetime.now(UTC).isoformat())  # fmt: skip
        client.set_model_version_tag(name, current.version, "rollback_reason", reason)
    log.warning("rolled back: champion is now version %s (was %s)", previous.version,
                current.version if current else None)  # fmt: skip
    return previous.version


def reject_version(version: str, rcfg: RegistryConfig, reason: str) -> None:
    """Withdraw approval from a registered version (it can then never be loaded or promoted)."""
    client = MlflowClient()
    name = rcfg.registered_model_name
    info = get_version(rcfg, version=version)
    if info is None:
        raise ModelRegistryError(f"version {version} does not exist")
    if rcfg.aliases.champion in info.aliases:
        raise ModelRegistryError(f"version {version} is champion; roll back before rejecting")
    for alias in info.aliases:
        client.delete_registered_model_alias(name, alias)
    client.set_model_version_tag(name, version, "validation_status", "rejected")
    client.set_model_version_tag(name, version, "rejection_reason", reason)
    log.warning("version %s rejected: %s", version, reason)


def load_model(
    rcfg: RegistryConfig, expected_features: list[str], alias: str | None = None
) -> tuple[Any, VersionInfo]:
    """Load a model by alias (default ``champion``) and refuse anything unsafe to serve."""
    alias = alias or rcfg.aliases.champion
    info = get_version(rcfg, alias=alias)
    if info is None:
        raise ModelRegistryError(f"no model has alias {alias!r}; train and promote one first")
    if not info.approved:
        raise ModelRegistryError(f"version {info.version} is not approved; refusing to load")
    expected = feature_schema_hash(expected_features)
    if info.tags.get("feature_schema_hash") != expected:
        raise ModelRegistryError(
            f"version {info.version} was trained with a different feature schema "
            f"({info.tags.get('feature_schema_hash')} != {expected}); retrain it"
        )
    model = mlflow.sklearn.load_model(f"models:/{rcfg.registered_model_name}@{alias}")
    return model, info


def load_model_version(
    rcfg: RegistryConfig, version: str, expected_features: list[str]
) -> tuple[Any, VersionInfo]:
    """Load a specific version (used by monitoring to analyse the version that predicted)."""
    info = get_version(rcfg, version=version)
    if info is None:
        raise ModelRegistryError(f"version {version} does not exist")
    if info.tags.get("feature_schema_hash") != feature_schema_hash(expected_features):
        raise ModelRegistryError(f"version {version} has a different feature schema")
    model = mlflow.sklearn.load_model(f"models:/{rcfg.registered_model_name}/{version}")
    return model, info


def list_versions(rcfg: RegistryConfig) -> list[dict[str, Any]]:
    client = MlflowClient()
    try:
        versions = client.search_model_versions(f"name = '{rcfg.registered_model_name}'")
        # Version search does not fill in aliases; the registered model holds alias -> version.
        alias_map = client.get_registered_model(rcfg.registered_model_name).aliases
    except MlflowException:
        return []
    by_version: dict[str, list[str]] = {}
    for alias, ver in alias_map.items():
        by_version.setdefault(str(ver), []).append(alias)
    rows = [
        {
            "version": int(v.version),
            "aliases": ",".join(sorted(by_version.get(str(v.version), []))),
            "status": v.tags.get("validation_status"),
            "model": v.tags.get("model_name"),
            "test_mae": v.tags.get("test_mae"),
            "test_skill": v.tags.get("test_skill_vs_persistence"),
            "trained_at": v.tags.get("trained_at"),
            "rolled_back": "rolled_back_at" in v.tags,
        }
        for v in versions
    ]
    return sorted(rows, key=lambda r: r["version"])
