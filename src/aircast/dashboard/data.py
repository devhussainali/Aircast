"""Dashboard data access. Every number shown comes from a real backend:

* the prediction API (health, model info, live forecasts),
* the MLflow tracking server / registry (experiment history, versions),
* the operational database (predictions, ground truth, monitoring, retraining).

Nothing is cached in the dashboard itself except what Streamlit caches for speed. If a source
is unreachable, functions return a :class:`Result` with an error so the page can say so,
never a fabricated placeholder.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import httpx
import pandas as pd

from aircast.config import RegistryConfig, Settings
from aircast.serving.prediction_store import PredictionStore

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
# A dashboard must answer quickly: MLflow's client otherwise retries an unreachable server with
# exponential back-off for minutes before giving up.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")


@dataclass
class Result:
    ok: bool
    data: Any = None
    error: str | None = None
    status_code: int | None = None


# ---------------------------------------------------------------- API


def api_get(base_url: str, path: str, timeout: float = 5.0) -> Result:
    try:
        r = httpx.get(f"{base_url.rstrip('/')}{path}", timeout=timeout)
    except httpx.HTTPError as exc:
        return Result(False, error=f"API unreachable at {base_url}: {exc}")
    try:
        body = r.json()
    except ValueError:
        body = r.text
    if r.status_code >= 400:
        detail = body.get("detail") if isinstance(body, dict) else body
        return Result(False, data=body, error=str(detail), status_code=r.status_code)
    return Result(True, data=body, status_code=r.status_code)


def api_predict(base_url: str, payload: dict[str, Any], timeout: float = 15.0) -> Result:
    try:
        r = httpx.post(
            f"{base_url.rstrip('/')}/predict",
            json=payload,
            headers={"X-AirCast-Source": "dashboard"},
            timeout=timeout,
        )
    except httpx.HTTPError as exc:
        return Result(False, error=f"API unreachable at {base_url}: {exc}")
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    if r.status_code != 200:
        return Result(
            False, data=body, error=str(body.get("detail", r.text)), status_code=r.status_code
        )
    return Result(True, data=body, status_code=200)


# ---------------------------------------------------------------- MLflow


def registry_versions(settings: Settings, rcfg: RegistryConfig) -> Result:
    from aircast.models import registry  # noqa: PLC0415  (mlflow import is slow)

    try:
        registry.configure(settings)
        return Result(True, pd.DataFrame(registry.list_versions(rcfg)))
    except Exception as exc:
        return Result(False, error=f"MLflow registry unavailable: {exc}")


def experiment_runs(settings: Settings, rcfg: RegistryConfig) -> Result:
    """All runs of the experiment: parent (training) runs and nested candidate runs."""
    from aircast.models import registry  # noqa: PLC0415

    try:
        registry.configure(settings)
        import mlflow  # noqa: PLC0415

        runs = mlflow.search_runs(experiment_names=[rcfg.experiment_name], output_format="pandas")
    except Exception as exc:
        return Result(False, error=f"MLflow tracking unavailable: {exc}")
    if not isinstance(runs, pd.DataFrame) or runs.empty:
        return Result(True, pd.DataFrame())
    return Result(True, runs)


def training_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Parent runs only (one per `aircast train`), newest first, with the headline numbers."""
    if runs.empty:
        return runs
    parent_col = "tags.mlflow.parentRunId"
    parents = runs[runs[parent_col].isna()] if parent_col in runs else runs
    cols = {
        "start_time": "started",
        "tags.mlflow.runName": "run",
        "status": "status",
        "tags.approved": "approved",
        "params.model_name": "selected model",
        "metrics.val_mae": "val MAE",
        "metrics.test_mae": "test MAE",
        "metrics.test_skill_vs_persistence": "test skill",
        "metrics.test_event_recall": "test event recall",
        "tags.git_commit": "git commit",
        "run_id": "run_id",
    }
    present = {k: v for k, v in cols.items() if k in parents}
    out = parents[list(present)].rename(columns=present)
    if "git commit" in out:
        out["git commit"] = out["git commit"].astype(str).str[:8]
    return out.sort_values("started", ascending=False).reset_index(drop=True)


def candidate_runs(runs: pd.DataFrame, parent_run_id: str) -> pd.DataFrame:
    """The nested runs (baselines + candidates) of one training run."""
    col = "tags.mlflow.parentRunId"
    if runs.empty or col not in runs:
        return pd.DataFrame()
    kids = runs[runs[col] == parent_run_id]
    out = pd.DataFrame({
        "model": kids["tags.mlflow.runName"],
        "baseline": kids.get("tags.baseline", pd.Series("false", index=kids.index)) == "true",
        "val MAE": kids.get("metrics.val_mae"),
        "val skill": kids.get("metrics.val_skill_vs_persistence"),
        "val event recall": kids.get("metrics.val_event_recall"),
        "fit seconds": kids.get("metrics.fit_seconds"),
    })  # fmt: skip
    return out.sort_values("val MAE").reset_index(drop=True)


# ---------------------------------------------------------------- operational DB


def monitoring_table(store: PredictionStore) -> Result:
    try:
        runs = store.read_monitoring_runs()
    except Exception as exc:
        return Result(False, error=f"database unavailable: {exc}")
    if runs.empty:
        return Result(True, runs)
    summaries = [json.loads(s) for s in runs["summary_json"]]
    rows = []
    for r, s in zip(runs.to_dict(orient="records"), summaries, strict=True):
        perf = s.get("performance", {})
        model, pers = perf.get("model", {}), perf.get("persistence", {})
        abnormal = s.get("drift", {}).get("seasonal_abnormal", {})
        rows.append({
            "month": r["month"],
            "verdict": r["verdict"],
            "model version": r["model_version"],
            "forecasts": r["n_predictions"],
            "labelled": r["n_labelled"],
            "model MAE": model.get("mae"),
            "persistence MAE": _round(pers.get("mae")),
            "skill": model.get("skill_vs_persistence"),
            "bias": model.get("bias"),
            "event recall": model.get("event_recall"),
            "persistence event recall": pers.get("event_recall"),
            "default drift share": s.get("drift", {}).get("seasonal", {}).get("drift_share"),
            "calibrated abnormal share": abnormal.get("abnormal_share"),
            "abnormal features": ", ".join(abnormal.get("abnormal_features", [])),
            "alerts": " | ".join(s.get("alerts", [])),
            "rejected requests": sum(
                (s.get("operations", {}).get("replay", {}) or {}).get("failed", {}).values()
            ),
        })  # fmt: skip
    return Result(True, pd.DataFrame(rows))


def retraining_table(store: PredictionStore) -> Result:
    try:
        return Result(True, store.read_retraining_events())
    except Exception as exc:
        return Result(False, error=f"database unavailable: {exc}")


def _round(v: Any) -> float | None:
    return None if v is None else round(float(v), 2)


def retraining_summary(events: pd.DataFrame) -> pd.DataFrame:
    """One readable row per retraining attempt (newest first), from the raw event table."""
    rows = []
    for _, ev in events.iterrows():
        d = json.loads(ev["details_json"] or "{}")
        m = d.get("metrics") or {}
        cand, champ, pers = (m.get(k) or {} for k in ("candidate", "champion", "persistence"))
        failed = [g["name"] for g in d.get("gates", []) if not g.get("passed")]
        rows.append({
            "as of": d.get("as_of"),
            "trigger": ev["trigger"],
            "decision": ev["decision"],
            "champion before": ev["champion_version_before"],
            "candidate": ev["candidate_version"],
            "eval window": " → ".join(d.get("eval_window") or []),
            "candidate MAE": _round(cand.get("mae")),
            "champion MAE": _round(champ.get("mae")),
            "persistence MAE": _round(pers.get("mae")),
            "failed gates": ", ".join(failed),
            "reason": "; ".join(d.get("reasons") or []),
        })  # fmt: skip
    return pd.DataFrame(rows)


def prediction_counts(store: PredictionStore) -> Result:
    try:
        preds = store.read_predictions()
    except Exception as exc:
        return Result(False, error=f"database unavailable: {exc}")
    if preds.empty:
        return Result(True, pd.DataFrame(columns=["source", "model_version", "forecasts"]))
    counts = preds.groupby(["source", "model_version"]).size().rename("forecasts").reset_index()
    return Result(True, counts)
