"""Monthly monitoring: data drift, prediction drift and performance, kept separate.

* **Raw drift** compares this month's inputs with the champion's whole training sample. It is
  expected to fire often: one winter month never looks like a full year. It is informational.
* **Seasonal drift** compares this month with the *same calendar month* in the training data.
  It strips out normal seasonality and drives the drift alert.
* **Prediction drift** applies the same comparison to the model's outputs.
* **Performance** joins each forecast with the PM2.5 measured at its target time and compares
  it with persistence on exactly the same rows. Only this signal can show degradation.

The verdict combines them without over-claiming:

====================  ============  ===============================================
performance alert     data drift    verdict
====================  ============  ===============================================
no                    no            HEALTHY
no                    yes           DRIFT_ONLY: inputs changed, accuracy is fine
yes                   yes           DEGRADED_WITH_DRIFT: likely covariate shift
yes                   no            DEGRADED_NO_DRIFT: possible concept drift
too few labels        any           PERFORMANCE_UNKNOWN
====================  ============  ===============================================
"""

from __future__ import annotations

import json
import os
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aircast.config import DataConfig, FeatureConfig, MonitoringConfig
from aircast.features.build import (
    TARGET,
    TARGET_TIME,
    build_training_table,
    numeric_feature_columns,
)
from aircast.logging_utils import get_logger
from aircast.models.evaluate import regression_metrics
from aircast.models.registry import VersionInfo
from aircast.serving.prediction_store import PredictionStore

os.environ.setdefault("EVIDENTLY_DISABLE_TELEMETRY", "1")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from evidently import DataDefinition, Dataset, Regression, Report
    from evidently.metrics import ValueDrift
    from evidently.presets import DataDriftPreset, RegressionPreset

log = get_logger(__name__)
PRED = "prediction"
_DRIFT_RE = re.compile(
    r"ValueDrift\(column=(?P<col>.+?),method=(?P<method>.+?),threshold=(?P<thr>[\d.e-]+)\)"
)

HEALTHY, DRIFT_ONLY = "HEALTHY", "DRIFT_ONLY"
DEGRADED_WITH_DRIFT, DEGRADED_NO_DRIFT = "DEGRADED_WITH_DRIFT", "DEGRADED_NO_DRIFT"
PERFORMANCE_UNKNOWN = "PERFORMANCE_UNKNOWN"


# ---------------------------------------------------------------- reference data


def build_references(
    *,
    model: Any,
    info: VersionInfo,
    clean: pd.DataFrame,
    dcfg: DataConfig,
    fcfg: FeatureConfig,
    mcfg: MonitoringConfig,
    cache_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(drift reference, performance reference) for one model version, cached on disk.

    * drift reference: a sample of the rows the champion was TRAINED on, with its predictions.
    * performance reference: the champion's out-of-sample evaluation window (test period),
      with its predictions. It gives a fair "how good is it normally" baseline.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    drift_path = cache_dir / f"drift_reference_v{info.version}.parquet"
    perf_path = cache_dir / f"performance_reference_v{info.version}.parquet"
    if drift_path.exists() and perf_path.exists():
        return pd.read_parquet(drift_path), pd.read_parquet(perf_path)

    table = build_training_table(clean, fcfg)
    lo, hi = (pd.Timestamp(t) for t in info.metadata["train_window"])
    trained_on = table[table["timestamp"].between(lo, hi)]
    ref = trained_on.sample(
        n=min(mcfg.reference.sample_rows, len(trained_on)), random_state=mcfg.reference.seed
    )
    cols = list(info.metadata["feature_columns"])
    ref = ref.assign(**{PRED: model.predict(ref[cols])})

    # The model's own evaluation window, selected directly (independent of the other periods).
    w_lo, w_hi = (pd.Timestamp(d) for d in (info.metadata.get("eval_window") or dcfg.split.test))
    w_hi += pd.Timedelta(hours=23)
    in_window = table["timestamp"].between(w_lo, w_hi) & table[TARGET_TIME].between(w_lo, w_hi)
    perf = table[in_window]
    if perf.empty:
        raise ValueError(f"no rows in evaluation window {w_lo}..{w_hi} for v{info.version}")
    perf = perf.assign(**{PRED: model.predict(perf[cols])})

    keep = ["station", "timestamp", *cols[1:], TARGET, PRED]
    ref[keep].to_parquet(drift_path, index=False)
    perf[keep].to_parquet(perf_path, index=False)
    log.info("built monitoring references for v%s (%d drift rows, %d perf rows)",
             info.version, len(ref), len(perf))  # fmt: skip
    return ref[keep].reset_index(drop=True), perf[keep].reset_index(drop=True)


# ---------------------------------------------------------------- current data


def load_month(store: PredictionStore, month: str, source: str | None) -> pd.DataFrame:
    """Predictions issued in ``month`` (one row each), with the feature row the model saw."""
    preds = store.read_predictions()
    if preds.empty:
        return pd.DataFrame()
    preds["issued_at"] = pd.to_datetime(preds["issued_at"])
    preds = preds[preds["issued_at"].dt.strftime("%Y-%m") == month]
    if source is not None:
        preds = preds[preds["source"] == source]
    if preds.empty:
        return pd.DataFrame()
    feats = pd.DataFrame([json.loads(f) for f in preds["features_json"]], index=preds.index)
    feats = feats.drop(columns=[c for c in ("station",) if c in feats])
    out = pd.concat([preds.drop(columns=["features_json"]), feats], axis=1)
    out[PRED] = out["pm25_forecast"].astype(float)
    out["target_time"] = pd.to_datetime(out["target_time"])
    # Repeated replays of the same month: keep the latest forecast per station + issue time.
    latest: pd.DataFrame = out.sort_values("created_at").drop_duplicates(
        ["station", "issued_at"], keep="last"
    )
    return latest


# ---------------------------------------------------------------- drift


def _drift(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str],
           html_path: Path) -> dict[str, Any]:  # fmt: skip
    usable = [c for c in columns if reference[c].notna().any() and current[c].notna().any()]
    numeric = [*usable, PRED]
    dd = DataDefinition(numerical_columns=numeric)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        snap = Report([DataDriftPreset(columns=usable), ValueDrift(column=PRED)]).run(
            reference_data=Dataset.from_pandas(
                reference[numeric].astype(float), data_definition=dd
            ),
            current_data=Dataset.from_pandas(current[numeric].astype(float), data_definition=dd),
        )
    snap.save_html(str(html_path))
    per_column: dict[str, dict[str, Any]] = {}
    share = None
    for m in snap.dict()["metrics"]:
        name = str(m.get("metric_name", ""))
        if name.startswith("DriftedColumnsCount"):
            share = float(m["value"]["share"])
        elif match := _DRIFT_RE.match(name):
            score, thr = float(m["value"]), float(match["thr"])
            p_value = "p_value" in match["method"]
            drifted = score < thr if p_value else score >= thr
            per_column[match["col"]] = {"method": match["method"], "score": round(score, 6),
                                        "threshold": thr, "drifted": drifted}  # fmt: skip
    features = {k: v for k, v in per_column.items() if k != PRED}
    return {
        "n_reference": len(reference),
        "n_current": len(current),
        "drift_share": share,
        "n_drifted": sum(v["drifted"] for v in features.values()),
        "n_features": len(features),
        "drifted_features": sorted(k for k, v in features.items() if v["drifted"]),
        "prediction_drift": per_column.get(PRED),
        "columns": features,
        "report": html_path.name,
    }


def abnormal_drift(drift: dict[str, Any], calibration: dict[str, Any] | None) -> dict[str, Any]:
    """Features whose drift score exceeds their calibrated normal range."""
    if not calibration or "columns" not in drift:
        return {"calibrated": False}
    thresholds = calibration["feature_thresholds"]
    checked = {c: v for c, v in drift["columns"].items() if c in thresholds}
    abnormal = sorted(c for c, v in checked.items() if v["score"] > thresholds[c])
    pred = drift.get("prediction_drift") or {}
    return {
        "calibrated": True,
        "calibration_version": calibration.get("model_version"),
        "n_checked": len(checked),
        "abnormal_features": abnormal,
        "abnormal_share": len(abnormal) / len(checked) if checked else None,
        "prediction_abnormal": bool(PRED in thresholds and pred.get("score", 0) > thresholds[PRED]),
    }


# ---------------------------------------------------------------- performance


def _performance(current: pd.DataFrame, truth: pd.DataFrame, perf_ref: pd.DataFrame,
                 fcfg: FeatureConfig, html_path: Path | None) -> dict[str, Any]:  # fmt: skip
    t = truth.rename(columns={"timestamp": "target_time", "pm25": "measured"})
    t["target_time"] = pd.to_datetime(t["target_time"])
    keys = ["station", "target_time"]
    joined = current.merge(t[[*keys, "measured"]], on=keys, how="left")
    labelled = joined[joined["measured"].notna()]
    out: dict[str, Any] = {
        "n_predictions": len(joined),
        "n_labelled": len(labelled),
        "n_awaiting_or_missing_truth": int(joined["measured"].isna().sum()),
    }
    if labelled.empty:
        return out
    thr = fcfg.event_threshold
    y = labelled["measured"].to_numpy()
    persistence = labelled["pm25_lag_0"].to_numpy(dtype=float)
    p_metrics = regression_metrics(y, persistence, thr)
    m = regression_metrics(y, labelled[PRED].to_numpy(), thr, labelled["station"], p_metrics["mae"])
    out.update({
        "model": {k: v for k, v in m.items()},
        "persistence": {
            k: p_metrics[k] for k in ("mae", "rmse", "event_recall", "event_precision")
        },
        "reference_test_mae": float(np.mean(np.abs(perf_ref[TARGET] - perf_ref[PRED]))),
        "share_events": float((y > thr).mean()),
    })  # fmt: skip
    if html_path is not None:
        dd = DataDefinition(
            numerical_columns=[], regression=[Regression(target=TARGET, prediction=PRED)]
        )
        cur = pd.DataFrame({TARGET: y, PRED: labelled[PRED].to_numpy()})
        ref = perf_ref[[TARGET, PRED]].astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            snap = Report([RegressionPreset()]).run(
                reference_data=Dataset.from_pandas(ref, data_definition=dd),
                current_data=Dataset.from_pandas(cur, data_definition=dd),
            )
        snap.save_html(str(html_path))
        out["report"] = html_path.name
    return out


# ---------------------------------------------------------------- verdict


def verdict(summary: dict[str, Any], mcfg: MonitoringConfig) -> tuple[str, list[str]]:
    perf, pc, dc = summary["performance"], mcfg.performance, mcfg.drift
    seasonal = summary["drift"]["seasonal"]
    abnormal = summary["drift"].get("seasonal_abnormal") or {}
    if abnormal.get("calibrated"):
        share, limit = abnormal["abnormal_share"], dc.abnormal_share_alert
        what = "features drifted beyond their calibrated normal range"
        pred_flag = abnormal["prediction_abnormal"]
    else:  # no calibration available: Evidently's default per-feature thresholds
        share, limit = seasonal.get("drift_share"), dc.seasonal_drift_share_alert
        what = "features drifted (Evidently defaults, UNCALIBRATED)"
        pred_flag = bool((seasonal.get("prediction_drift") or {}).get("drifted"))
    drift_alert = share is not None and share > limit
    alerts: list[str] = []
    if drift_alert:
        alerts.append(f"seasonal data drift: {share:.0%} of {what} (alert above {limit:.0%})")
    if pred_flag:
        alerts.append("seasonal prediction drift: forecast distribution outside its normal range")
    if perf.get("n_labelled", 0) < pc.min_labelled_rows:
        return PERFORMANCE_UNKNOWN, [*alerts, f"only {perf.get('n_labelled', 0)} labelled rows"]
    model, pers = perf["model"], perf["persistence"]
    perf_alert = False
    if model["skill_vs_persistence"] < pc.min_skill_vs_persistence:
        perf_alert = True
        alerts.append(f"skill vs persistence {model['skill_vs_persistence']:.1%} < "
                      f"{pc.min_skill_vs_persistence:.0%}")  # fmt: skip
    min_recall = pc.min_event_recall_vs_persistence * pers["event_recall"]
    if model["event_recall"] < min_recall:
        perf_alert = True
        alerts.append(f"event recall {model['event_recall']:.2f} < {min_recall:.2f} "
                      f"({pc.min_event_recall_vs_persistence:.0%} of persistence)")  # fmt: skip
    if perf_alert:
        return (DEGRADED_WITH_DRIFT if drift_alert else DEGRADED_NO_DRIFT), alerts
    return (DRIFT_ONLY if drift_alert else HEALTHY), alerts


# ---------------------------------------------------------------- orchestration


def run_monitoring(
    *,
    month: str,
    store: PredictionStore,
    model: Any,
    info: VersionInfo,
    clean: pd.DataFrame,
    dcfg: DataConfig,
    fcfg: FeatureConfig,
    mcfg: MonitoringConfig,
    report_root: Path,
    cache_dir: Path,
    source: str | None = None,
) -> dict[str, Any]:
    current = load_month(store, month, source)
    if current.empty:
        raise ValueError(f"no predictions issued in {month} (source={source}); replay it first")
    out_dir = report_root / month
    out_dir.mkdir(parents=True, exist_ok=True)
    drift_ref, perf_ref = build_references(
        model=model, info=info, clean=clean, dcfg=dcfg, fcfg=fcfg, mcfg=mcfg, cache_dir=cache_dir
    )

    monitored = [c for c in numeric_feature_columns(fcfg) if c not in mcfg.drift.exclude_features]
    month_num = pd.Timestamp(f"{month}-01").month
    seasonal_ref = drift_ref[drift_ref["timestamp"].dt.month == month_num]
    summary: dict[str, Any] = {
        "month": month,
        "model_versions": current["model_version"].value_counts().to_dict(),
        "monitoring_reference_version": info.version,
        "drift": {
            "raw": _drift(drift_ref, current, monitored, out_dir / "data_drift_raw.html"),
            "seasonal": (
                _drift(seasonal_ref, current, monitored, out_dir / "data_drift_seasonal.html")
                if len(seasonal_ref) >= 100
                else {"note": "no same-month reference"}
            ),
        },
        "performance": _performance(
            current, store.read_ground_truth(), perf_ref, fcfg, out_dir / "performance.html"
        ),
        "operations": {
            "latency_ms_p50": float(current["latency_ms"].quantile(0.5)),
            "latency_ms_p95": float(current["latency_ms"].quantile(0.95)),
            "alerts_raised": int(current["high_pollution_alert"].sum()),
        },
    }
    replay_file = out_dir / "replay.json"
    if replay_file.exists():
        summary["operations"]["replay"] = json.loads(replay_file.read_text())
    calibration_file = report_root / "calibration" / "drift_calibration.json"
    calibration = json.loads(calibration_file.read_text()) if calibration_file.exists() else None
    summary["drift"]["seasonal_abnormal"] = abnormal_drift(
        summary["drift"]["seasonal"], calibration
    )
    summary["verdict"], summary["alerts"] = verdict(summary, mcfg)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    perf = summary["performance"]
    model_m = perf.get("model", {})
    store.save_monitoring_run(
        {
            "month": month,
            "model_version": str(current["model_version"].mode().iloc[0]),
            "n_predictions": int(perf["n_predictions"]),
            "n_labelled": int(perf["n_labelled"]),
            "raw_drift_share": summary["drift"]["raw"].get("drift_share"),
            "seasonal_drift_share": summary["drift"]["seasonal_abnormal"].get(
                "abnormal_share", summary["drift"]["seasonal"].get("drift_share")
            ),
            "prediction_drift_seasonal": bool(
                summary["drift"]["seasonal_abnormal"].get("prediction_abnormal")
                if summary["drift"]["seasonal_abnormal"].get("calibrated")
                else (summary["drift"]["seasonal"].get("prediction_drift") or {}).get("drifted")
            ),
            "mae": model_m.get("mae"),
            "skill_vs_persistence": model_m.get("skill_vs_persistence"),
            "event_recall": model_m.get("event_recall"),
            "persistence_event_recall": perf.get("persistence", {}).get("event_recall"),
            "verdict": summary["verdict"],
        },
        summary,
    )
    log.info("monitoring %s: %s | %s", month, summary["verdict"], "; ".join(summary["alerts"]))
    return summary


# ---------------------------------------------------------------- threshold calibration


def calibrate_seasonal_drift(
    *,
    model: Any,
    info: VersionInfo,
    clean: pd.DataFrame,
    dcfg: DataConfig,
    fcfg: FeatureConfig,
    mcfg: MonitoringConfig,
    cache_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Measure the 'normal' seasonal drift share on months where the model is KNOWN to work.

    The champion's evaluation window (test period) is out-of-sample for the model and its
    performance there is known to be good. The drift share observed on those months is natural
    year-to-year variation, so an alert should only fire clearly above it. Months are sampled at
    the replay cadence, so sample sizes match what monitoring sees in production.
    """
    drift_ref, _ = build_references(
        model=model, info=info, clean=clean, dcfg=dcfg, fcfg=fcfg, mcfg=mcfg, cache_dir=cache_dir
    )
    table = build_training_table(clean, fcfg)
    lo, hi = (pd.Timestamp(d) for d in (info.metadata.get("eval_window") or dcfg.split.test))
    window = table[table["timestamp"].between(lo, hi + pd.Timedelta(hours=23))]
    window = window[window["timestamp"].dt.hour % mcfg.replay.issue_every_hours == 0]
    cols = list(info.metadata["feature_columns"])
    window = window.assign(**{PRED: model.predict(window[cols])})
    monitored = [c for c in numeric_feature_columns(fcfg) if c not in mcfg.drift.exclude_features]
    out_dir.mkdir(parents=True, exist_ok=True)
    shares: dict[str, float] = {}
    scores: dict[str, list[float]] = {}
    for period, current in window.groupby(window["timestamp"].dt.to_period("M")):
        ref = drift_ref[drift_ref["timestamp"].dt.month == period.month]
        res = _drift(ref, current, monitored, out_dir / f"calibration_{period}.html")
        shares[str(period)] = float(res["drift_share"] or 0.0)
        for col, info_c in [*res["columns"].items(), (PRED, res["prediction_drift"] or {})]:
            if (
                info_c and "p_value" not in info_c["method"]
            ):  # distance-type score: higher = more drift
                scores.setdefault(col, []).append(float(info_c["score"]))
    margin = mcfg.drift.calibration_margin
    result = {
        "model_version": info.version,
        "calibration_window": [str(lo.date()), str(hi.date())],
        "note": "months where the model is known to perform well (out-of-sample, skill > 0)",
        "evidently_default_drift_share": shares,
        "margin": margin,
        # A feature drifts ABNORMALLY only if its score exceeds the worst score seen in
        # known-good months by more than ``margin``.
        "feature_thresholds": {c: round(max(v) * (1 + margin), 6) for c, v in scores.items()},
        "feature_max_score": {c: round(max(v), 6) for c, v in scores.items()},
    }
    (out_dir / "drift_calibration.json").write_text(json.dumps(result, indent=2))
    return result
