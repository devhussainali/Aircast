"""Stage 7 — Model evaluation metrics (regression + high-pollution event detection)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

# China HJ 633-2012 PM2.5 (24h) category upper bounds, ug/m3.
AQI_BINS = [0, 35, 75, 115, 150, 250, np.inf]
AQI_LABELS = [
    "Excellent",
    "Good",
    "Lightly polluted",
    "Moderately polluted",
    "Heavily polluted",
    "Severely polluted",
]


def aqi_category(pm25: np.ndarray | pd.Series) -> pd.Series:
    return pd.cut(pd.Series(pm25), AQI_BINS, labels=AQI_LABELS, right=True, include_lowest=True)


def regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    threshold: float,
    stations: pd.Series | None = None,
    persistence_mae: float | None = None,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype="float64")
    p = np.asarray(y_pred, dtype="float64")
    if np.isnan(p).any():
        raise ValueError("predictions contain NaN")
    event_true, event_pred = y > threshold, p > threshold
    m: dict[str, Any] = {
        "n": len(y),
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "r2": float(r2_score(y, p)),
        "bias": float(np.mean(p - y)),
        "event_precision": float(precision_score(event_true, event_pred, zero_division=0)),
        "event_recall": float(recall_score(event_true, event_pred, zero_division=0)),
        "event_f1": float(f1_score(event_true, event_pred, zero_division=0)),
        "aqi_category_accuracy": float(
            (aqi_category(y).to_numpy() == aqi_category(p).to_numpy()).mean()
        ),
    }
    if persistence_mae:
        m["skill_vs_persistence"] = 1.0 - m["mae"] / persistence_mae
    if stations is not None:
        err = pd.Series(np.abs(p - y), index=np.asarray(stations))
        m["mae_by_station"] = {str(k): float(v) for k, v in err.groupby(level=0).mean().items()}
    return m
