"""Naive baselines. A real model must beat these, or it is not worth deploying.

Both follow the scikit-learn estimator API, so they are trained, evaluated and logged by
exactly the same code as the ML models.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin


class PersistenceRegressor(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    """'Tomorrow at this hour = now': predicts the latest observed PM2.5."""

    def __init__(self, column: str = "pm25_lag_0") -> None:
        self.column = column

    def fit(self, X: pd.DataFrame, y: Any = None) -> PersistenceRegressor:
        self.fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.column].to_numpy(dtype="float64")


class ClimatologyRegressor(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    """Mean training PM2.5 for the same station, month and hour (falls back to coarser means)."""

    def __init__(self, keys: tuple[str, ...] = ("station", "month", "hour")) -> None:
        self.keys = keys

    def fit(self, X: pd.DataFrame, y: Any) -> ClimatologyRegressor:
        frame = X[list(self.keys)].copy()
        frame["y"] = np.asarray(y, dtype="float64")
        self.table_ = frame.groupby(list(self.keys), observed=True)["y"].mean()
        self.station_hour_ = frame.groupby(["station", "hour"], observed=True)["y"].mean()
        self.global_ = float(frame["y"].mean())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        idx = pd.MultiIndex.from_frame(X[list(self.keys)].astype({"station": "object"}))
        # np.array(...) copies: pandas 3 may hand back a read-only view.
        pred = np.array(self.table_.reindex(idx).to_numpy(), dtype="float64")
        missing = np.isnan(pred)
        if missing.any():
            sh = pd.MultiIndex.from_frame(
                X.loc[missing, ["station", "hour"]].astype({"station": "object"})
            )
            pred[missing] = self.station_hour_.reindex(sh).to_numpy()
        return np.where(np.isnan(pred), self.global_, pred)
