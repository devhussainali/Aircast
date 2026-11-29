"""Model factory: every candidate is one scikit-learn object containing ALL preprocessing.

Saving a single pipeline (encoding + imputation + scaling + model + target transform) means the
API cannot accidentally apply different preprocessing from training.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from aircast.config import FeatureConfig
from aircast.features.build import CATEGORICAL_FEATURES, numeric_feature_columns
from aircast.models.baselines import ClimatologyRegressor, PersistenceRegressor

BASELINES = ("persistence", "climatology")


def expm1_clip(x: np.ndarray) -> np.ndarray:
    """Inverse of log1p, clipped so a concentration can never be negative."""
    return np.clip(np.expm1(x), 0.0, None)


def _preprocessor(fcfg: FeatureConfig, scale: bool, impute: bool) -> ColumnTransformer:
    steps: list[tuple[str, Any]] = []
    if impute:
        steps.append(("impute", SimpleImputer(strategy="median", add_indicator=True)))
    if scale:
        steps.append(("scale", StandardScaler()))
    numeric: Any = Pipeline(steps) if steps else "passthrough"
    return ColumnTransformer(
        [
            # Unknown stations raise an error: the API validates station names before this.
            ("station", OneHotEncoder(handle_unknown="error", sparse_output=False),
             CATEGORICAL_FEATURES),
            ("numeric", numeric, numeric_feature_columns(fcfg)),
        ],
        verbose_feature_names_out=False,
    )  # fmt: skip


def _model(name: str, params: dict[str, Any], seed: int) -> BaseEstimator:
    if name == "ridge":
        return Ridge(**params)
    if name == "random_forest":
        return RandomForestRegressor(random_state=seed, n_jobs=-1, **params)
    if name == "hist_gb":
        # early_stopping off: it would use a *random* (not time-based) holdout internally.
        return HistGradientBoostingRegressor(random_state=seed, early_stopping=False, **params)
    raise ValueError(f"unknown model {name!r}")


def build_estimator(
    name: str, params: dict[str, Any], fcfg: FeatureConfig, seed: int, target_transform: str
) -> BaseEstimator:
    if name == "persistence":
        return PersistenceRegressor()
    if name == "climatology":
        return ClimatologyRegressor()
    pre = _preprocessor(fcfg, scale=(name == "ridge"), impute=(name != "hist_gb"))
    pipe = Pipeline([("features", pre), ("model", _model(name, params, seed))])
    if target_transform == "log1p":
        return TransformedTargetRegressor(
            regressor=pipe, func=np.log1p, inverse_func=expm1_clip, check_inverse=False
        )
    return pipe


def search_space(estimator: BaseEstimator, search: dict[str, list[Any]]) -> dict[str, list[Any]]:
    """Prefix hyperparameter names so they reach the model inside the pipeline."""
    prefix = (
        "regressor__model__" if isinstance(estimator, TransformedTargetRegressor) else "model__"
    )
    return {prefix + k: v for k, v in search.items()}
