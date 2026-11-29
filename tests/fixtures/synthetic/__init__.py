"""SYNTHETIC test data — deliberately corrupted copies of real rows.

Everything in this module fabricates *bad* data so tests can prove that validation and
monitoring catch it. Nothing here is ever used for training or for reported metrics.
"""

from __future__ import annotations

import pandas as pd

SYNTHETIC = True


def drop_column(df: pd.DataFrame, column: str) -> pd.DataFrame:
    return df.drop(columns=[column])


def duplicate_rows(df: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    return pd.concat([df, df.head(n)], ignore_index=True)


def remove_hours(df: pd.DataFrame, n: int = 2, start: int = 10) -> pd.DataFrame:
    return df.drop(index=df.index[start : start + n]).reset_index(drop=True)


def set_values(df: pd.DataFrame, column: str, value: object, rows: slice) -> pd.DataFrame:
    out = df.copy()
    out.loc[out.index[rows], column] = value
    return out


def unknown_station(df: pd.DataFrame, name: str = "Atlantis") -> pd.DataFrame:
    out = df.copy()
    out.loc[out.index[:5], "station"] = name
    return out
