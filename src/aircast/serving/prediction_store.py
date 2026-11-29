"""Operational database: every prediction the API makes, and the measured truth later.

Why log predictions? Monitoring needs them. Drift detection compares the *features* the model
received in production with the training data, and performance monitoring joins each forecast
with the PM2.5 actually measured at ``target_time`` once that measurement exists, 24 hours
later. SQLAlchemy keeps this database-agnostic: SQLite locally, Postgres by changing one URL.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    insert,
    select,
    text,
)
from sqlalchemy.engine import Engine

metadata = MetaData()

predictions = Table(
    "predictions",
    metadata,
    Column("prediction_id", String(36), primary_key=True),
    Column("created_at", DateTime, nullable=False),  # wall-clock time of the request (UTC)
    Column("station", String(32), nullable=False, index=True),
    Column("issued_at", DateTime, nullable=False),  # last observation used (Beijing time)
    Column("target_time", DateTime, nullable=False, index=True),
    Column("pm25_forecast", Float, nullable=False),
    Column("aqi_category", String(32), nullable=False),
    Column("high_pollution_alert", Boolean, nullable=False),
    Column("model_name", String(64), nullable=False),
    Column("model_version", String(16), nullable=False, index=True),
    Column("features_json", Text, nullable=False),  # the exact feature row the model saw
    Column("request_id", String(36)),
    Column("latency_ms", Float),
    Column("source", String(32), default="api"),  # "api" or "replay" (simulation)
)

ground_truth = Table(
    "ground_truth",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("station", String(32), nullable=False),
    Column("timestamp", DateTime, nullable=False),
    Column("pm25", Float, nullable=True),  # NULL = sensor outage (measured value missing)
    Column("received_at", DateTime, nullable=False),
    UniqueConstraint("station", "timestamp", name="uq_truth_station_time"),
)

monitoring_runs = Table(
    "monitoring_runs",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("month", String(7), nullable=False, unique=True),
    Column("created_at", DateTime, nullable=False),
    Column("model_version", String(16)),
    Column("n_predictions", Integer, nullable=False),
    Column("n_labelled", Integer, nullable=False),
    Column("raw_drift_share", Float),
    Column("seasonal_drift_share", Float),
    Column("prediction_drift_seasonal", Boolean),
    Column("mae", Float),
    Column("skill_vs_persistence", Float),
    Column("event_recall", Float),
    Column("persistence_event_recall", Float),
    Column("verdict", String(32), nullable=False),
    Column("summary_json", Text, nullable=False),
)

# One row per retraining attempt (written by the retraining pipeline, step I).
retraining_events = Table(
    "retraining_events",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("started_at", DateTime, nullable=False),
    Column("finished_at", DateTime),
    Column("trigger", String(64), nullable=False),
    Column("champion_version_before", String(16)),
    Column("candidate_version", String(16)),
    # promoted | kept_champion | rejected | failed | rolled_back
    Column("decision", String(32), nullable=False),
    Column("details_json", Text, nullable=False),
)


class PredictionStore:
    def __init__(self, url: str) -> None:
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        self.engine: Engine = create_engine(url, connect_args=connect_args, future=True)
        metadata.create_all(self.engine)

    def ping(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def log_prediction(self, row: dict[str, Any], features: dict[str, Any]) -> None:
        record = {
            **row,
            "created_at": datetime.now(UTC).replace(tzinfo=None),
            "features_json": json.dumps(features, default=str),
        }
        with self.engine.begin() as conn:
            conn.execute(insert(predictions), [record])

    def add_ground_truth(self, rows: pd.DataFrame) -> int:
        """Insert measured PM2.5 (columns: station, timestamp, pm25). Existing keys are kept."""
        if rows.empty:
            return 0
        now = datetime.now(UTC).replace(tzinfo=None)
        records = [
            {
                "station": str(r["station"]),
                "timestamp": pd.Timestamp(r["timestamp"]).to_pydatetime(),
                "pm25": None if pd.isna(r["pm25"]) else float(r["pm25"]),
                "received_at": now,
            }
            for r in rows[["station", "timestamp", "pm25"]].to_dict(orient="records")
        ]
        stmt = (
            insert(ground_truth).prefix_with("OR IGNORE") if self._sqlite else insert(ground_truth)
        )
        with self.engine.begin() as conn:
            result = conn.execute(stmt, records)
        return int(result.rowcount or 0)

    @property
    def _sqlite(self) -> bool:
        return self.engine.dialect.name == "sqlite"

    def read_predictions(self, since: datetime | None = None) -> pd.DataFrame:
        q = select(predictions)
        if since is not None:
            q = q.where(predictions.c.target_time >= since)
        with self.engine.connect() as conn:
            return pd.read_sql(q, conn)

    def read_ground_truth(self) -> pd.DataFrame:
        with self.engine.connect() as conn:
            return pd.read_sql(select(ground_truth), conn)

    def save_monitoring_run(self, row: dict[str, Any], summary: dict[str, Any]) -> None:
        """Insert or replace the monitoring result for one month."""
        record = {
            **row,
            "created_at": datetime.now(UTC).replace(tzinfo=None),
            "summary_json": json.dumps(summary, default=str),
        }
        with self.engine.begin() as conn:
            conn.execute(monitoring_runs.delete().where(monitoring_runs.c.month == row["month"]))
            conn.execute(insert(monitoring_runs), [record])

    def read_monitoring_runs(self) -> pd.DataFrame:
        with self.engine.connect() as conn:
            return pd.read_sql(select(monitoring_runs).order_by(monitoring_runs.c.month), conn)

    def save_retraining_event(self, row: dict[str, Any], details: dict[str, Any]) -> int:
        """Append one retraining attempt (or rollback). Returns the new event id."""
        record = {**row, "details_json": json.dumps(details, default=str)}
        with self.engine.begin() as conn:
            result = conn.execute(insert(retraining_events), [record])
        return int(result.inserted_primary_key[0]) if result.inserted_primary_key else 0

    def read_retraining_events(self) -> pd.DataFrame:
        with self.engine.connect() as conn:
            q = select(retraining_events).order_by(retraining_events.c.started_at.desc())
            return pd.read_sql(q, conn)

    def count_predictions(self) -> int:
        with self.engine.connect() as conn:
            return int(conn.execute(text("SELECT COUNT(*) FROM predictions")).scalar_one())
