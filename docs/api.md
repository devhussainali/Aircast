# AirCast API

The API gives 24-hour-ahead PM2.5 forecasts for the 12 Beijing monitoring stations. It is built with FastAPI and runs under uvicorn.

> **Educational project. These forecasts are not official air-quality advisories.**

| | |
|---|---|
| Start locally | `make serve` → http://127.0.0.1:8000 |
| Interactive docs (Swagger) | http://127.0.0.1:8000/docs |
| OpenAPI spec | `/openapi.json` |

## Endpoints

| Method and path | Purpose | Success | Errors |
|---|---|---|---|
| `GET /health` | Readiness and liveness. Reports the loaded model version and the registry's champion version, and pings the database. | `200` with `status` `ok` or `degraded` | `503` when no approved model is loaded |
| `GET /model-info` | The served model: version, alias, training and evaluation windows, metrics, feature list, provenance tags | `200` | `503` |
| `POST /predict` | One forecast | `200` | `422` for invalid input, `503` when no model is loaded |
| `POST /predict/batch` | Up to 100 forecasts in one call | `200` | `422`, `503` |
| `POST /admin/reload` | Reload the champion immediately, after a promotion or rollback | `200` | `401` for a wrong or missing token; `403` when disabled (no `AIRCAST_ADMIN_TOKEN` set); `503` |

The API's `status` values mean:
- **`degraded`:** the registry's champion differs from the model being served (a refresh is pending), or the database is unreachable. The reason is in `detail`.
- **`unavailable`:** no approved model could be loaded. `/predict` returns `503`.

## `POST /predict`

```jsonc
{
  "station": "Dongsi",
  "observations": [                       // ≥ 28 hourly rows, oldest first, ≤ 168 rows
    {"timestamp": "2016-12-17T13:00:00",  // Beijing local time, on the hour
     "PM2.5": 152.0, "PM10": 170.0, "SO2": 31.0, "NO2": 98.0, "CO": 2800.0, "O3": 6.0,
     "TEMP": 1.3, "PRES": 1022.4, "DEWP": -7.9, "RAIN": 0.0, "wd": "E", "WSPM": 1.0},
    // ...
    {"timestamp": "2016-12-19T12:00:00", "PM2.5": 181.0, ...}   // forecast issue time
  ],
  "forecast": {                           // weather forecast for issue time + 24 h
    "TEMP": -0.02, "DEWP": -1.64, "PRES": 1023.85, "WSPM": 1.15, "RAIN": 0.0,
    "wind_dir_deg": 156.1                 // direction the wind blows FROM, 0-360
  }
}
```

The full real example is in `examples/predict_request.json`. To regenerate it, run `PYTHONPATH=src uv run python scripts/make_example_request.py`.

**Response:**

```json
{
  "prediction_id": "e8932d71-a26d-494c-99dd-56817f0e4e0e",
  "station": "Dongsi",
  "issued_at": "2016-12-19T12:00:00",
  "target_time": "2016-12-20T12:00:00",
  "pm25_forecast": 121.13,
  "aqi_category": "Moderately polluted",
  "high_pollution_alert": true,
  "event_threshold": 75.0,
  "model": {"name": "aircast-pm25", "version": "2", "alias": "champion"}
}
```

This is a real call against the real champion. The PM2.5 actually measured at `target_time` was **292 µg/m³**. The alert was correct, but the extreme peak was under-estimated, which is a known limitation documented in `docs/experiments.md`.

### Input rules

Any of these produces a `422` with a readable message.

| Rule | Why |
|---|---|
| `station` must be one of the model's 12 stations | One-hot station features exist only for known stations |
| At least **28 hours** of history: the longest lag or window (25 h) plus the 3 h forward-fill reach | Below that, serving features would differ from training features |
| Timestamps on the hour and strictly increasing (no duplicates). Missing hours are allowed. | `lag_24` must mean "24 hours ago", not "24 rows ago" |
| Values within physical ranges (`configs/data.yaml`), with no negative concentrations | Impossible values mean a broken sensor or a broken client |
| `wd` is one of the 16 compass points; forecast dew point ≤ temperature | Physically consistent inputs |
| The latest PM2.5 measured within the last 3 hours, and at least 12 measured hours in the last 24 | Without recent measurements the forecast would be a guess |
| No unknown fields, so a typo such as `PM25` is rejected | Prevents typos from being silently ignored |

## Guarantees

1. **Only the approved champion is served.** The API loads `models:/aircast-pm25@champion`. It refuses versions that are not tagged `validation_status=approved`, and versions whose feature schema differs from the running code.
2. **No silently stale model.** The champion alias is re-checked every `AIRCAST_MODEL_REFRESH_SECONDS` (60 s by default). A promotion or rollback is picked up automatically, and `/health` reports `degraded` until then. `/admin/reload` applies it immediately.
3. **It fails closed.** If a reload fails, for example because the new champion is not approved, the API stops predicting and returns `503`. It does not quietly keep the old model.
4. **No training/serving skew.** Requests go through the same `clean_frame` and `build_features` code used in training. A test checks that the API's prediction equals the training pipeline's prediction for the same real hour, to a relative tolerance of 1e-9.
5. **Every prediction is logged** to the `predictions` table: the feature row the model saw, the model version, the request ID and the latency. Monitoring uses this log (step H).

## Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `AIRCAST_HOME` | current directory | Project root (configs, default database locations) |
| `AIRCAST_MLFLOW_TRACKING_URI` | `sqlite:///<home>/mlflow.db` | Model registry location |
| `AIRCAST_DATABASE_URL` | `sqlite:///<home>/aircast.db` | Prediction log (any SQLAlchemy URL, e.g. Postgres) |
| `AIRCAST_ADMIN_TOKEN` | unset, so reload is disabled | Secret for `/admin/reload`. Generate one with `openssl rand -hex 32`. |
| `AIRCAST_MODEL_REFRESH_SECONDS` | `60` | Champion re-check interval; `0` disables it |
| `AIRCAST_LOG_FORMAT` | `text` | `json` gives structured logs (one JSON object per line) |

## Verified behaviour (2026-11-29 smoke test, champion v2)

| Call | Result |
|---|---|
| `GET /health` | `200 {"status":"ok","model_version":"2","registry_champion_version":"2"}` |
| `POST /predict` (real data) | `200`, about 60 ms. Logged to SQLite with `request_id=smoke-1` and `model_version=2`. |
| `POST /predict` with an unknown station | `422` |
| `POST /admin/reload` without a token | `401` |
| `GET /docs` | `200` |
