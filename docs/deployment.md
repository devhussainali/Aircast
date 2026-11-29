# Deployment

## Options at a glance

| Option | Command | Use it for | Cost |
|---|---|---|---|
| Local (no Docker) | `make serve` | Development and debugging | Free |
| **Docker Compose** | `make docker-up` and `make docker-train` | The main demo: production-like and isolated | Free |
| Container registry | GitHub Actions pushes to GHCR (step K) | Sharing a built image | Free for public repositories |
| Cloud (optional) | Not done. Needs your approval. | A public URL | Free tiers exist; nothing has been deployed |

## Local (no Docker)

```bash
make setup                 # Python 3.12 virtualenv with all dependencies (uv)
make data validate preprocess train    # or: make repro (DVC)
make serve                 # http://127.0.0.1:8000/docs
```

## Docker Compose

```
            ┌──────────────── docker compose (project "aircast") ────────────────┐
browser ──► │ api :8000  ──HTTP──►  mlflow :5000  (tracking + registry +          │
 curl       │   │                    │            artifact proxy)                 │
            │   ▼                    ▼                                            │
            │ volume api-state     volume mlflow-data (mlflow.db + artifacts)     │
            │ (prediction log)       ▲                                            │
            │                        │ registers + promotes                        │
            │ trainer (one-off) ─────┘  reads the DVC-versioned zip (read-only)    │
            └──────────────────────────────────────────────────────────────────────┘
```

| Service | Role | Port (localhost only) | Data |
|---|---|---|---|
| `mlflow` | Tracking server, model registry and artifact proxy | 127.0.0.1:5000 | Volume `mlflow-data` |
| `api` | FastAPI prediction service; loads `champion` through the MLflow server | 127.0.0.1:8000 | Volume `api-state` (SQLite prediction log) |
| `trainer` | One-off job: ingest → validate → preprocess → train → register/promote | — | Volumes `trainer-data` and `trainer-reports` |

All three use **one image** (`aircast:local`) with different commands.

### First run

```bash
make docker-up      # build the image, start mlflow + api
make docker-ps      # api shows "unhealthy" until a model exists (by design)
make docker-train   # about 15 minutes: trains inside Docker, registers v1, promotes it to champion
                    # the API picks it up within 30 s (AIRCAST_MODEL_REFRESH_SECONDS)
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
     -d @examples/predict_request.json
open http://127.0.0.1:5000  # MLflow UI
make docker-down    # stop; volumes (models, logs) are kept
```

**Why the API is "unhealthy" until a model has been trained.** The container health check calls `/health`, which returns `503` while no approved champion exists. The API refuses to serve anything else, and the unhealthy status makes that visible to Docker, to orchestrators and to you.

### Image design

| Choice | Why |
|---|---|
| Multi-stage build: uv in the builder, only the virtualenv in the runtime image | No build tools in production; smaller attack surface |
| `uv sync --locked` | The exact versions from `uv.lock`; the build fails if the lock is out of date |
| Non-editable install | Avoids the `.pth` path trick entirely |
| Non-root user `aircast` (uid 10001) | A compromised process cannot act as root |
| `HEALTHCHECK` on `/health` | The container is healthy only when an approved model is served |
| `.dockerignore` excludes `.env`, `.git`, data, databases and tests | No secrets or data baked in; a test checks this |
| `GIT_COMMIT` and `GIT_DIRTY` build arguments become environment variables and an OCI label | Models trained in a container remain traceable to a commit |
| Ports bound to `127.0.0.1` | Nothing is exposed to your Wi-Fi or LAN |

### Configuration

Compose reads an optional, git-ignored `.env`. To create one, copy `.env.example`.

| Variable | Set where | Purpose |
|---|---|---|
| `AIRCAST_ADMIN_TOKEN` | `.env` only. **Never in compose files or git.** | Enables `POST /admin/reload` |
| `AIRCAST_MLFLOW_TRACKING_URI` | Compose: `http://mlflow:5000` | API and trainer talk to the MLflow service |
| `AIRCAST_DATABASE_URL` | Compose and image default: `sqlite:////app/state/aircast.db` | Prediction log, stored in a volume |
| `AIRCAST_MODEL_REFRESH_SECONDS` | Compose default `30` | How quickly the API notices a new champion |
| `AIRCAST_LOG_FORMAT` | Image default `json` | Structured logs for collectors |

### Security notes

- **Secrets:** only environment variables, the `.env` file or (in CI) GitHub Secrets. `.env` is excluded from git and from the Docker build context.
- **MLflow server:** it has **no authentication** in this setup. That is fine on localhost. Before exposing it anywhere, put authentication in front of it (MLflow's basic-auth app, or a reverse proxy) and restrict `--allowed-hosts`.
- **Model files:** the registry must only ever contain models produced by this pipeline. Tree models are allow-listed for skops loading, as explained in `docs/model_registry.md`.
- **SQLite:** adequate for one API container. For several replicas, set `AIRCAST_DATABASE_URL` to Postgres; the code is database-agnostic through SQLAlchemy.

## Optional cloud deployment (not done)

The image is cloud-ready: it is stateless apart from the volumes, and configured only through environment variables. Possible free or low-cost targets are Render, Fly.io, Railway, or Hugging Face Spaces for the dashboard. Each needs:

1. somewhere to host MLflow, or a managed alternative, plus persistent storage for its artifacts;
2. a managed database instead of SQLite;
3. authentication in front of MLflow and `/admin`.

**None of this has been deployed.** It would need your approval first, because some providers require a payment method even for free tiers.

## Verification evidence

All checks ran on 2026-11-29 with Docker Desktop 29.9.3 and Compose v5.7.1 on Apple Silicon (arm64).

| Check | Result |
|---|---|
| `make docker-build` | Image `aircast:local` built (1.37 GB; the full MLflow package accounts for most of it) |
| `make test-docker`: 6 container tests | **6 passed**: non-root uid 10001, health check present, no secrets, data or tests in the image, provenance recorded, CLI and imports work, no-model container returns 503 |
| Empty registry | `/health` → **503** "no model has alias 'champion'"; `/predict` → 503; the container is reported unhealthy |
| `make docker-train` | Ran ingest → validate → preprocess → train **inside Docker**. The metrics are identical to the macOS run: Ridge 37.69, Random Forest 34.37, HistGB 32.68 (validation); test MAE **37.0024**. Registered as v1 and promoted to champion. |
| Automatic pickup | API log: "champion changed in registry (None -> 1); reloading" → "serving aircast-pm25 version 1"; the container then became **healthy** |
| `POST /predict` (real data, Dongsi 2016-12-19 12:00) | `200`, forecast **121.130519**, identical to the local (non-Docker) API. Logged to the container's SQLite with `request_id=docker-smoke-1`. |
| Invalid request (10 h of history) | `422` "need at least 28 hours of observations…" |
| Provenance (`/model-info`) | `git_commit=f736a18`, `git_dirty=False`, `data_sha256=b04da438…`, `validation_status=approved` |
| `make docker-down` then `make docker-up` | Healthy again within about 8 s; champion v1 and the prediction log persisted in the volumes |

**Bug found by the container tests and fixed.** Run *without* Compose, the API crashed with "unable to open database file". The default database path pointed into `/app`, which the unprivileged user cannot write to. The image now defaults to `/app/state/aircast.db`.
