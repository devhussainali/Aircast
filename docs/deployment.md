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
make docker-retrain AS_OF=2016-05 FORCE=1   # retraining pipeline inside Docker (needs docker-train first)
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

## Streamlit Community Cloud (dashboard only)

Streamlit Cloud runs a single Streamlit process from the GitHub repository. It has no API, no MLflow server and no database, and the data, `mlflow.db` and `aircast.db` files are not in git. So the hosted dashboard runs in **bundle mode**:

| Part | Where it comes from in the hosted app |
|---|---|
| Forecasts | The registry champion, **run in-process through the same `ModelService` as the API**: same cleaning, features, validation and model. Tested to give the same number as the API path (`tests/dashboard/test_bundle.py`). |
| Registry, experiment history | `deploy/streamlit/bundle/registry_versions.json`, `experiment_runs.parquet` |
| Monitoring, retraining history, forecast counts | `deploy/streamlit/bundle/snapshot.db` |
| Forecast form inputs | Real replay-year observations, forecast proxy and measured truth (`replay_*.parquet`) |

The page says it is a snapshot and shows its export date and commit. Evidently HTML reports (about 6 MB each) are left out; their numbers are shown from the JSON summaries. The bundle is about 16 MB.

### Deploy

1. Refresh the snapshot whenever the champion or the history changes, then commit it:
   ```bash
   make streamlit-bundle        # → deploy/streamlit/bundle (champion, registry, history, replay data)
   make dashboard-cloud         # optional: run it exactly as the cloud will (no API needed)
   git add deploy/streamlit && git commit -m "Refresh Streamlit bundle" && git push
   ```
2. Go to <https://share.streamlit.io>, sign in with GitHub and choose **Create app → Deploy a public app from GitHub**:
   - **Repository:** `devhussainali/Aircast`; **Branch:** `main`
   - **Main file path:** `deploy/streamlit/streamlit_app.py`
   - **Advanced settings → Python version: 3.12**. No secrets are needed.
3. Click **Deploy**. The first build installs `deploy/streamlit/requirements.txt` and takes a few minutes. Streamlit Cloud reads the dependency file next to the entrypoint before the repo root, so the root `uv.lock` is not used.
4. Later pushes to `main` redeploy automatically.

**Why `requirements.txt` is pinned:** it is generated from `uv.lock` (`uv export --no-dev --extra dashboard`), so the cloud uses exactly the scikit-learn, MLflow and skops versions the model was trained and serialised with.

**Verified locally (2026-11-29):** a fresh Python 3.12 environment was built from `deploy/streamlit/requirements.txt` only. The app then ran from a git-only copy of the repo (no `data/`, MLflow or database). All five tabs rendered, and the in-process forecast matched the local API (Dongsi 2016-12-19 12:00 → 109 µg/m³).

## Optional cloud deployment of the full stack (not done)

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
| `make docker-retrain AS_OF=2016-05 FORCE=1` (2026-11-29) | Ran the retraining pipeline in the `retrainer` container against the Docker MLflow: all gates evaluated, v2 registered as challenger, champion v1 kept (about 19 s) |
| `make docker-down` then `make docker-up` | Healthy again within about 8 s; champion v1 and the prediction log persisted in the volumes |

**Bug found by the container tests and fixed.** Run *without* Compose, the API crashed with "unable to open database file". The default database path pointed into `/app`, which the unprivileged user cannot write to. The image now defaults to `/app/state/aircast.db`.
