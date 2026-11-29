# AirCast-MLOps

End-to-end MLOps system that forecasts **PM2.5 24 hours ahead** at 12 Beijing monitoring stations and raises high-pollution alerts. It is built on the real UCI *Beijing Multi-Site Air Quality* dataset (CC BY 4.0, DOI [10.24432/C5RK5G](https://doi.org/10.24432/C5RK5G)).

```
UCI data → validate → features → train/tune → MLflow registry (champion) → FastAPI
         → prediction log → replay (real 2016-17 data) → Evidently monitoring
         → retraining triggers → gates → promote / keep / rollback → Streamlit dashboard
```

| Result | Value |
|---|---|
| Champion | HistGradientBoosting, v2 |
| Unbiased out-of-sample (replay year, 16,856 forecasts) | MAE **32.8** µg/m³ vs persistence 58.0 (**+43.5% skill**); event recall 0.70 vs 0.54 |
| Monitoring | 12/12 months HEALTHY after drift calibration (`docs/monitoring.md`) |
| Retraining | 4 schedule-triggered attempts in the replay year, all correctly *kept* the champion (`docs/retraining.md`) |
| Tests | 182 passed plus 6 container tests, coverage 91%, CI on GitHub Actions |

Educational project, **not an official air-quality advisory**. Accuracy uses a weather-forecast proxy and is therefore optimistic (see the proposal, Limitation 2).

## Quick start (macOS / Linux)

Prerequisites: [uv](https://docs.astral.sh/uv/) (`brew install uv`), and optionally Docker.

```bash
make setup                        # Python 3.12 venv + all dependencies (uv.lock)
make data validate preprocess     # download (SHA-256 checked), validate, clean
make train                        # ~7 min: experiments → MLflow → register → promote champion
make serve                        # API at http://127.0.0.1:8000/docs   (terminal 1)
make dashboard                    # dashboard at http://127.0.0.1:8501  (terminal 2)
```

If `data/`, `mlflow.db` and `aircast.db` already exist (as in this working copy), skip straight to `make serve` and `make dashboard`.

**Try a forecast:**

```bash
curl -X POST http://127.0.0.1:8000/predict -H 'content-type: application/json' \
     -d @examples/predict_request.json
```

**Production simulation, monitoring and retraining** (with the API running):

```bash
make calibrate-drift              # once per champion: learn normal drift ranges
make simulate-retrain             # replay Mar 2016–Feb 2017 month by month: forecasts, labels,
                                  #   Evidently reports, triggers, retraining with gates (~20 min)
make retrain-check                # which retraining triggers fire right now
make retrain-force AS_OF=2016-05  # run the retraining pipeline regardless of triggers
make models                       # registry versions and aliases
make rollback REASON="..."        # champion ← previous_champion
make mlflow-ui                    # MLflow UI at http://127.0.0.1:5000
```

**Docker** (MLflow + API + dashboard, isolated volumes):

```bash
make docker-up                    # :5000 MLflow, :8000 API, :8501 dashboard
make docker-train                 # first time only: train inside Docker (~15 min)
make docker-retrain AS_OF=2016-05 FORCE=1
make docker-down
```

**Streamlit Community Cloud** (hosted dashboard, no servers): `make streamlit-bundle`, commit and push, then deploy `deploy/streamlit/streamlit_app.py` on share.streamlit.io with Python 3.12. Steps are in [deployment.md](docs/deployment.md#streamlit-community-cloud-dashboard-only).

`make help` lists every target.

## Repository map

| Path | What |
|---|---|
| `src/aircast/data` | ingest (checksum), validation (pandera + rules), causal preprocessing |
| `src/aircast/features` | **shared** feature code (training = serving), time split with embargo, forecast proxy |
| `src/aircast/models` | baselines, candidates and tuning, evaluation, MLflow registry and promotion rules |
| `src/aircast/serving` | FastAPI app, model service (champion only, fail-closed), prediction store |
| `src/aircast/simulation` | replay of the never-used 2016–17 year through the live API |
| `src/aircast/monitoring` | Evidently drift (calibrated), performance vs persistence, monthly verdicts |
| `src/aircast/retraining` | triggers, gates, retraining pipeline, rollback record |
| `src/aircast/dashboard` | Streamlit dashboard on the live backends, or on a committed snapshot (`bundle.py`) |
| `deploy/streamlit` | Streamlit Cloud entrypoint, pinned requirements, snapshot bundle |
| `configs/` | every threshold and window, in version-controlled YAML |
| `dvc.yaml` | reproducible pipeline (`make repro`) |
| `.github/workflows` | CI (quality → tests → Docker → GHCR), data-source check, retraining rehearsal |

## Documentation

| Doc | Topic |
|---|---|
| [00_proposal_and_architecture.md](docs/00_proposal_and_architecture.md) | problem, dataset profile, architecture, plan, amendments, status |
| [experiments.md](docs/experiments.md) | models, baselines, selection, results |
| [model_registry.md](docs/model_registry.md) | MLflow tracking, aliases, promotion rules |
| [reproducibility.md](docs/reproducibility.md) | DVC pipeline |
| [api.md](docs/api.md) | API contract and safeguards |
| [deployment.md](docs/deployment.md) | local and Docker deployment |
| [monitoring.md](docs/monitoring.md) | drift vs degradation, replay-year results |
| [retraining.md](docs/retraining.md) | triggers, gates, replay-year decisions |
| [dashboard.md](docs/dashboard.md) | dashboard tour and screenshots |
| [ci_cd.md](docs/ci_cd.md) | GitHub Actions and GHCR |
| [live_data.md](docs/live_data.md) | how to connect live data and forecast tomorrow (design guide) |

## Troubleshooting

- **`Failed to spawn: pytest` or `bad interpreter` after moving the folder.** The virtualenv stores absolute paths. Run `rm -rf .venv && make setup`.
- **The API returns 503 after moving the folder.** `mlflow.db` stores absolute artifact paths. Either retrain (`make train`), or rewrite the old path in `mlflow.db` and in the `mlartifacts/models/*/artifacts/MLmodel` files.
- **Port 5000 is busy on macOS.** The AirPlay Receiver (ControlCenter) listens on port 5000. Run `make mlflow-ui` with another port (`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001`), or turn AirPlay Receiver off in System Settings.

Data citation: Chen, S. (2017). *Beijing Multi-Site Air Quality* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5RK5G
