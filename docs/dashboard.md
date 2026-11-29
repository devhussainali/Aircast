# Dashboard (Streamlit)

```bash
make serve                          # API on :8000 (or: make docker-up for the whole stack)
make dashboard                      # http://127.0.0.1:8501
```

If the API runs on another port, set `AIRCAST_API_URL`, for example `AIRCAST_API_URL=http://127.0.0.1:8010 make dashboard`. In Docker, `make docker-up` starts the dashboard together with MLflow and the API.

**Rule: every number comes from a live backend.** The dashboard reads:
- the **API** (`/health`, `/model-info`, `/predict`);
- **MLflow** (registry versions, experiment runs);
- the **operational database** (predictions, monitoring, retraining).

When a backend is unreachable, the page shows an error instead of placeholder numbers. A test (`tests/dashboard`) runs the page against dead backends and checks exactly this.

| Tab | Shows | Source |
|---|---|---|
| **Overview** | API health and the served version against the registry champion; test MAE, skill and event recall; replay-year summary; forecasts logged per source | API, database |
| **Forecast** | Pick a station and an issue time in the replay year. The **real** 28 h of observations and the forecast weather (editable) go to the live API. Shows the forecast, alert, AQI category, the **measured** value and a chart. | Data files and API |
| **Models & experiments** | Registry versions and aliases; MLflow training-run history (approved, val/test MAE, git commit); bar chart comparing the candidates of any run | MLflow |
| **Monitoring** | Monthly verdicts; MAE against persistence; skill with its alert line; Evidently default drift against calibrated abnormal drift, with its alert line; embedded Evidently HTML reports | Database and `reports/monitoring` |
| **Retraining** | Every retraining attempt: trigger, candidate against champion, decision. **Empty until step I is implemented**, and it says so. | Database |

Charts use the validated categorical palette, with separate light and dark steps. Blue is the model, orange is persistence or the comparison, and aqua is the measured value. Every chart has tooltips and a data table, and threshold lines are explained in captions.

## Screenshots (2026-11-29, local stack: champion v2, replay year monitored)

| | |
|---|---|
| ![Overview](screenshots/dashboard_1_overview.png) | ![Forecast](screenshots/dashboard_2_forecast.png) |
| ![Models](screenshots/dashboard_3_models.png) | ![Monitoring](screenshots/dashboard_4_monitoring.png) |

To regenerate the screenshots, run `make dashboard`, then `make screenshots` in a second terminal. This uses headless Chrome through the DevTools protocol.
