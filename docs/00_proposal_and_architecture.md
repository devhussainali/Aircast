# AirCast-MLOps — Project Proposal, Dataset Research & Architecture

> Phases 0–2 deliverable · Status: **approved 2026-11-29**, with the amendments below made during implementation · **Steps A–L implemented** (see "Implementation status" at the end)
> Prepared: 2026-11-29

---

## Amendments during implementation

These are changes made during step C, each prompted by evidence. They are listed here instead of silently rewriting the plan.

| # | Change | Reason |
|---|---|---|
| A1 | Gap filling changed from interpolation to **causal forward-fill**, at most 3 hours. | Interpolation, and even "fill only short gaps", needs future values that the live API will never have. |
| A2 | Validation changed from 6 months (Mar–Aug) to a **full year** (Sep 2014–Aug 2015). Training is now Mar 2013–Aug 2014. | With summer-only validation, a model passed the quality gate but was worse than persistence in the winter test period. |
| A3 | Added a **test-period acceptance gate**. A model that does not beat persistence by at least 10% on test is saved but marked `approved: false`. | Prevents deploying a model that only looked good on validation. |
| A4 | Selection is now **constrained**. A candidate's event recall must be at least the persistence baseline's, and the lowest MAE wins among those that qualify. A raw-scale MAE-loss gradient-boosting candidate was added. | The lowest-MAE model, with a `log1p` target, biased forecasts low and missed smog episodes. This contradicted objective O2. |
| A5 | **The weather forecast for t+24 is now a model input.** In training, evaluation and replay, observed weather at t+24 plus synthetic forecast error stands in for the forecast. | With observations only, no model beat persistence on the 2015–16 test winter. Approved by the project owner on 2026-11-29. |
| A6 | **The performance retraining trigger uses the monitoring verdict** (skill vs persistence and event recall on the same rows) instead of "rolling MAE 20% worse than validation MAE". | Raw MAE follows the season: Aug 2016 was 17.5 and Dec 2016 was 63.6, both healthy (+40% and +38% skill). The raw-MAE rule would have fired every winter. Changed before any retraining result existed. See `docs/retraining.md`. |

**Integrity note.** The test period was evaluated several times while A2–A5 were diagnosed, so it is no longer a perfectly untouched holdout. The **12-month replay period (Mar 2016–Feb 2017) has never been used for any decision**. It serves as the unbiased out-of-sample evaluation in the monitoring phase.

## Contents

1. [Phase 0 — Research and project selection](#phase-0--research-and-project-selection)
2. [Phase 1 — Dataset research](#phase-1--dataset-research)
3. [Phase 2 — Proposal, architecture and plan](#phase-2--proposal-architecture-and-plan)
4. [Decisions needed before Phase 3](#decisions-needed-before-phase-3)

---

## Phase 0 — Research and project selection

### Candidate problems

Every source was fetched and checked on 2026-11-29, except #7, which is marked as unverified.

| # | Problem | Domain | Dataset (source) | Size | Real or simulated | License |
|---|---|---|---|---|---|---|
| 1 | **24-hour-ahead PM2.5 forecasting at 12 monitoring stations** | Environmental monitoring / public health | Beijing Multi-Site Air Quality (UCI #501) | 420,768 hourly rows, 2013–2017 | **Real measurements** | CC BY 4.0 |
| 2 | Turbofan engine remaining-useful-life prediction | Predictive maintenance | NASA C-MAPSS (data.nasa.gov) | 4 subsets, 707 engine trajectories in total | **Simulated** | Not specified on page |
| 3 | Taxi trip duration and demand forecasting | Smart cities / transport | NYC TLC Trip Records (nyc.gov) | Millions of rows per month, monthly parquet files | Real | City terms of use (not CC) |
| 4 | 30-day hospital readmission risk (operations, not diagnosis) | Healthcare operations | Diabetes 130-US Hospitals (UCI #296) | 101,766 encounters, 47 features | Real, de-identified | CC BY 4.0 |
| 5 | Household electricity load forecasting | Energy | Individual Household Electric Power Consumption (UCI #235) | 2,075,259 one-minute readings | Real, but **one household** | CC BY 4.0 |
| 6 | Machine failure classification | Supply chain / maintenance | AI4I 2020 (UCI #601) | 10,000 rows | **Synthetic** | CC BY 4.0 |
| 7 | Card fraud detection | Finance | ULB Credit Card Fraud (Kaggle) | 284,807 transactions | Real, but features are PCA-anonymised | Needs a Kaggle login (not fetched) |

### Scoring (1 = weak, 5 = strong)

| Criterion | 1 Air quality | 2 C-MAPSS | 3 NYC taxi | 4 Readmission | 5 Household power | 6 AI4I | 7 Fraud |
|---|---|---|---|---|---|---|---|
| Real-world importance | 5 | 4 | 3 | 4 | 3 | 3 | 5 |
| Genuine public dataset | 5 | 3 | 5 | 5 | 5 | 1 | 3 |
| Size and quality | 4 | 3 | 5 | 4 | 3 | 1 | 4 |
| ML complexity | 5 | 4 | 3 | 4 | 3 | 2 | 3 |
| MLOps opportunities | 5 | 3 | 5 | 3 | 4 | 2 | 3 |
| Monitoring and drift potential | 5 | 3 | 5 | 2 | 4 | 1 | 2 |
| Automated retraining realism | 5 | 2 | 5 | 2 | 4 | 1 | 2 |
| Uniqueness and academic value | 5 | 3 | 1 | 3 | 2 | 1 | 1 |
| Feasible on a Mac | 5 | 5 | 3 | 5 | 4 | 5 | 4 |
| **Total (out of 45)** | **44** | **30** | **35** | **32** | **32** | **17** | **27** |

### Why each candidate scored as it did

- **NYC taxi (35).** Excellent for MLOps, but it is the standard example project of the widely followed MLOps Zoomcamp course, so it scores poorly on uniqueness. The files are also large: a single month of data is bigger than the entire air-quality dataset.
- **Readmission (32).** The released data has no encounter dates, so there is no honest way to replay it over time. That makes drift and retraining artificial. It also contains sensitive attributes such as race, age and gender, which would need a fairness analysis on top.
- **Household power (32).** The data is genuine and long, but it covers one household with few features. A model trained on it does not generalise to anything beyond that home.
- **C-MAPSS (30).** A classic dataset, but it is simulated, its license is not stated, and it has no real timeline that new data could arrive along.
- **AI4I (17).** The UCI page itself says the dataset is synthetic. This conflicts with the rule against fabricated data, so it is rejected.
- **Fraud (27).** The features are anonymised with PCA, so feature engineering and drift explanations become meaningless. It also needs a Kaggle login and is very overused.

### ✅ Selected: AirCast — 24-hour-ahead PM2.5 forecasting and pollution early warning for Beijing

**Why this is the strongest choice, and not just an easy one:**

1. **Real stakes.** PM2.5 (fine particles 2.5 µm or smaller) is a leading environmental health risk. A forecast for the next day lets people and authorities act: issue alerts, move outdoor events, or restrict traffic.
2. **Real data with real problems.** The dataset has genuine sensor gaps (NA values), outliers and categorical wind data. That makes the data-validation stage meaningful rather than decorative.
3. **Real drift, so nothing has to be faked for MLOps.**
   - *Seasonal covariate drift:* the winter heating season changes the pollution regime every year.
   - *Long-term trend:* during Beijing's Clean Air Action, pollution fell from 2013 to 2016 and then **rose again in 2016–17**. The profile below measures this.
   - *Per-station differences:* urban stations behave differently from suburban ones.
   - This lets the project **demonstrate that a drift alert does not always mean model failure.** Seasonal drift is expected, and a model trained on two full years may handle it well.
4. **Natural delayed ground truth.** A forecast made at 10:00 today is checked against the measurement at 10:00 tomorrow. This is exactly the delayed-label situation that real model monitoring has to handle.
5. **Non-trivial machine learning.**
   - Time-series feature engineering: lags, rolling windows and cyclical encoding of time.
   - A strict time-based split with an embargo period to prevent leakage.
   - Honest baselines to beat (persistence and climatology).
   - Both a regression output (µg/m³) and a derived alert category.
6. **Unique.** It is far less common than the NYC taxi, Titanic or fraud projects, and it ties into a published study (Zhang et al., 2017, *Proc. R. Soc. A*).
7. **Mac-friendly.** The download is 7.8 MB and the data is 420k rows. Training takes minutes on your M-series Mac with 16 GB RAM.

---

## Phase 1 — Dataset research

### Source and provenance

| Item | Value |
|---|---|
| Name | Beijing Multi-Site Air Quality |
| Repository | UCI Machine Learning Repository, dataset #501 |
| Landing page | https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data |
| Direct download | https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip (7.8 MB) |
| DOI | [10.24432/C5RK5G](https://doi.org/10.24432/C5RK5G) |
| License | **CC BY 4.0**: free to use and modify, attribution required |
| Creator | Song Chen (donated 2019-09-19) |
| Citation | Chen, S. (2017). *Beijing Multi-Site Air Quality* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5RK5G |
| Paper | Zhang, S., Guo, B., Dong, A., He, J., Xu, Z., & Chen, S. X. (2017). Cautionary tales on air-quality improvement in Beijing. *Proc. R. Soc. A*, 473(2205). |
| Original data origin | Pollutants: Beijing Municipal Environmental Monitoring Center. Meteorology: matched to the nearest China Meteorological Administration weather station. |
| Coverage | Hourly, 2013-03-01 00:00 to 2017-02-28 23:00, 12 stations |

**How the download is verified:** the ingestion stage will record the SHA-256 checksum of the zip file in `configs/data.yaml` and refuse to continue if the checksum changes.

### Schema

The raw data is one CSV per station, all with identical columns.

| Column | Type | Unit | Role |
|---|---|---|---|
| `No` | int | — | Row index (dropped) |
| `year`, `month`, `day`, `hour` | int | — | Combined into a `timestamp` (local time, Beijing) |
| `PM2.5` | float | µg/m³ | **Target source** (value 24 hours ahead) and lag features |
| `PM10`, `SO2`, `NO2`, `CO`, `O3` | float | µg/m³ | Co-pollutant features |
| `TEMP` | float | °C | Weather feature |
| `PRES` | float | hPa | Weather feature |
| `DEWP` | float | °C | Weather feature (dew point) |
| `RAIN` | float | mm | Weather feature |
| `wd` | categorical | 16 compass points | Wind direction, converted to sin/cos components |
| `WSPM` | float | m/s | Wind speed |
| `station` | categorical | 12 sites | Station identifier |

### Data quality profile

Measured directly from the downloaded files (`scripts/profile_beijing.py`, Python standard library only):

#### Files and integrity

- **Zip file:** 8,192,212 bytes, SHA-256 `b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4`.
- **Contents:** 12 station CSVs, plus `data.csv` and `test.csv`, which are small UCI sample files and are not used.

#### Row counts and keys

| Check | Result |
|---|---|
| Total rows | **420,768**, which is 12 stations × 35,064 hours. The hourly grid is complete; there are no missing timestamp rows. |
| Duplicate (station, timestamp) keys | **0** |
| Rows with at least one NA | 38,600 (9.2%) |

#### Missing values per column

| Column | Missing | % |
|---|---|---|
| PM2.5 | 8,739 | 2.08% |
| PM10 | 6,449 | 1.53% |
| SO2 | 9,021 | 2.14% |
| NO2 | 12,116 | 2.88% |
| **CO** | 20,701 | **4.92%** |
| O3 | 13,277 | 3.16% |
| TEMP | 398 | 0.09% |
| PRES | 393 | 0.09% |
| DEWP | 403 | 0.10% |
| RAIN | 390 | 0.09% |
| WSPM | 318 | 0.08% |
| wd | 1,822 | 0.43% |

#### PM2.5 gaps

| Gap length | Number of gaps |
|---|---|
| 1–3 hours | 2,474 (can be interpolated) |
| 4–24 hours | 326 |
| More than 24 hours | 37 |

The longest gap is **343 hours (about 14 days)**. Long gaps break the lag features, so affected rows are excluded from training and fail validation at serving time.

#### Value ranges (min / median / mean / p99 / max)

| Column | Min | Median | Mean | p99 | Max |
|---|---|---|---|---|---|
| PM2.5 | 2 | 55 | 79.8 | 370 | 999 |
| PM10 | 2 | 82 | 104.6 | 422 | 999 |
| CO | 100 | 900 | 1,230.8 | 6,000 | 10,000 |
| O3 | 0.2 | 45 | 57.4 | 245 | 1,071 |
| TEMP | -19.9 | 14.5 | 13.5 | 33.8 | 41.6 |
| WSPM | 0 | 1.4 | 1.7 | 6.1 | 13.2 |

- PM2.5 is **strongly right-skewed** (mean 79.8 against a median of 55), which is why a `log1p` target transform is planned.

#### Suspicious values

| Value | Count | Treatment |
|---|---|---|
| Exactly **999** (PM2.5 or PM10) | 4 | Likely instrument caps or sentinels. Flagged by validation. |
| CO at the cap of **10000** | 56 | Flagged by validation |
| O3 **above 500** | 18 | Flagged by validation |

- **Validation rule:** flag these values and exclude them from training targets. Never drop them silently.

#### Wind direction

- 16 compass categories, all present and well populated. The most frequent is NE with 43,335 rows; the least frequent is W with 17,563.

#### Drift is real and visible in the raw data

PM2.5 per "data year", running March to February:

| Year | Mean | Median | Hours > 75 µg/m³ |
|---|---|---|---|
| 2013–14 | 86.7 | 63.0 | 43.9% |
| 2014–15 | 81.3 | 60.0 | 41.5% |
| 2015–16 | 73.1 | 46.0 | 33.8% |
| **2016–17** | **78.1** | **52.0** | **37.0%** |

- **Pollution fell for three years, then rose again in 2016–17.** This is the period used for the production replay, so the replay will test the model against a genuine reversal of the trend it was trained on.
- **Seasonal effect:** the mean is 94.9 in the heating season (November–March), against 69.0 in the rest of the year (April–October). Hours above 75 are 44.6% against 35.2%.

### Limitations

1. **Historical, not live.** The data ends in February 2017. Production use is simulated by *replaying real 2016–17 data month by month*. The measurements are real; only the timing of their arrival is simulated.
2. **No archived weather forecasts.** Operational systems use the weather forecast for tomorrow, and the dataset contains none. Following amendment A5, the model takes a forecast as input. In training and replay, that forecast is *observed weather at t+24 plus synthetic noise* sized like typical 24-hour forecast errors. Real forecast errors are larger in extreme weather and correlated over time, so the **reported accuracy is an optimistic estimate**. The live API accepts real forecasts.
3. **Meteorology is approximate.** Weather comes from the *nearest* weather station, not from the air-quality site itself.
4. **Sensor gaps and outliers.** Missing values are handled explicitly and never silently filled with zeros. Gaps are filled *causally*: the last observation is carried forward for at most 3 hours, never interpolated from future values. Training targets use only measured PM2.5, never filled-in values.
5. **Single city, older period.** The model should not be claimed to generalise to other cities or to the present day.
6. **Not a health product.** Outputs are educational forecasts and are not official air-quality advisories.

### Synthetic data policy

The **only** synthetic data in the project will be the *drift-injection fixtures* used in automated tests, for example a simulated faulty temperature sensor or a station outage. These fixtures live in `tests/fixtures/synthetic/`, carry a `SYNTHETIC` flag in their metadata, and are never used for training or for reported metrics.

---

## Phase 2 — Proposal, architecture and plan

### Problem statement

Sudden spikes in PM2.5 in Beijing can be dangerous for vulnerable people. Air quality is easy to measure but harder to anticipate. Given the last 24 hours of pollutant and weather observations at a monitoring station, plus the weather forecast for the next day (amendment A5), **predict the PM2.5 concentration 24 hours ahead**, and translate it into the China HJ 633-2012 air-quality category:

| Category | PM2.5 (µg/m³) |
|---|---|
| Excellent | 0–35 |
| Good | 35–75 |
| Lightly polluted | 75–115 |
| Moderately polluted | 115–150 |
| Heavily polluted | 150–250 |
| Severely polluted | > 250 |

The system must stay reliable after deployment, as seasons, emission policy and sensors change.

### Objectives

| # | Objective | Measured by |
|---|---|---|
| O1 | Beat naive forecasting | Test MAE at least 10% lower than *persistence* (the PM2.5 now, used as the forecast for tomorrow) and lower than *station-hour-month climatology* |
| O2 | Catch high-pollution events | Recall of "PM2.5 > 75 µg/m³" (above the China 24-hour Grade II limit), reported next to precision |
| O3 | Full traceability | Every prediction can be traced to a model version, MLflow run, data version (DVC) and git commit |
| O4 | Safe deployment | The API serves only a model with the `champion` alias that passed validation gates. If none exists, it refuses to predict. |
| O5 | Observability | Monthly reports covering data drift, prediction drift and performance on labels that have arrived |
| O6 | Controlled retraining | Retraining is triggered automatically, evaluated against the current champion, promoted only after passing gates, and can be rolled back with one command |

### Evaluation criteria (defined in advance)

- **Primary metric for model selection: MAE** (mean absolute error, in µg/m³) on the time-based validation period. MAE was chosen because it has the same units as PM2.5 and is easy to interpret, and it is less dominated by rare extreme spikes than RMSE.
- **Secondary metrics:** RMSE, R², MAE per station, and recall/precision/F1 for the "> 75 µg/m³" event.
- **Baselines, which every model must beat:**
  - **Persistence:** tomorrow's PM2.5 at this hour equals today's.
  - **Climatology:** the training-period mean for the same station, month and hour.

### Model plan

| Step | Models | Purpose |
|---|---|---|
| Baselines | Persistence, climatology | The minimum bar every model must clear |
| Linear | Ridge regression (scaled features) | Simple, interpretable reference |
| Tree ensembles | Random Forest, **HistGradientBoosting** (scikit-learn) | Expected best performers; handle non-linearity and NaNs |
| Tuning | `RandomizedSearchCV` + `TimeSeriesSplit` (inside the training period only) | Hyperparameter search without leakage |
| Target transform | `log1p(PM2.5)` compared with raw values | PM2.5 is heavily right-skewed |

The plan deliberately uses scikit-learn only. It covers everything needed, and avoids the native-library problems that LightGBM and XGBoost sometimes have on Apple Silicon (LightGBM, for example, needs `libomp`). If time allows, LightGBM can be added later as an optional experiment.

### Feature engineering

Features are computed per station, using data at or before time *t* only:

- **PM2.5 lags:** values at t, t-1, t-2, t-3, t-6, t-12 and t-24 hours.
- **Rolling statistics:** 6-hour, 12-hour and 24-hour rolling mean, plus 24-hour standard deviation and maximum.
- **Co-pollutants:** PM10, NO2, CO, SO2 and O3 at time t, plus the 24-hour change in CO, a combustion signal.
- **Weather:** TEMP, PRES, DEWP, RAIN and WSPM at t; 24-hour rainfall total; DEWP−TEMP spread (a humidity proxy); 24-hour change in pressure.
- **Wind:** wind direction converted to sin/cos, and wind vector components u = WSPM·sin and v = WSPM·cos.
- **Calendar:** hour, day of week and month as sin/cos; a heating-season flag (15 November to 15 March).
- **Station:** one-hot encoded.

**The same feature code runs in training and in the API**, using one shared Python module. This prevents *training/serving skew*, which is one of the most common production machine-learning bugs.

### Leakage-safe time-based split

```
2013-03 ──── 2014-08 │ 2014-09 ──── 2015-08 │ 2015-09 ─ 2016-02 │ 2016-03 ─────────── 2017-02
  TRAIN (18 mo)       │ VALIDATION (12 mo)   │   TEST (6 mo)      │ PRODUCTION REPLAY STREAM (12 mo)
  tuning: TimeSeries- │ model selection, all │ acceptance gate    │ fed month by month to the live
  Split inside train  │ seasons (amend. A2)  │ (amend. A3)        │ API; never used for decisions
```

- **24-hour embargo:** the last 24 hours before each split boundary are dropped, because their targets would fall in the next period.
- **No random shuffling anywhere.** All random seeds are fixed in config.

### System architecture

```mermaid
flowchart LR
    subgraph SRC["Data source"]
        UCI[(UCI #501 zip\nCC BY 4.0)]
    end

    subgraph PIPE["Training pipeline · DVC stages"]
        ING[ingest\nchecksum + unzip] --> VAL[validate\npandera schema\n+ quality rules]
        VAL --> PRE[preprocess\nclean, short-gap fill]
        PRE --> FEA[features\nshared feature module]
        FEA --> SPL[split\ntime-based + embargo]
        SPL --> TRN[train\nbaselines + models\n+ tuning]
        TRN --> EVA[evaluate\nMAE, RMSE, event recall]
    end

    subgraph REG["MLflow"]
        TRK[(Tracking\nparams, metrics,\nartifacts)]
        MR[(Model Registry\naliases: champion /\nchallenger / previous)]
    end

    subgraph SERVE["Serving · Docker Compose"]
        API[FastAPI\n/health /predict\n/model-info]
        DB[(SQLite\nprediction log +\nground truth)]
        UI[Streamlit dashboard]
    end

    subgraph MON["Monitoring & retraining"]
        REP[Replay simulator\nreal 2016-17 data]
        EVI[Evidently\ndata drift, prediction\ndrift, performance]
        TRG{Retrain\ntrigger?}
        RET[Retrain + gates\ncandidate vs champion]
    end

    subgraph CI["GitHub Actions"]
        QA[lint, types, tests] --> IMG[Docker build\n+ smoke test] --> GHCR[(GHCR image)]
    end

    UCI --> ING
    TRN --> TRK
    EVA -->|passes gates| MR
    MR -->|load champion| API
    REP -->|HTTP requests| API
    API --> DB
    REP -->|labels 24h later| DB
    DB --> EVI
    EVI --> TRG
    TRG -->|yes| RET
    RET -->|promote or reject| MR
    API --> UI
    TRK --> UI
    EVI --> UI
```

### End-to-end MLOps workflow

1. **Ingest:** download the zip, verify its SHA-256 checksum, and extract the 12 CSVs to `data/raw/` (tracked by DVC).
2. **Validate:** check the schema, types, value ranges and timestamp continuity per station, missing-value thresholds and duplicates. **The pipeline stops if a check fails**, and a JSON validation report is saved.
3. **Preprocess:** build timestamps, sort by station and time, carry the last observation forward for at most 3 hours (causal, identical in the API), keep the measured-only PM2.5 as the target source, and cap physically impossible values.
4. **Feature engineering:** run the shared feature module described above.
5. **Split:** time-based, with the embargo.
6. **Train:** baselines, Ridge, Random Forest and HistGradientBoosting, plus tuning. Every run is logged to MLflow.
7. **Evaluate:** metrics on validation, and the test period once for the final model.
8. **Register:** the best model by validation MAE is registered and wrapped together with its preprocessing as a single pipeline artifact.
9. **Promote:** gates are checked, then the `champion` alias is set.
10. **Serve:** FastAPI loads the champion and logs every prediction to SQLite.
11. **Replay:** the real 2016–17 data is sent hour by hour, month by month, and ground truth is attached 24 hours later.
12. **Monitor:** monthly Evidently reports (data drift, prediction drift, performance) are stored as HTML and JSON.
13. **Trigger:** if a retraining rule fires, the retraining pipeline runs.
14. **Retrain and gate:** a candidate is trained on an expanding window, compared with the champion on the same unseen recent window, then promoted or rejected.
15. **Rollback:** `make rollback` moves `champion` back to `previous_champion`.

### Retraining triggers and promotion rules

**Triggers (any one starts retraining):**

| Trigger | Rule (initial values, kept in `configs/monitoring.yaml`) | Type |
|---|---|---|
| Performance | Rolling 30-day MAE on labelled predictions is more than 20% worse than the champion's validation MAE | Actual degradation |
| Drift plus evidence | Evidently drift share is above 50% of features **and** at least 14 days of new labelled data are available | Data drift |
| Schedule | 90 days since the last training | Freshness |

**Gates the candidate must pass:**

1. **Data gate:** the new data passes the same validation as in step 2.
2. **Absolute gate:** the candidate's MAE is at least 10% better than persistence on the evaluation window. It produces no NaN or negative predictions, and its high-pollution recall is at or above the configured minimum.
3. **Relative gate:** the candidate's MAE is at least 2% lower than the champion's **on the same held-out recent window**, and no single station gets more than 10% worse.
4. **Serving gate:** the candidate loads in the API code path and reproduces stored "golden" predictions.

- A candidate that fails gate 1 or 2 is **rejected and not registered**. The run is kept in MLflow with the rejection reason.
- A candidate that passes gates 1 and 2 is **registered** and given the alias `challenger`.
- A challenger that passes gates 3 and 4 is **promoted**: the old champion becomes `previous_champion`, and the challenger becomes `champion`.
- A retraining history table records every decision, and the dashboard shows it.

All thresholds start as the values above and will be **calibrated in Phase 3** from the actual baseline numbers. Any change to them is committed to config with an explanation.

### Drift, concept drift and degradation

These three are kept separate in both the reports and the dashboard:

| Signal | What it means | How it is detected | Needs labels? |
|---|---|---|---|
| **Data (covariate) drift** | The *inputs* look different, for example winter versus summer | Evidently per-feature statistical tests, recent month compared with the training reference | No |
| **Prediction drift** | The *outputs* look different | Distribution test on the predictions | No |
| **Concept drift** | The *relationship* between inputs and PM2.5 changed, for example after new emission controls | Error rises while inputs look similar; trends in the residuals | Yes |
| **Performance degradation** | The model is actually *less accurate* | MAE, RMSE and recall on labelled data, compared with the champion's validation values and with persistence | Yes |

The dashboard will state explicitly that **a drift alert is a warning to investigate, not proof that the model is failing.** Only performance measured on real labels counts as proof.

### Technology stack

| Concern | Tool | Why this one (and not the alternative) |
|---|---|---|
| Language | **Python 3.12** in a virtual environment | Your system has Python 3.14, which is newer than some MLOps libraries fully support. Python 3.12 is the safe, widely supported version. |
| Environment | **uv** | Fast installs and a lock file, so builds are reproducible. One `brew install`. |
| Data | pandas, numpy, pyarrow (parquet) | Industry standard |
| Validation | **pandera** | Declares the schema in Python. Lighter than Great Expectations, with the same idea. |
| ML | **scikit-learn** | Covers every model needed here; `Pipeline` bundles preprocessing and model into one object |
| Experiments and registry | **MLflow** (SQLite backend, local artifact store) | Tracking, model registry, versions and aliases. Free and local. |
| Data and pipeline versioning | **DVC** (local remote folder) | Versions the data, defines the pipeline as stages in `dvc.yaml`, and `dvc repro` reruns only what changed. Git stores small pointer files only. |
| API | **FastAPI** + Pydantic v2 + Uvicorn | Type-checked requests and responses, plus automatic OpenAPI docs |
| Storage for predictions | **SQLite** via SQLAlchemy | No server needed. Switching to Postgres later only means changing the connection URL. |
| Monitoring | **Evidently** (pinned version) | Drift and regression reports as HTML and JSON |
| Dashboard | **Streamlit** | A Python-only interface that reads the real API, MLflow and the reports |
| Containers | Docker + Docker Compose | API, MLflow and dashboard as separate services |
| CI/CD | GitHub Actions; GitHub Container Registry (GHCR, free) | Uses the built-in `GITHUB_TOKEN`, so no cloud credentials are needed |
| Code quality | ruff (lint and format), mypy (types), pytest + coverage, pre-commit | Fast and standard |
| Task runner | Makefile | One-word commands such as `make train` or `make retrain` |

**Deliberately not used:**

- Airflow, Kubeflow and Prefect. For one pipeline, they are heavy to run locally. DVC stages, a Python CLI and a GitHub Actions schedule show the same ideas.
- Kubernetes. Too much for this project.
- Feast (feature store). One shared feature module is enough here.
- Postgres. SQLite is enough here.

Each of these appears as a possible future improvement instead.

### Folder structure

```
MLOps/
├── README.md
├── Makefile                      # make setup / data / train / serve / monitor / retrain / rollback / test
├── pyproject.toml                # dependencies (managed by uv) + ruff/mypy/pytest config
├── uv.lock
├── dvc.yaml / dvc.lock / params.yaml
├── .env.example                  # documented env vars, never real secrets
├── .pre-commit-config.yaml
├── configs/
│   ├── data.yaml                 # URL, checksum, split dates, embargo
│   ├── features.yaml             # lags, windows
│   ├── model.yaml                # candidate models + search spaces
│   └── monitoring.yaml           # drift thresholds, retrain triggers, promotion gates
├── data/                         # DVC-tracked, git-ignored
│   ├── raw/  interim/  processed/  reference/
├── src/aircast/
│   ├── config.py                 # typed config loading (pydantic-settings)
│   ├── logging_utils.py
│   ├── data/      ingest.py  validate.py  schemas.py  preprocess.py
│   ├── features/  build.py       # SHARED by training and serving
│   ├── models/    baselines.py  train.py  evaluate.py  registry.py  promote.py
│   ├── serving/   app.py  schemas.py  model_loader.py  prediction_store.py
│   ├── monitoring/ drift.py  performance.py  reports.py
│   ├── retraining/ triggers.py  pipeline.py  gates.py
│   └── simulation/ replay.py     # replays real 2016-17 data through the API
├── dashboard/app.py              # Streamlit
├── docker/
│   ├── api.Dockerfile  dashboard.Dockerfile  mlflow.Dockerfile
├── docker-compose.yml
├── .github/workflows/
│   ├── ci.yml                    # lint → unit → data/model tests → integration → docker smoke
│   ├── cd.yml                    # on main + CI green → push image to GHCR
│   └── retrain.yml               # scheduled/manual retraining check
├── tests/
│   ├── unit/  integration/  data/  model/
│   └── fixtures/ (small real sample + clearly-labelled synthetic/)
├── reports/  monitoring/  validation/  evaluation/   # generated evidence
└── docs/
    ├── 00_proposal_and_architecture.md   ← this file
    ├── dataset.md  api.md  mlops_workflow.md  testing.md  deployment.md  report.md
```

### Storage requirements

| Store | Contents | Tech | Size |
|---|---|---|---|
| Raw and processed data | CSV and parquet files | DVC-tracked local folder, with a local DVC remote under `~/aircast-dvc-store` | ~100 MB |
| Experiment metadata | Runs, parameters, metrics | MLflow, SQLite `mlflow.db` | < 50 MB |
| Model artifacts | Pickled scikit-learn pipelines and signatures | MLflow artifact store | ~10–200 MB per version (Random Forest is the largest) |
| Operational database | Tables `predictions`, `ground_truth`, `monitoring_runs`, `retraining_events` | SQLite `aircast.db` | < 200 MB after a full replay |
| Reports | Evidently HTML/JSON, validation JSON | `reports/` | < 100 MB |

### API design

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness and readiness: is the model loaded, which version, is the database reachable. Returns `503` if no approved model is loaded. |
| `GET /model-info` | Model name, version, alias, MLflow run ID, training data window, validation metrics, feature list, and the git commit and DVC data hash it was built from |
| `POST /predict` | Input: station plus the last ≥ 25 hourly observations. Output: predicted PM2.5 for t+24h, AQI category, high-pollution flag, model version and prediction ID. |
| `POST /predict/batch` | Several stations or windows at once |
| `POST /admin/reload` | Reloads the champion after a promotion. Protected by an `ADMIN_TOKEN` environment variable. |

**Safeguards:**

- The API loads the model **by alias** (`models:/aircast-pm25@champion`), never by "latest version".
- When it loads a model, it checks that the model carries the tag `validation_status=approved` and that the feature schema matches the code.
- Every response states the model version that produced it.
- Invalid input (wrong station, missing hours, values outside physical ranges, bad timestamps) returns a clear `422` error.
- Logs are structured JSON with request IDs.

### Testing strategy

| Layer | What is tested | Where it runs |
|---|---|---|
| Unit | Feature functions (no look-ahead, correct lags), wind encoding, preprocessing rules, gate logic, trigger logic | Local + CI |
| Data | Schema and validation rules on a small **real** sample fixture; validation must catch bad data in the synthetic fixtures | Local + CI |
| Model | Training on the sample beats persistence; the same seed gives the same predictions (reproducibility); the saved and loaded pipeline gives identical outputs | Local + CI |
| API | All endpoints, invalid inputs, the 503 response when no approved model exists, the response schema | Local + CI (FastAPI TestClient) |
| Integration | Pipeline from ingestion to prediction on the sample; MLflow register → alias → load; retraining promotes a better candidate and rejects a worse one; rollback | Local + CI |
| Monitoring | A drift report flags injected synthetic drift and stays quiet on a reference-versus-reference comparison | Local + CI |
| Container | Build the image, start the container, the health check turns healthy, `/predict` works | Local Docker + CI |
| CI/CD | The workflows run on GitHub | Needs your GitHub repository |

CI uses a committed **small real sample** (a few weeks of data from 2 stations) so it is fast and does not depend on UCI being online. The full dataset is used locally.

### Deployment strategy

1. **Local development:** `make serve`, which runs Uvicorn with MLflow on localhost.
2. **Docker Compose (main demo):** `docker compose up` starts the `mlflow`, `api` and `dashboard` services, with volumes for the databases and artifacts, health checks, and a non-root user.
3. **CD:** after CI passes on `main`, the API image is pushed to **GHCR**. This is free and only needs the built-in `GITHUB_TOKEN`.
4. **Optional cloud:** for example Render or Fly.io free tiers, or Hugging Face Spaces for the dashboard. **I will not do this without your explicit approval**, and I will not claim it was done unless it actually was.

**Security:**

- Secrets (such as `ADMIN_TOKEN` and registry credentials) come only from environment variables or GitHub Secrets. `.env` is git-ignored and `.env.example` documents the variables.
- Containers run as a non-root user.
- Dependencies are pinned in a lock file.

### Monitoring strategy

- **Reference data:** a sample of the training and validation features, frozen with the model version.
- **Monthly report (and on demand):**
  - Evidently data-drift report per feature and overall.
  - Prediction-drift report.
  - Regression-quality report on labels that have arrived.
  - MAE per station.
  - Event recall.
  - Comparison with persistence over the same period.
- **Operational:** request count, error rate and latency from the API logs.
- Every report is saved as HTML and JSON, and a summary row is stored in `monitoring_runs`, which the dashboard reads.

### Phased implementation plan

Each phase ends with a **verification gate**: its tests are run and must pass, and I report the results to you before moving on.

| Step | Covers your phases | Deliverable | Verification gate |
|---|---|---|---|
| A | Setup | uv environment (Python 3.12), git init, pyproject, Makefile, pre-commit, config loader | `make lint` and `pytest` (smoke) pass |
| B | 3 (data) | ingest, validate and preprocess modules, validation report | Unit and data tests pass; validation report produced on the full dataset |
| C | 3 (ML) | features, split, baselines, models, tuning, evaluation | Test for no look-ahead; best model beats persistence on validation; results table |
| D | 4 | MLflow tracking, registry, aliases, promotion rules | Integration test: register → alias → load |
| E | 5 | DVC pipeline (`dvc.yaml`) and local remote | `dvc repro` is a no-op when nothing changed; a demo of reproducing an earlier experiment |
| F | 6 | FastAPI service, prediction store | API tests, including invalid input and the no-champion → 503 case |
| G | 7 | Dockerfiles, Compose, health checks | Container builds; health check healthy; `/predict` works in Docker |
| H | 9 | Replay simulator, Evidently monitoring, reports | Drift test (synthetic injection vs. clean data); monthly reports from the real replay |
| I | 10 | Triggers, retraining pipeline, gates, rollback | Tests: a better candidate is promoted, a worse one is rejected, and rollback restores the previous model |
| J | 11 | Streamlit dashboard | Manual check against the live backend; screenshots |
| K | 8 | GitHub Actions CI, CD and retraining workflows | `act` dry-run locally where possible; a real run once you push to GitHub |
| L | 12–14 | Full test sweep, deployment docs, README, report, screenshots | Coverage report; everything that could not be tested is listed |

CI/CD (step K) comes after Docker and retraining so that the workflows test real code rather than placeholders. A minimal lint-and-test workflow will still exist from step A.

### Local environment check (done 2026-11-29)

| Item | Found | Action needed |
|---|---|---|
| macOS 27.2.1, Apple Silicon (arm64), 16 GB RAM, 8 cores, 341 GB free | ✅ | — |
| Python | 3.14.6 only | Install **uv**, which provides Python 3.12: `brew install uv` |
| Homebrew | ✅ | — |
| git | 2.54 ✅ (folder is not yet a repository) | `git init` in step A |
| Docker | ❌ not installed | Install Docker Desktop (free for personal and education use) **or** Colima, which is open source: `brew install colima docker docker-compose` |
| GitHub CLI `gh` | ❌ | Optional: `brew install gh` |
| GitHub repository | Unknown | Needed for CI/CD (step K) |

---

## Decisions needed before Phase 3

1. **Approve the project:** AirCast, 24-hour-ahead PM2.5 forecasting on UCI Beijing Multi-Site Air Quality.
2. **Forecast horizon:** 24 hours ahead (recommended: useful and challenging) or 1 hour ahead (easier, higher accuracy, less useful).
3. **Docker runtime:** Docker Desktop or Colima.
4. **GitHub:** do you have a repository for this project? It can be created later, before step K.
5. **Permission to install tools:** `brew install uv` now, plus Docker at step G.

---

## Implementation status (2026-11-29)

| Step | Status | Evidence |
|---|---|---|
| A–H, J, K | ✅ | `docs/experiments.md`, `model_registry.md`, `reproducibility.md`, `api.md`, `deployment.md`, `monitoring.md`, `dashboard.md`, `ci_cd.md` |
| **I** — triggers, retraining pipeline, gates, rollback | ✅ | `src/aircast/retraining/`, `docs/retraining.md`. 24 tests (better candidate promoted, worse rejected, rollback restores). Real replay-year run: 4 schedule-triggered attempts, all correctly kept champion v2. |
| **L** — test sweep, docs, README | ✅ | 182 tests passing plus 6 container tests, coverage 91%; `README.md`; this table |
| Live data collection | Not built | Design: `docs/live_data.md` |
