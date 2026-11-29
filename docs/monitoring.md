# Monitoring (step H)

## What is monitored, and why the signals are kept separate

| Signal | Question it answers | Needs labels? | Tool | Can it prove the model is failing? |
|---|---|---|---|---|
| **Data drift** | Do the *inputs* look different from training? | No | Evidently `DataDriftPreset` (per-feature tests) | **No.** A warning to investigate. |
| **Prediction drift** | Do the *forecasts* look different? | No | Evidently `ValueDrift` on the prediction | **No** |
| **Performance** | Are forecasts *less accurate*, measured against real PM2.5 24 h later? | Yes | Own metrics plus Evidently `RegressionPreset`; persistence on the same rows | **Yes.** The only proof. |
| **Concept drift** | Did the input → PM2.5 relationship change? | Yes | Inferred: performance degrades **while** inputs look normal | Indirectly |
| **Operations** | Latency, rejected requests, alerts raised | No | Prediction log and replay counters | — |

### Monthly verdict

| Performance alert | Abnormal data drift | Verdict | Meaning |
|---|---|---|---|
| no | no | `HEALTHY` | Nothing to do |
| no | yes | `DRIFT_ONLY` | Inputs changed but accuracy is fine. Investigate; **no retraining needed for drift alone.** |
| yes | yes | `DEGRADED_WITH_DRIFT` | Likely covariate shift. Retraining is a candidate action. |
| yes | no | `DEGRADED_NO_DRIFT` | **Possible concept drift.** Same-looking inputs, worse results. |
| too few labels | any | `PERFORMANCE_UNKNOWN` | Labels have not arrived yet |

A **performance alert** fires when, on labelled rows, the skill vs. persistence falls below 10% (the same bar as the training gate), or when event recall falls below 90% of persistence's recall.

## How production is simulated

`aircast simulate` replays the **never-used replay year** (Mar 2016–Feb 2017) through the **live API**, month by month:

1. **Requests:** one forecast per station every 6 hours, using real observations (28 h) plus the forecast proxy. They go through `POST /predict/batch` with the tag `X-AirCast-Source: replay`.
2. **Logging:** the API logs every prediction with the exact feature row it used.
3. **Ground truth:** after each month, the real measured PM2.5 "arrives" in the `ground_truth` table. Only the *timing* is simulated.
4. **Report:** `aircast monitor` builds the report (Evidently HTML, `summary.json`, and a row in the `monitoring_runs` table).

## Key finding: default drift tests are meaningless here, so they are calibrated

On the first pass, Evidently's default per-feature tests flagged **76–96 % of features as drifted in every month**. That held even against the *same calendar month* in training, and even though performance was excellent.

To check whether this was real, `aircast calibrate-drift` ran the same tests on the **test period**: months the model never trained on, where its performance is known to be good (+40% skill). Defaults flagged **80–100 %** there too. The reason:

- The weather and pollution of a given month differ a lot from year to year.
- Normal drift scores reach about 1.0 (normalised Wasserstein distance) for features such as TEMP and PM2.5.
- That is **ten times** Evidently's default threshold of 0.1.

**The fix:**
1. Each feature gets its own *normal range*: the worst score it showed in the known-good months, plus a 25% margin.
2. A month alerts only if **more than 30% of features** go beyond their normal range.
3. Both numbers were fixed **before** the replay year was re-scored, so they are not tuned to it.

Evidently's raw reports are still generated for transparency, and the calibrated layer sits on top of their scores.

## Results: the full replay year (2026-11-29, champion v2)

| Month | Forecasts | Rejected (422) | Labelled | MAE | Persistence MAE | Skill | Bias | Event recall (model / persistence) | Evidently default drift | **Calibrated abnormal drift** | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2016-03 | 1482 | 6 | 1455 | 37.4 | 68.4 | +45% | −19.5 | 0.73 / 0.60 | 80% | 0% | HEALTHY |
| 2016-04 | 1418 | 22 | 1358 | 27.1 | 51.2 | +47% | −9.8 | 0.71 / 0.42 | 84% | 0% | HEALTHY |
| 2016-05 | 1477 | 11 | 1443 | 22.1 | 40.2 | +45% | −0.7 | 0.43 / 0.26 | 89% | 0% | HEALTHY |
| 2016-06 | 1414 | 26 | 1386 | 22.0 | 35.4 | +38% | −7.9 | 0.43 / 0.39 | 87% | 0% | HEALTHY |
| 2016-07 | 1446 | 42 | 1405 | 26.9 | 39.7 | +32% | −5.7 | 0.58 / 0.52 | 87% | 0% | HEALTHY |
| 2016-08 | 1486 | 1 | 1468 | 17.5 | 29.0 | +40% | +6.7 | 0.67 / 0.27 | 76% | 2% | HEALTHY |
| 2016-09 | 1379 | 49 | 1292 | 27.0 | 39.0 | +31% | −10.0 | 0.52 / 0.52 | 87% | 0% | HEALTHY |
| 2016-10 | 1454 | 33 | 1420 | 30.2 | 52.1 | +42% | −2.4 | 0.86 / 0.69 | 91% | 0% | HEALTHY |
| 2016-11 | 1440 | 0 | 1434 | 34.8 | 72.9 | +52% | −14.2 | 0.78 / 0.60 | 96% | 4% | HEALTHY |
| 2016-12 | 1487 | 1 | 1474 | 63.6 | 103.2 | +38% | **−50.5** | 0.81 / 0.63 | 91% | 0% | HEALTHY |
| 2017-01 | 1472 | 4 | 1467 | 46.5 | 90.5 | +49% | −14.1 | 0.82 / 0.65 | 91% | 2% | HEALTHY |
| 2017-02 | 1295 | 1 | 1254 | 36.2 | 71.5 | +49% | −5.9 | 0.75 / 0.45 | 84% | 2% | HEALTHY |

**Whole year:** 16,856 labelled forecasts.

| | Model | Persistence |
|---|---|---|
| MAE | **32.8** | 58.0 (**+43.5% skill**) |
| RMSE | 55.3 | 88.3 |
| R² | 0.559 | — |
| Bias | −11.3 | — |
| Event recall | **0.70** | 0.54 |
| Event precision | **0.79** | 0.53 |

This is the project's **honest out-of-sample estimate**, because the replay year was never used for any decision. It agrees with the test period (+40%), so the repeated test-set inspections during development did not inflate the estimate.

### What this shows

1. **Drift is not failure.** Uncalibrated drift "alerts" fired every month while the model beat persistence by 31–52%. Acting on them would have meant 12 needless retrainings.
2. **There was no concept drift.** Pollution rose again in 2016–17 (see the Phase 1 data profile), but the model kept its skill. Its weather and recent-pollution features explain the change.
3. **Rejected requests are real sensor outages.** Between 0 and 49 a month (about 1.4% overall), these are requests where the latest PM2.5 was missing for more than 3 hours. The API declined to guess.
4. **There is a blind spot.** In **December 2016** the model under-predicted by 50 µg/m³ on average during extreme smog episodes. It still beat persistence by 38%, so no rule fired. **Systematic bias is not part of the alert rules.** A bias alert is a recommended improvement, and it is not added after the fact, so the rules are not tuned to the results.
5. **Operations:** p50 latency about 32 ms and p95 about 45 ms per forecast (service time, as logged).

## Caveats

- Accuracy uses the **forecast proxy** (observed weather plus synthetic noise), so it is optimistic. The proxy's synthetic noise does not change the drift findings.
- The calibration window (Sep–Feb) covers autumn and winter only. Summer features may have different normal ranges, which is a limitation.
- With 6-hourly forecasts, each month has about 1,400 forecasts. Per-station monthly numbers are noisier than city-wide ones.

## Commands

```bash
make serve                         # API (or point API_URL at the Docker API)
make calibrate-drift               # learn normal drift ranges (once per champion)
make simulate API_URL=http://127.0.0.1:8000   # replay + monitor the whole year (~15 min)
make replay MONTH=2016-12 && make monitor MONTH=2016-12   # a single month
make simulate-retrain              # the same, plus automatic retraining after each month (docs/retraining.md)
```

**Outputs:**
- `reports/monitoring/<month>/summary.json` (committed);
- `data_drift_raw.html`, `data_drift_seasonal.html` and `performance.html`, the Evidently reports (about 6 MB each, regenerated rather than committed);
- the `monitoring_runs` table in `aircast.db`, which the dashboard reads.
