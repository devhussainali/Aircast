# Retraining (step I)

**Triggers** decide *when to try* retraining. **Gates** decide *whether the result may serve*. A trigger firing never promotes anything by itself.

```
monitoring_runs + ground_truth + retraining history
        │
        ▼
  triggers ── none fired ──> nothing happens
        │ performance / drift+evidence / schedule / manual
        ▼
  gate 1: DATA        new raw data since the champion's cutoff passes validation ── fail ─> REJECTED
        ▼
  candidate           champion's model family + tuned params, refit on an expanding window
        ▼
  score candidate, champion and persistence on the SAME held-out recent window
        ▼
  gate 2: ABSOLUTE    ≥10% skill vs persistence, finite, non-negative, recall kept
        │                         ── fail ─> REJECTED (run logged in MLflow, NOT registered)
        ▼
  register as version N (alias challenger)
        ▼
  gate 4: SERVING     reload through the API code path; golden predictions identical
        │                         ── fail ─> REJECTED (version tagged validation_status=rejected)
        ▼
  gate 3: RELATIVE    ≥2% lower MAE than champion, no event-recall drop, no station >10% worse
        ├── fail ─> KEPT_CHAMPION (N stays challenger; the champion keeps serving)
        └── pass ─> PROMOTED (champion → N; the old champion becomes previous_champion)

  every attempt → MLflow run (tag retraining=true) + reports/retraining/*.json
                  + retraining_events table (dashboard "Retraining" tab)
```

## Triggers (`configs/monitoring.yaml` → `retraining.triggers`)

| Trigger | Fires when | Why |
|---|---|---|
| **performance** | The latest monitoring verdict *for the current champion* is `DEGRADED_WITH_DRIFT` or `DEGRADED_NO_DRIFT` | Real degradation, measured on labels against persistence on the same rows |
| **drift + evidence** | The latest verdict is a calibrated drift alert (`DRIFT_ONLY` or `DEGRADED_WITH_DRIFT`) **and** at least 14 new labelled days exist | Gives a candidate something new to learn from. Whether it helps is up to the gates. |
| **schedule** | At least 90 days of data time since the champion's data cutoff or the last attempt, whichever is later | Freshness |
| **manual** | `--force` | Operator decision |

**Design notes:**
- **Data time, not wall-clock time.** "Now" is the newest measured PM2.5 (or `--as-of`), because the replay sends a month in minutes. In live use the two are the same.
- **Verdicts of a replaced model are ignored.** A degraded month for v2 says nothing about v7.
- **Attempts recorded at a later data time are ignored.** Replaying an earlier month therefore behaves exactly as it did the first time.

### Amendment A6: the performance trigger

The proposal's rule was "rolling 30-day MAE more than 20% worse than the champion's validation MAE". The replay year shows why that rule is wrong for this problem. Raw MAE follows the season:

- August 2016: MAE 17.5, +40% skill
- December 2016: MAE 63.6, +38% skill

Both months were healthy, yet the raw-MAE rule would have fired every winter. The trigger therefore uses the monitoring verdict, which compares skill against persistence on the same rows. The bar is the same 10% as the training gate. This change was made before any retraining result existed.

## The evaluation protocol

- `as_of` is the newest labelled hour. Only labels with `target_time <= as_of` are used. `clean.parquet` holds the whole dataset, but nothing after `as_of` is read.
- The **evaluation window** is the last 30 days before `as_of` (`retraining.eval_days`).
  - Neither model trained on it.
  - Candidate, champion and persistence are all scored on exactly the same rows.
- The candidate trains on an **expanding window**, from 2013-03-01 up to the evaluation window, with the same 24 h embargo as the original split.
- The candidate is a **refresh**: the champion's model family and tuned hyperparameters, refit on more data. Searching for new models stays `make train`'s job.
- **What is gated is what is deployed.** The candidate is not refit on the evaluation window after passing, because that model would never have been checked.

## Results on the replay year (2026-11-29, real data)

The rule-driven decisions for each month of the replay year (`aircast retrain --as-of <month>`) used the monitoring history from step H:

| As of | Trigger | Eval window | Candidate MAE | Champion v2 MAE | Persistence MAE | Decision | Deciding rule |
|---|---|---|---|---|---|---|---|
| 2016-03 … 04 | — | — | — | — | — | nothing fired | HEALTHY, schedule not due |
| **2016-05** | schedule (92 days) | 05-02 → 05-31 | 22.72 | 22.50 | 36.89 | **kept v2** (v3 challenger) | MAE not ≥2% better |
| 2016-06 … 07 | — | — | — | — | — | nothing fired | |
| **2016-08** | schedule | 08-02 → 08-31 | 17.36 | 17.48 | 29.33 | **kept v2** (v4) | <2% better; recall 0.68 → 0.60 |
| 2016-09 … 10 | — | — | — | — | — | nothing fired | |
| **2016-11** | schedule | 11-01 → 11-30 | 35.27 | 34.84 | 71.07 | **kept v2** (v5) | worse |
| 2016-12 … 2017-01 | — | — | — | — | — | nothing fired | |
| **2017-02** | schedule | 01-30 → 02-28 | 32.55 | 33.63 | 69.16 | **kept v2** (v6) | 3.2% better, but recall 0.70 → 0.65 |

All four candidates passed the data, absolute (+38% to +53% skill) and serving gates. None was promoted. This matches the monitoring finding that there was **no concept drift**: up to 12 more months of data did not make a better model. The February case is the gates working as intended. A candidate with lower MAE that misses more smog episodes does not replace an early-warning model.

**Run time:** each attempt takes about 20 s on an M-series Mac: 323k training rows and a 14 s fit.

**Data gate on real data.** Data since the champion's cutoff passed validation at every attempt. Single months on their own would have failed: July 2016 had 6% missing O₃, and September 2016 had 5–10% missing SO₂, NO₂ and O₃. The gate therefore validates *everything since the cutoff*, not just the latest month.

## Commands

```bash
make retrain-check                    # which triggers would fire now (newest labels in the DB)
make retrain-check AS_OF=2016-05      # ... at a given data time
make retrain                          # retrain only if a trigger fires
make retrain-force AS_OF=2016-05      # retrain regardless (trigger "manual")
make simulate-retrain                 # replay + monitor + automatic retraining, month by month
make rollback REASON="why"            # champion ← previous_champion (also recorded as an event)
make docker-retrain AS_OF=2016-05 FORCE=1   # the same pipeline inside Docker
```

After a promotion, the API switches to the new champion by itself within `AIRCAST_MODEL_REFRESH_SECONDS`. If `AIRCAST_ADMIN_TOKEN` is set, `make retrain` also calls `POST /admin/reload` so the switch happens immediately.

## Tests (`tests/retraining`, 24 tests, run in CI)

| Requirement from the plan | Test |
|---|---|
| A better candidate is promoted | `test_better_candidate_is_promoted_then_rolled_back` |
| A worse one is not | `test_worse_candidate_is_registered_but_not_promoted` (relative gate), `test_candidate_failing_absolute_gate_is_never_registered` |
| Rollback restores the previous model | same first test: champion back to v1, event `rolled_back` recorded |
| Bad data never trains a model | `test_corrupt_new_data_stops_retraining` (SYNTHETIC broken temperature sensor) |
| Errors are visible, not silent | `test_errors_are_recorded_as_failed` |
| Trigger and gate logic | `test_triggers_and_gates.py` (17 cases) |

The pipeline tests run on the committed real 3-week sample. Three weeks of data cannot reliably separate two decent models. To make "better" and "worse" hold *by construction*, one model learns from labels inflated ×3. This is a clearly marked **synthetic** corruption, and evaluation always uses the real measured labels.

## CI

`.github/workflows/retrain.yml` is a weekly and manual **rehearsal** on the full real dataset. It ingests, trains a champion, then runs `aircast retrain` through all the gates and uploads the JSON report.

GitHub runners keep no registry or database between runs, so the rehearsal checks that the pipeline still works with the current code. It cannot replace the production champion. Production retraining runs where the registry lives: `make retrain`, `make docker-retrain`, or a cron job calling them.
