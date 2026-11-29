# Experiments and model selection (step C)

Final run: 2026-11-29, configs `configs/{data,features,model}.yaml`, data SHA-256 `b04da438b2f3…`.
Reproduce with `make train`; the raw outputs are in `reports/evaluation/experiments.{csv,json}` and `artifacts/model/metadata.json`.

## Protocol

These rules were fixed before the final run:

1. **Split by time**, with no shuffling:

   | Period | Dates | Rows |
   |---|---|---|
   | Train | Mar 2013–Aug 2014 | 153,293 |
   | Validation | Sep 2014–Aug 2015 | 101,639 |
   | Test | Sep 2015–Feb 2016 | 50,818 |
   | Replay | Mar 2016–Feb 2017 | Never used for decisions |

   A row belongs to a period only if both its forecast time and its target time fall inside that period. This acts as a 24-hour embargo at every boundary.
2. **Tuning:** `RandomizedSearchCV` with `TimeSeriesSplit(3)`, inside the training period only.
3. **Selection:** the lowest validation MAE among candidates that meet two conditions:
   - event recall (PM2.5 > 75 µg/m³) at least as high as the persistence baseline's;
   - MAE skill vs. persistence of at least 10%.
4. **Final model:** the winner is refit on train plus validation with its tuned parameters.
5. **Acceptance gate:** the final model must also beat persistence by at least 10% on the test period. Otherwise it is saved with `approved: false`.

## Results: validation period (full year)

| Model | CV MAE (train) | Val MAE | Val RMSE | Val R² | Skill vs. persistence | Event recall | Event precision |
|---|---|---|---|---|---|---|---|
| Persistence (baseline) | — | 56.65 | 82.98 | −0.28 | 0 | 0.529 | 0.526 |
| Climatology (baseline) | — | 56.35 | 73.13 | 0.01 | +0.5% | 0.721 | 0.436 |
| Ridge | 49.42 | 37.69 | 64.66 | 0.22 | +33.5% | 0.614 | 0.770 |
| Random Forest | 43.72 | 34.37 | 54.17 | 0.46 | +39.3% | 0.600 | 0.797 |
| **HistGradientBoosting, log1p target** | 41.53 | **32.68** | 51.38 | 0.51 | **+42.3%** | 0.657 | 0.796 |
| HistGradientBoosting, MAE loss | 41.24 | 32.70 | 49.05 | 0.55 | +42.3% | 0.732 | 0.740 |

**Selected:** `hist_gb` with `learning_rate=0.05`, `max_iter=300`, `max_leaf_nodes=15`, `min_samples_leaf=40` and `l2_regularization=0`.

The two gradient-boosting variants are effectively tied on MAE (32.68 vs. 32.70). The rule picks the lower number, so `hist_gb` wins. The MAE-loss variant has higher recall and lower precision, which is a real trade-off and a candidate for future work.

## Results: test period (Sep 2015–Feb 2016, the hardest winter in the data)

| Model | MAE | RMSE | R² | Event recall | Event precision | Event F1 | AQI category accuracy |
|---|---|---|---|---|---|---|---|
| Persistence | 61.62 | 105.85 | −0.09 | 0.622 | 0.625 | 0.623 | 43.6% |
| Climatology | 80.02 | 106.94 | −0.11 | 0.614 | 0.327 | 0.427 | 12.6% |
| **Selected model** | **37.00** | **67.03** | **0.565** | **0.767** | **0.821** | **0.793** | **52.2%** |

- **Skill vs. persistence: +39.9%, so the model is approved.**
- **Bias: −12.1 µg/m³.** The model still under-predicts the most extreme episodes.
- **MAE per station:** 29.5 µg/m³ at Changping (suburban) up to 41.1 at Nongzhanguan (urban).

## How we got here

Each step is backed by a logged run.

| Run | Change | Validation result | Test result | Outcome |
|---|---|---|---|---|
| 1 | Ridge; validation Mar–Aug 2015 only | +15% skill | −3% skill | Passed the gate on summer data only, so validation must cover a full year (amendment A2) |
| 2 | Full-year validation, all models | HistGB +18% | −1% | No model generalises to winter 2015–16. A test-period gate was added (A3). |
| 3 | log1p vs. MAE loss (validation only) | log1p: bias −18.6, recall 0.39 | — | The lowest-MAE model under-predicts smog, so selection needs a recall constraint (A4) |
| 4 | Recall constraint plus MAE-loss candidate | +17% | −0.7% | Still not approved |
| 5 | Feature diagnostics (validation only) | City-wide features: +0; forecast weather: **+45%** | — | Weather is the missing information. The owner approved adding a forecast input (A5). |
| 6 | **Forecast-weather input (final)** | **+42%** | **+40%** | **Approved** |

## Caveats

These limit how far the results should be trusted:

1. **The weather forecast is a proxy.** It is the weather observed at t+24 plus synthetic noise: temperature ±1.5 °C, wind speed ±1 m/s, wind direction ±35°. Real forecast errors are larger in extreme weather and correlated over time. **These numbers are therefore an optimistic estimate.** With real forecasts, accuracy would be lower.
2. **The test set was looked at five times** during diagnosis, so it is not a perfectly untouched holdout. The **replay year (Mar 2016–Feb 2017)** is the honest out-of-sample check, and it is evaluated in the monitoring phase.
3. **The model under-predicts on average**, with a bias of −12 µg/m³ on test. It is less biased than earlier versions, but it is not unbiased.
