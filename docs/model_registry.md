# Experiment tracking and the model registry (MLflow)

## Concepts in plain language

| Term | What it is in AirCast |
|---|---|
| **Experiment** | `aircast-pm25-24h`: the folder that groups all our training runs. |
| **Run** | One `make train`. It records parameters, metrics, the model file and context files (configs, `metadata.json`). Each candidate model gets its own *nested* child run, so you can compare candidates side by side in the UI. |
| **Registered model** | `aircast-pm25`: a named slot holding numbered **versions**. |
| **Alias** | A movable label on one version: `champion`, `challenger` or `previous_champion`. **The API only ever loads `champion`.** Promotion and rollback move a label; no code changes and no redeploy are needed. |
| **Version tags** | Notes on each version: `validation_status`, `test_mae`, `eval_window`, `data_sha256`, `git_commit`, `git_dirty`, `feature_schema_hash`, `promoted_at`, `promotion_reason`, and `rollback_reason` after a rollback. |

## Lifecycle

```
make train
  └─ experiments → selection → quality gates
       ├─ FAIL → run logged (tag approved=false), NOT registered, exit code 1
       └─ PASS → run logged → registered as version N (alias: challenger)
                    └─ promotion rules (configs/registry.yaml)
                         ├─ no champion yet → promote
                         ├─ same eval window AND ≥2% lower MAE AND no recall drop
                         │   AND no station >10% worse → promote
                         └─ otherwise → stays challenger (reasons are logged)
promote: champion → N; the old champion becomes previous_champion
```

**Why "same evaluation window"?** An MAE of 30 on a calm summer and an MAE of 40 on a smoggy winter say nothing about which model is better. Metrics from different windows are never compared automatically. The retraining pipeline (step I) evaluates the champion and the candidate on the *same* recent data.

## Safety checks when a model is loaded

`registry.load_model()` refuses to load a model, with a clear error, if:

1. no version has the requested alias, so a fresh install has nothing to serve;
2. the version is not tagged `validation_status=approved`;
3. the version's `feature_schema_hash` differs from the feature list in the running code, which means the model is *stale* after a feature change and must be retrained.

**Secure model files.** MLflow 3 stores scikit-learn models with **skops** instead of pickle, and skops only rebuilds types on an explicit allow-list (`SKOPS_TRUSTED_TYPES` in `registry.py`). Tree models are on that list only because every file in our registry comes from our own pipeline. **Never register model files from an untrusted source.**

## Commands

```bash
make train                                  # train → log → register → promote (if allowed)
make models                                 # list versions, aliases, status, test MAE
make champion                               # details and tags of the current champion
make promote VERSION=3 REASON="why"         # manual promotion (approved versions only)
make rollback REASON="why"                  # champion ← previous_champion
make mlflow-ui                              # browse runs at http://127.0.0.1:5000
```

## Current state (2026-11-29)

| Version | Alias | Model | Test MAE | Skill vs. persistence | Notes |
|---|---|---|---|---|---|
| 1 | champion | HistGradientBoosting (log1p) | 37.00 | +39.9% | `git_dirty=True`: trained before the step D code was committed |

The experiment also contains one run marked **FAILED**. It was the first attempt, which crashed while saving the model because of the skops trust list. MLflow keeps failed runs on purpose, as part of the audit trail.
