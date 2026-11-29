# Data versioning and reproducibility (DVC + git + MLflow)

## Who versions what

| What | Versioned by | Where it is stored |
|---|---|---|
| Code, configs, `dvc.yaml`, `dvc.lock`, small reports | **git** | GitHub |
| Source dataset (the UCI zip) | **DVC** (`dvc add`) | DVC cache and the DVC remote (`~/aircast-dvc-store`). Git only holds the small `.dvc` pointer with its MD5 hash. |
| Pipeline outputs (raw CSVs, `clean.parquet`) | **DVC** (stage outputs) | DVC cache and remote. Their hashes are in `dvc.lock`. |
| Models, run parameters and metrics | **MLflow** | `mlflow.db` and `mlartifacts/`. Each version is tagged with `git_commit`, `git_dirty` and `data_sha256`. |
| Python packages | **uv** (`uv.lock`) | git |

Each tool handles what it is good at:
- Git is bad at large binary files, so DVC handles the data.
- DVC does not track models served by an API, so MLflow's registry handles those.
- MLflow does not know which commit produced the data, so the version tags link everything together.

## The pipeline

```
data/raw/beijing_multi_site_air_quality.zip.dvc
                 │
              ingest ───────────┐
                 │              │
             preprocess      validate
                 │
               train  →  MLflow run → registry (promotion rules)
```

`dvc repro` checks the hashes of every input of every stage: code files, data files and the specific config keys listed under `params`. It reruns **only** the stages whose inputs changed, plus everything downstream of them. For example:

| You change… | Stages that rerun |
|---|---|
| `configs/model.yaml` (e.g. a search space) | `train` only |
| `src/aircast/data/preprocess.py` | `preprocess` → `train` |
| `configs/data.yaml: split` | `train` only (`split` is the only data key `train` declares) |
| Nothing | none ("Data and pipelines are up to date") |

## How to reproduce an earlier experiment

Suppose MLflow model version 1 looks interesting. Its tags record everything needed to rebuild it:

```bash
make champion            # or: uv run aircast models info --alias champion
#   "git_commit":  "<sha>",
#   "git_dirty":   "False",      ← must be False for an exact rebuild
#   "data_sha256": "b04da438…"
```

1. **Get the exact code and configs:** `git checkout <sha>`.
2. **Get the exact data:** `dvc pull`, which downloads the data matching that commit's `dvc.lock` from the DVC remote. If you already have it locally, use `dvc checkout`.
3. **Get the exact packages:** `uv sync --all-extras`, which installs exactly what `uv.lock` pins.
4. **Rebuild:** `make repro`. Everything is deterministic: fixed seeds, time-based splits and no shuffling. The new run's metrics should match the original's to within floating-point noise (we measured differences of about 1e-13 between repeated Random Forest fits).
5. **Compare:** `dvc metrics diff <sha>` shows the metric changes between commits, and the MLflow UI (`make mlflow-ui`) compares runs side by side.

If `git_dirty` is `True`, the model was trained on uncommitted code. The commit is then only an approximation, which is why the tag exists.

## Evidence (2026-11-29)

1. **Full pipeline run:** `make repro` from a clean commit (`bce9c52`) ran all four stages, wrote `dvc.lock` and trained a model that MLflow registered as **version 2**.
2. **Exact reproduction:** version 2 has test MAE **37.0024** and skill **0.3995**. Both are identical to version 1, which was trained earlier and separately with `make train`.
3. **Promotion rules held:** version 2 was *not* auto-promoted ("MAE 37.00 not better than required 36.26"). An identical model is not an improvement.
4. **Manual promotion with an audit reason:** version 2 has the same metrics but `git_dirty=False`, so it was promoted manually. Version 1 became `previous_champion`, so a rollback target exists.
5. **No-op check:** a second `make repro` skipped every stage ("Data and pipelines are up to date.") in 0.5 seconds.
6. **Remote backup:** `dvc push` sent 15 files (the zip, 12 CSVs, the parquet file and the directory manifest) to `~/aircast-dvc-store`.

| Version | Alias | git_commit | git_dirty | Test MAE |
|---|---|---|---|---|
| 1 | previous_champion | f8cbbd4 | True | 37.0024 |
| 2 | **champion** | bce9c52 | **False** | 37.0024 |
