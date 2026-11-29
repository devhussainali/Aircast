# CI/CD (GitHub Actions)

## Workflows

| File | Trigger | What it does |
|---|---|---|
| `.github/workflows/ci.yml` | Every push to `main`, every pull request, manual | Quality → tests → Docker → **publish** |
| `.github/workflows/data-source-check.yml` | Weekly (Monday 06:00 UTC), manual | Re-downloads the UCI dataset, verifies the pinned SHA-256 and runs full-dataset validation |
| `.github/workflows/retrain.yml` | Weekly (Monday 07:00 UTC), manual (input `as_of`) | **Retraining rehearsal** on the full real dataset: ingest → train a champion → `aircast retrain` through every gate → uploads the JSON decision report. Runners keep no registry, so this tests the pipeline; it does not replace the production champion. |
| `.github/dependabot.yml` | Weekly | Opens pull requests to bump pinned action versions; each one runs full CI |

## `ci.yml`: the release only happens if every check passes

```
quality ──┐
          ├──> docker ──> publish (push to main only)
tests ────┘
```

| Job | Steps | Fails when… |
|---|---|---|
| **quality** | `uv sync --locked`; `ruff check`; `ruff format --check`; `mypy` (strict) | lint or format errors, type errors, or `uv.lock` out of date |
| **tests** | Separate named steps: **unit**, **data validation**, **model training and evaluation**, **retraining** (triggers, gates, promote / reject / rollback), **integration** (CLI pipeline, MLflow registry lifecycle, API including the training/serving-skew test, monitoring end-to-end, dashboard). Then the coverage report. | any test fails, or coverage is **below 85%** |
| **docker** (needs quality and tests) | Build the image (with a build cache); container tests (non-root user, health check, no secrets, data or tests baked in, provenance, **fail-closed 503 without a model**); `docker compose config` | the build fails, a container test fails, or the compose file is invalid |
| **publish** (needs **all** of the above; runs **only** on a push to `main`) | Log in to GHCR with the built-in `GITHUB_TOKEN`; push `ghcr.io/<owner>/aircast:sha-<commit>` and `:latest` | — |

**How bad code is stopped.**
- `publish` declares `needs: [quality, tests, docker]`, so if any of those jobs fail, GitHub never starts it.
- Pull requests never publish.

**What the tests run on.** They use a **committed slice of the real dataset** (3 weeks × 2 stations) plus clearly labelled synthetic corruptions. The full-dataset tests skip automatically in CI, and the weekly data-source check runs them instead. CI therefore needs no network access to UCI and runs in minutes.

## Credentials and secrets

| Need | How |
|---|---|
| Push the image to GHCR | `secrets.GITHUB_TOKEN`, created automatically by GitHub for each run. The `publish` job alone is granted `packages: write`; all others get `contents: read`. |
| Anything else | **No secrets are required.** None are in the code or workflows; `.env` is git-ignored and excluded from Docker builds. |
| Future cloud deploy (not done) | Store the provider token as a repository secret (for example `RENDER_DEPLOY_HOOK`) and reference it as `${{ secrets.NAME }}` in a deploy job that `needs: publish`. |

## Verification

| Check | Result (2026-11-29) |
|---|---|
| `actionlint` 1.7.12 on all workflows | **no problems** |
| CI steps run locally, exactly as written in `ci.yml` | quality ✅. Tests: unit 48, data 18, model 13, integration 78, all passing. Coverage **93%** (gate 85%) ✅ |
| Container tests (`make test-docker`) | 6/6 ✅ |
| **Runs on GitHub** | ✅ First run on push to `main` (commit `56b9753`, [run 46263879861](https://github.com/devhussainali/Aircast/actions/runs/46263879861)): quality ✅, tests ✅, docker ✅, publish ✅. Took about 7.5 min. The image is published at `ghcr.io/devhussainali/aircast:latest`. |

### Coverage note

`src/aircast/dashboard/app.py`, the Streamlit page, is excluded from the coverage *number*:
- The page *is* tested, by `tests/dashboard` with Streamlit's AppTest, and it was checked live with screenshots.
- Streamlit runs it through `exec` in its own thread, which coverage cannot attribute to the file. It measured 0% even though the test passes.
- Its data access and charts live in `data.py` and `charts.py`, and those are measured.

## Turning it on

1. Create an empty GitHub repository.
2. `git remote add origin <url>`, then `git push -u origin main`.
3. Open the **Actions** tab. CI runs on the push. After it passes on `main`, the image appears under **Packages**.
4. Optional, to make the pipeline a hard gate: under **Settings → Branches**, protect `main` and require the `quality`, `tests` and `docker` checks.
