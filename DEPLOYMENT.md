# Deployment, recovery and twelve-factor mapping

## One-time setup

1. **Branches:** create `dev`, `staging`, `main`; protect all three, require the `test`, `lint`, `docker` checks and one review.

2. **DVC + Azure Blob:**

   EmissionLens uses DVC pipeline stages to download and prepare the dataset. The pipeline is defined in `dvc.yaml`, and `dvc.lock` records the exact dependency and output hashes.

   **Azure remote configuration:**
   - Storage account: `wut2026`
   - Container: `dvc`
   - Remote: `azure://dvc/emissionlens-data`
   - Authentication: SAS token through the `AZURE_STORAGE_SAS_TOKEN` environment variable.

   GitHub Actions stores the token as the `AZURE_SAS_TOKEN` repository secret and exposes it to DVC as `AZURE_STORAGE_SAS_TOKEN`. Never commit the token or any credentials.

   **Reproduce the dataset:**

   ```bash
   pip install -r requirements-ml.txt
   dvc pull
   ```

   **Regenerate the dataset:**

   ```bash
   dvc repro
   ```

   **Upload generated outputs to Azure:**

   ```bash
   dvc push
   ```

   Commit `dvc.yaml`, `dvc.lock`, and `.dvc/config` to Git. The raw and processed dataset contents remain in Azure Blob Storage, managed by DVC.

3. **MLflow on DagsHub:** set `MLFLOW_TRACKING_URI`, username and token as GitHub secrets and Render environment variables.

4. **Render:** create an *image-backed* web service from `docker.io/<user>/emissionlens:latest`; set the environment variables from `.env.example` (`AUTH_ENABLED=true`, `SESSION_HTTPS_ONLY=true`, `SESSION_SECRET`, `AUTH_USERS`, `API_KEY`). Copy the deploy hook URL (with `?key=...`) to `RENDER_DEPLOY_HOOK_URL`. Render provides `PORT`; the container binds to it.

5. Create users: `python scripts/hash_password.py '<password>'`, then `AUTH_USERS=admin:<hash>:admin,guest:<hash>:operator`.

## Release identity
Each deploy pushes `docker.io/<user>/emissionlens:<git-sha>` and deploys that exact tag. The workflow summary records the image tag and digest.
`GET /model-info` returns the concrete loaded model version (resolved from the `champion` alias, not "latest").

## Reproduce a release
`git checkout <sha>` -> `dvc pull` -> `python -m ml.train ...` (MLflow run stores Git SHA, dataset version and data hash) -> `docker build` -> run with the same env vars.

## Rollback and failure handling
- **Manual:** Actions -> *Rollback* -> enter an approved version. The script refuses versions without an `approved=true` tag, restores the alias, the workflow calls `/admin/reload`, then verifies readiness, a real prediction and the loaded version.
- **Automatic:** if post-promotion verification fails in *train.yml*, the previous champion alias is restored, the service is refreshed and re-verified, and an `incident` issue is opened.
- **Safe load:** if a reload fails (missing alias, artifact error, failed prediction check) the service keeps serving the last good model; `/ready` reports the problem.
- Deploy, CT and rollback share the `emissionlens-release` concurrency group so they never run at the same time.

## Alert runbook
| Alert | First checks | Action |
|---|---|---|
| API down (1 min) | `/health`, Render logs, `docker compose ps` | restart service; if bad release, run *Rollback* workflow |
| High error rate (>5% 5xx, 2 min) | logs filtered by `request_id`, `model_version` | check model/registry access; roll back; 4xx are input errors, not this alert |
| Feature drift (>=0.20, 2 min) | Grafana drift panel, `/admin` per-feature scores, labelled RMSE by version | drift is not proof of degradation: investigate, retrain via CT if labels confirm; never auto-promote |

## Staging failure demo
Set `ENABLE_FAULT_INJECTION=true` on **staging only**, then send `X-Inject-Fault: 1` to `/predict` to trigger the 5xx alert. Stop/restart the staging API for the down alert. Replay a shifted batch for drift.
Grafana + SMTP: Render free hosting blocks SMTP ports, so run Grafana locally (`docker compose`) or use a permitted notification service.

## Twelve-factor mapping
| Factor | How it is met |
|---|---|
| 1 Codebase | One GitHub repo; many deploys (local, staging, Render) from the same code. |
| 2 Dependencies | Pinned `requirements*.txt`; Docker image installs only runtime deps. |
| 3 Config | Env vars only (`.env.example`); secrets in GitHub/Render, never in the repo. |
| 4 Backing services | MLflow registry (DagsHub) and Azure Blob (DVC) are attached via URLs/credentials; swappable. |
| 5 Build, release, run | CI builds the image, deploy tags it by SHA and releases it, Render runs it. |
| 6 Processes | App is stateless; model fetched at start; history/rate-limit state is in-memory only (limited relevance: lost on restart, use a database/Redis to persist). |
| 7 Port binding | Uvicorn binds to `$PORT`. |
| 8 Concurrency | Scale by running more container instances; (in-memory limiter/drift window are per instance - limited relevance for a single-instance demo). |
| 9 Disposability | Fast start, `/ready` gating, graceful uvicorn shutdown, safe fallback on failed model load. |
| 10 Dev/prod parity | Same image locally (compose), in CI smoke tests and in production; offline `LOCAL_MODEL_DIR` mode for tests. |
| 11 Logs | Structlog JSON to stdout; platform collects them; local Docker logs rotate 3 x 10 MB. |
| 12 Admin processes | One-off commands run from the same repo: `ml.prepare_data`, `ml.train`, `ml.promote`, `scripts.rollback`, `/admin/reload`. |
