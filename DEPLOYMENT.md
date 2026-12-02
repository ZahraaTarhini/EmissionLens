# Deployment, Recovery and Twelve-Factor Mapping

This document describes the deployment architecture, required configuration, dataset retrieval, release process, rollback procedure and monitoring guidance for EmissionLens.

## 1. Project infrastructure

The project uses:

- GitHub Actions for CI/CD and continuous training.
- Docker Hub for container image storage.
- Render for application deployment.
- Azure Blob Storage for DVC-managed datasets.
- DagsHub and MLflow for experiment tracking and model registry.
- Prometheus and Grafana for monitoring.

## 2. Branch and CI configuration

The development flow is:

```text
feature branch → dev → staging → main
```

The repository protects `dev`, `staging` and `main` through pull-request and status-check rules.

The CI workflow runs:

1. Automated tests using pytest.
2. Code quality checks using Ruff.
3. Security checks using Bandit.
4. Docker image build.
5. Container startup and HTTP smoke tests using a synthetic test model.

The project does not require a specific number of review approvals as part of this documented workflow.

## 3. DVC and Azure Blob Storage

### Remote configuration

The DVC remote is configured in `.dvc/config`:

```ini
[core]
    remote = azure

['remote "azure"']
    url = azure://dvc/emissionlens-data
    account_name = wut2026
```

The remote uses:

- Storage account: `wut2026`
- Container: `dvc`
- Remote path: `emissionlens-data`
- Authentication environment variable: `AZURE_STORAGE_SAS_TOKEN`

The Azure SAS token is not stored in the repository.

GitHub Actions receives the token from the `AZURE_SAS_TOKEN` repository secret and maps it to `AZURE_STORAGE_SAS_TOKEN`.

### Teammate dataset retrieval

Clone the repository and enter its directory:

```bash
git clone https://github.com/ZahraaTarhini/EmissionLens.git
cd EmissionLens
```

Install the ML and DVC dependencies:

```bash
python -m pip install -r requirements-ml.txt
```

Obtain an authorized SAS token from the project team or instructor.

On Windows PowerShell, set the token in the current session:

```powershell
$env:AZURE_STORAGE_SAS_TOKEN = "<YOUR_SAS_TOKEN>"
```

On Linux or macOS:

```bash
export AZURE_STORAGE_SAS_TOKEN="<YOUR_SAS_TOKEN>"
```

Download the DVC-managed data:

```bash
dvc pull
```

Check the local workspace:

```bash
dvc status
```

Optionally compare the local data with the remote:

```bash
dvc status -c
```

The remote is already configured. Teammates do not need to add another remote.

Never commit the SAS token or share it in screenshots, messages, source files or Git history.

### Reproducing and uploading data

To reproduce the pipeline:

```bash
dvc repro
```

To upload updated DVC outputs, authorized maintainers can run:

```bash
dvc push
```

Commit the DVC metadata files, such as `dvc.yaml` and `dvc.lock`, through the repository's normal feature-branch and pull-request process. Dataset contents remain in Azure Blob Storage.

## 4. MLflow and DagsHub

Training and model promotion use MLflow tracking and the DagsHub model registry.

Configure the following environment variables using credentials supplied to authorized team members:

```text
MLFLOW_TRACKING_URI
MLFLOW_TRACKING_USERNAME
MLFLOW_TRACKING_PASSWORD
```

The project model name is configured by the application and registry code. The active production model is identified through the `champion` alias.

### Train a candidate

Choose a dataset version:

```bash
python -m ml.train --dataset-version v1
```

or:

```bash
python -m ml.train --dataset-version v2
```

Training registers a candidate model and writes its version to `artifacts/candidate.json`.

### Evaluate and promote a candidate

```bash
python -m ml.promote --candidate-version <CANDIDATE_VERSION>
```

The promotion process evaluates the candidate and the current champion on the same locked 2015 evaluation dataset. Frozen promotion gates determine whether the candidate can replace the champion.

A rejected candidate leaves the current champion unchanged.

## 5. Docker Hub

The published image repository is:

https://hub.docker.com/r/zahraatar/emissionlen

The deployment workflow builds and pushes:

```text
zahraatar/emissionlen:<FULL_GIT_COMMIT_SHA>
zahraatar/emissionlen:latest
```

Pull the latest image:

```bash
docker pull zahraatar/emissionlen:latest
```

Pull a particular release:

```bash
docker pull zahraatar/emissionlen:<FULL_GIT_COMMIT_SHA>
```

For authorized teammates who need to retrieve a specific image, coordinate the release tag and any required registry access with the deployment team.

## 6. Render deployment

The `deploy.yml` workflow runs when changes are pushed to `main`.

It:

1. Runs the CI workflow.
2. Builds the Docker image.
3. Pushes the image to Docker Hub with the full Git SHA and `latest` tags.
4. Calls the Render deploy hook with the exact SHA-tagged image.
5. Waits for readiness and verifies a real prediction and the expected model version.
6. Records the image tag and digest in the workflow summary.

The deployment workflow uses these GitHub Actions secrets:

- `DOCKERHUB_USERNAME`
- `DOCKERHUB_TOKEN`
- `RENDER_DEPLOY_HOOK_URL`
- `APP_URL`
- `API_KEY`
- `MLFLOW_TRACKING_URI`
- `MLFLOW_TRACKING_USERNAME`
- `MLFLOW_TRACKING_PASSWORD`

Render environment variables must be configured using the project's `.env.example` as the reference. These include model registry configuration, authentication settings and API automation credentials.

Important application configuration includes:

```text
LOG_LEVEL
MLFLOW_TRACKING_URI
MLFLOW_TRACKING_USERNAME
MLFLOW_TRACKING_PASSWORD
MODEL_NAME
MODEL_ALIAS
LOCAL_MODEL_DIR
AUTH_ENABLED
SESSION_SECRET
SESSION_HTTPS_ONLY
AUTH_USERS
API_KEY
METRICS_TOKEN
ENABLE_FAULT_INJECTION
```

The `.env.example` file also documents optional Grafana and email notification settings.

Do not commit real credentials or deployment secrets.

The public production URL will be documented after the deployment team confirms and verifies it.

## 7. User authentication

The application supports password hashes for user configuration.

Generate a bcrypt password hash locally:

```bash
python scripts/hash_password.py '<PASSWORD>'
```

The `AUTH_USERS` setting uses the following format:

```text
username:bcrypt_hash:role,...
```

For example, a locally configured administrator and operator would follow this structure:

```text
AUTH_USERS=admin:<BCRYPT_HASH>:admin,operator:<BCRYPT_HASH>:operator
```

Use actual authorized accounts and secure passwords. Do not publish passwords or hashes in documentation or Git.

## 8. Release identity and verification

Each deployment publishes an image tagged with the full Git commit SHA.

The deployment workflow records the image tag and digest in its workflow summary.

The application exposes:

- `/health` for basic health checks.
- `/ready` for readiness checks.
- `/model-info` for information about the loaded model.
- `/predict` for predictions.
- `/metrics` for monitoring metrics.

The model information endpoint reports the concrete loaded model version rather than relying only on a mutable alias.

## 9. Rollback and failure handling

### Manual model rollback

The `rollback.yml` workflow can be started manually from GitHub Actions.

It accepts:

- The previously approved model version.
- A reason for the rollback.

The rollback script checks that the requested model version was approved, restores the model alias and refreshes the application. The workflow then verifies readiness and the expected model version.

### Automatic rollback after failed promotion verification

The continuous training workflow verifies the application after a successful promotion.

If verification fails after promotion, it attempts to restore the previous champion version and verify the restored version. Failed runs can also create an incident issue.

### Safe model loading

The application includes readiness and model-loading checks. A failed model reload should not be treated as a successful release. Check `/ready` and the application logs before considering the deployment healthy.

## 10. Monitoring and alert runbook

The local monitoring stack uses Docker Compose, Prometheus and Grafana.

Start the stack:

```bash
docker compose up --build
```

Local service addresses:

| Service | Address |
|---|---|
| API | http://localhost:8000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

| Alert | First checks | Recommended action |
|---|---|---|
| API unavailable | `/health`, `/ready`, Render logs, `docker compose ps` | Investigate the service and recent release; roll back if a release caused the failure |
| High 5xx error rate | Application logs, request IDs and model version | Investigate API and registry access; distinguish server errors from invalid client inputs |
| Feature drift | Grafana drift panels and per-feature monitoring | Investigate the affected features and obtain labelled data before deciding to retrain |

Drift is an investigation signal, not proof of model degradation. A model must pass the project's evaluation and promotion gates before becoming the champion.

### Staging fault-injection demonstration

Fault injection is intended for staging demonstrations only.

The project supports the `ENABLE_FAULT_INJECTION` setting and the `X-Inject-Fault: 1` request header for demonstrating an API error.

Never enable fault injection in production.

For drift demonstrations, replay normal and shifted data using the replay script documented in the main README.

Render free hosting may restrict SMTP connectivity. The monitoring stack can be run locally or configured with a permitted notification service.

## 11. Twelve-factor mapping

| Factor | Project implementation |
|---|---|
| 1. Codebase | One GitHub repository with feature, dev, staging and main branches |
| 2. Dependencies | Python requirements files and Docker image |
| 3. Config | Environment variables and `.env.example`; secrets are managed outside Git |
| 4. Backing services | Azure Blob Storage for DVC and DagsHub MLflow tracking and registry |
| 5. Build, release, run | GitHub Actions builds and tags Docker images, then deploys the release |
| 6. Processes | FastAPI application runs as a containerized service |
| 7. Port binding | The application exposes its configured HTTP service port |
| 8. Concurrency | Container-based execution; in-memory monitoring state is instance-local |
| 9. Disposability | Health and readiness checks support deployment verification |
| 10. Dev/prod parity | Docker is used for local execution, CI smoke tests and deployment |
| 11. Logs | Application logs are written to standard output for collection by the runtime |
| 12. Admin processes | Training, promotion, rollback and verification are performed using project scripts and workflows |

## 12. Security reminders

- Never commit `.env`, passwords, API keys, SAS tokens or DagsHub tokens.
- Use GitHub repository secrets for CI/CD credentials.
- Use authorized credentials when retrieving Azure DVC data.
- Do not enable fault injection in production.
- Use commit-specific Docker image tags when identifying a release.
- Verify application readiness and model version after deployment.
