# EmissionLens AI

EmissionLens is an academic MLOps project for estimating industrial gas-turbine carbon monoxide (CO) emissions using machine learning. It uses the UCI Gas Turbine CO and NOx Emission dataset (dataset 551, CC BY 4.0).

The project demonstrates data versioning, model training and evaluation, continuous training, model promotion and rollback, containerization, CI/CD, and monitoring.

**Project status:** Academic proof of concept. It is not a certified emissions measurement, environmental compliance, or safety system.

**Docker Hub:** https://hub.docker.com/r/zahraatar/emissionlen

**Production URL:** Pending confirmation by the deployment team.

## Sample inputs (illustrative)

| Preset | AT | AP | AH | AFDP | GTEP | TIT | TAT | TEY | CDP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Typical | 6.86 | 1007.9 | 96.8 | 3.5 | 19.66 | 1059.2 | 550.0 | 114.7 | 10.6 |
| High load | 15.0 | 1010.0 | 70.0 | 4.5 | 25.0 | 1090.0 | 535.0 | 135.0 | 13.0 |
| Low load | 20.0 | 1005.0 | 60.0 | 3.0 | 18.0 | 1045.0 | 548.0 | 105.0 | 10.0 |

## Project structure

```text
app/                  FastAPI service, UI, prediction, health, auth and admin
common/               Shared configuration, data contract and monitoring profile
ml/                   Data preparation, validation, training and promotion
scripts/              Dataset download, deployment verification, rollback and utilities
tests/                Automated tests
monitoring/           Prometheus and Grafana configuration
.github/workflows/    CI, staging, deployment, continuous training and rollback
data/                 DVC-managed raw and processed datasets
```

## Local quick start

Create and activate a Python virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate it with:

```powershell
.venv\Scripts\Activate.ps1
```

Install development dependencies and run the tests:

```bash
python -m pip install -r requirements-dev.txt
pytest -q
```

To start the API using a synthetic test model:

```bash
python -m ml.synthetic --out testmodel
```

Set the local model directory and start the application:

```bash
export LOCAL_MODEL_DIR=testmodel
uvicorn app.main:app --reload
```

On Windows PowerShell:

```powershell
$env:LOCAL_MODEL_DIR = "testmodel"
uvicorn app.main:app --reload
```

The API runs locally at `http://localhost:8000`.

## Dataset versioning and Azure DVC storage

EmissionLens uses DVC to version its datasets. Dataset files are stored in Azure Blob Storage rather than committed directly to Git.

The DVC pipeline is defined in `dvc.yaml`, and `dvc.lock` records the dependencies and output hashes.

The configured remote is:

- Storage account: `wut2026`
- Container: `dvc`
- DVC remote: `azure://dvc/emissionlens-data`
- Authentication: SAS token supplied through `AZURE_STORAGE_SAS_TOKEN`

GitHub Actions uses the repository secret `AZURE_SAS_TOKEN` and exposes it to DVC as `AZURE_STORAGE_SAS_TOKEN`. Never commit or publish the token.

### Teammate setup: retrieve the datasets

After cloning the repository, install the ML and DVC dependencies:

```bash
python -m pip install -r requirements-ml.txt
```

The Azure remote is already configured in `.dvc/config`. Each teammate must obtain an authorized SAS token from the project team or instructor.

In Windows PowerShell, set the token for the current terminal session:

```powershell
$env:AZURE_STORAGE_SAS_TOKEN = "<YOUR_SAS_TOKEN>"
```

On Linux or macOS:

```bash
export AZURE_STORAGE_SAS_TOKEN="<YOUR_SAS_TOKEN>"
```

Retrieve the DVC-managed data:

```bash
dvc pull
```

Check the local DVC status:

```bash
dvc status
```

For a cloud comparison, use:

```bash
dvc status -c
```

The SAS token is a credential. Do not put it in source code, `.dvc/config`, `.env.example`, Git commits, screenshots, or shared documentation.

### Dataset versions

| Snapshot | Years | Purpose |
|---|---|---|
| v1 | 2011–2012 | Initial training baseline |
| v2 | 2011–2014 | Expanded training dataset |
| eval_2015 | 2015 | Held-out evaluation dataset |

To reproduce the preparation pipeline:

```bash
dvc repro
```

To upload generated DVC outputs to Azure, for authorized maintainers:

```bash
dvc push
```

## Model training and promotion

Configure the MLflow tracking environment using the DagsHub credentials provided to authorized project members:

```bash
export MLFLOW_TRACKING_URI="https://dagshub.com/<user>/<repo>.mlflow"
export MLFLOW_TRACKING_USERNAME="<DAGSHUB_USERNAME>"
export MLFLOW_TRACKING_PASSWORD="<DAGSHUB_TOKEN>"
```

On Windows PowerShell:

```powershell
$env:MLFLOW_TRACKING_URI = "https://dagshub.com/<user>/<repo>.mlflow"
$env:MLFLOW_TRACKING_USERNAME = "<DAGSHUB_USERNAME>"
$env:MLFLOW_TRACKING_PASSWORD = "<DAGSHUB_TOKEN>"
```

Train a candidate model:

```bash
python -m ml.train --dataset-version v1
```

The training command writes the candidate version to `artifacts/candidate.json` and exposes it to the workflow.

Promotion evaluates the candidate against the current champion using the locked 2015 evaluation data and the project's frozen gates:

```bash
python -m ml.promote --candidate-version <CANDIDATE_VERSION>
```

A rejected candidate does not replace the champion model.

## Monitoring stack

Create a local environment file:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Configure the required local values in `.env`. Do not commit `.env` or place real credentials in it.

Start the monitoring stack:

```bash
docker compose up --build
```

Services:

| Service | Local address |
|---|---|
| API | http://localhost:8000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

Replay normal and shifted data to exercise monitoring:

```bash
python scripts/replay.py --csv data/processed/v2.csv --year 2014 --n 600
python scripts/replay.py --csv data/processed/v2.csv --year 2014 --n 600 --shift AT=+12 TIT=-25
```

## Docker image

The project's Docker images are published to:

https://hub.docker.com/r/zahraatar/emissionlen

The deployment workflow publishes two tags:

- `latest`
- The full Git commit SHA associated with the release.

Pull the latest image:

```bash
docker pull zahraatar/emissionlen:latest
```

Pull a specific release using its full commit SHA:

```bash
docker pull zahraatar/emissionlen:<COMMIT_SHA>
```

For authorized project teammates who need to retrieve the image, coordinate access and the intended release tag with the deployment team.

## Branch flow and CI/CD

The project uses the following development flow:

```text
feature branch → dev → staging → main
```

Changes are submitted through pull requests. Required CI checks run before merging.

| Trigger | Workflow | Purpose |
|---|---|---|
| Pull request to dev, staging or main | `ci.yml` | Tests, linting, security checks and Docker smoke test |
| Push to staging | `staging.yml` | Release-candidate validation |
| Push to main | `deploy.yml` | Build and publish Docker image, deploy to Render and verify release |
| Manual workflow dispatch | `train.yml` | DVC pull, validation, training, promotion decision and verification |
| Manual workflow dispatch | `rollback.yml` | Restore a previously approved model version and verify it |

## GitHub Actions secrets

The workflows use repository secrets for credentials and deployment configuration. Depending on the workflow, these include:

- `DOCKERHUB_USERNAME`
- `DOCKERHUB_TOKEN`
- `RENDER_DEPLOY_HOOK_URL`
- `APP_URL`
- `API_KEY`
- `MLFLOW_TRACKING_URI`
- `MLFLOW_TRACKING_USERNAME`
- `MLFLOW_TRACKING_PASSWORD`
- `AZURE_SAS_TOKEN`

Secrets must be configured in GitHub repository settings and must never be committed to the repository.

See [DEPLOYMENT.md](DEPLOYMENT.md) for deployment, recovery and operational instructions, and [ml/README_data.md](ml/README_data.md) for dataset documentation.
