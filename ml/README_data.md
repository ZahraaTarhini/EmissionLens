# Data Documentation

## 1. Dataset source

- **Source:** UCI Machine Learning Repository, [Gas Turbine CO and NOx Emission Data Set](https://doi.org/10.24432/C5WC95), dataset 551.
- **License:** CC BY 4.0.
- **Content:** 36,733 hourly aggregates from one gas turbine, covering 2011–2015.
- **Raw files:** Five CSV files, `gt_2011.csv` through `gt_2015.csv`.
- **Features:** Nine gas-turbine sensor measurements.
- **Targets:** CO and NOx emissions.

The dataset is used for academic machine-learning experimentation. Results should not be interpreted as certified emissions measurements.

## 2. Features and targets

The nine input features are:

```text
AT, AP, AH, AFDP, GTEP, TIT, TAT, TEY, CDP
```

- **Primary prediction target:** CO.
- **Secondary dataset target:** NOx.
- `year` is retained for chronological dataset versioning and splitting, not used as a model feature.
- NOx is not used as an input feature when predicting CO.

## 3. Dataset versions

| Version | Years | Purpose |
|---|---|---|
| v1 | 2011–2012 | Initial training baseline |
| v2 | 2011–2014 | Expanded training dataset |
| eval_2015 | 2015 | Held-out evaluation dataset |

The 2015 evaluation snapshot is kept separate from model fitting and development validation.

Development validation uses expanding forward splits within the training years, as implemented in `ml/train.py`.

## 4. Data pipeline and reproducibility

Dataset preparation is defined in the root `dvc.yaml` file.

The pipeline contains two stages:

1. **download:** runs `scripts/download_data.py` to download and extract the original UCI CSV files into `data/raw`.
2. **prepare:** runs `python -m ml.prepare_data` to validate and prepare the versioned datasets in `data/processed`.

DVC tracks pipeline dependencies and outputs in `dvc.lock`.

The dataset contents are stored in Azure Blob Storage through the configured DVC remote instead of being committed directly to Git.

### DVC remote

The configured remote is:

```text
azure://dvc/emissionlens-data
```

Its configuration is stored in `.dvc/config`:

- Storage account: `wut2026`
- Container: `dvc`
- Remote directory: `emissionlens-data`

Authentication is supplied through the `AZURE_STORAGE_SAS_TOKEN` environment variable.

### Retrieve the datasets

Clone the repository:

```bash
git clone https://github.com/ZahraaTarhini/EmissionLens.git
cd EmissionLens
```

Install the required ML and DVC packages:

```bash
python -m pip install -r requirements-ml.txt
```

Obtain an authorized SAS token from the project team or instructor.

Windows PowerShell:

```powershell
$env:AZURE_STORAGE_SAS_TOKEN = "<YOUR_SAS_TOKEN>"
```

Linux or macOS:

```bash
export AZURE_STORAGE_SAS_TOKEN="<YOUR_SAS_TOKEN>"
```

Pull the DVC-managed files:

```bash
dvc pull
```

Check the local DVC status:

```bash
dvc status
```

To compare the local files with the remote:

```bash
dvc status -c
```

The Azure remote is already configured in the repository. Teammates do not need to configure it again.

Never commit or publish the SAS token.

### Reproduce the pipeline

```bash
dvc repro
```

Authorized maintainers can upload generated outputs with:

```bash
dvc push
```

## 5. Dataset audit results

The audit information is generated during dataset preparation and stored in:

```text
data/processed/audit.json
```

### Overall dataset

| Audit item | Result |
|---|---:|
| Total observations | 36,733 |
| Missing values | 0 |
| Duplicate rows | 7 |
| Humidity values above 100% | 478 |
| Atmospheric pressure (AP) minimum | 985.85 |
| Atmospheric pressure (AP) maximum | 1036.6 |

### Observations by year

| Year | Rows |
|---|---:|
| 2011 | 7,411 |
| 2012 | 7,628 |
| 2013 | 7,152 |
| 2014 | 7,158 |
| 2015 | 7,384 |
| **Total** | **36,733** |

### Snapshot validation

| Snapshot | Rows | Validation errors | Warnings |
|---|---:|---:|---|
| v1 | 15,039 | 0 | 233 humidity observations above 100% |
| v2 | 29,349 | 0 | 478 humidity observations above 100%; 7 duplicated rows |
| eval_2015 | 7,384 | 0 | None |

All three snapshots passed the data contract with zero validation errors.

### Data-quality observations

Humidity observations above 100% and duplicated rows were retained and flagged by the audit rather than automatically removed.

The available audit identifies these observations but does not establish their cause. They should therefore be considered when interpreting model results rather than silently corrected or deleted.

The 2015 evaluation snapshot remains separate from training and development validation.

## 6. Training and evaluation

Training is performed by:

```bash
python -m ml.train --dataset-version v1
```

or:

```bash
python -m ml.train --dataset-version v2
```

The training process:

- Loads the selected DVC-managed dataset version.
- Uses the nine configured input features to predict CO.
- Performs expanding-window validation within the selected training years.
- Logs experiments, parameters and metrics to MLflow.
- Registers the selected candidate model.
- Records the dataset version and Git commit SHA.

The training process does not use the 2015 held-out evaluation data for fitting.

### Candidate promotion

Candidate evaluation and promotion are handled by:

```bash
python -m ml.promote --candidate-version <CANDIDATE_VERSION>
```

The promotion process evaluates the candidate and current champion on the same locked 2015 evaluation rows and applies the project's frozen promotion gates.

A rejected candidate does not replace the current champion.

## 7. Data security and versioning

- Raw and processed datasets are stored using DVC and Azure Blob Storage.
- DVC metadata and pipeline definitions are version-controlled in Git.
- Azure credentials are supplied through environment variables.
- The SAS token must never be committed to Git or included in documentation.
- Dataset changes should follow the project's feature-branch and pull-request workflow.
