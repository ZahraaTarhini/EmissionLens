# Data

- **Source:** UCI Machine Learning Repository, *Gas Turbine CO and NOx Emission Data Set* (dataset 551), https://doi.org/10.24432/C5WC95 - **CC BY 4.0** (cite the source).
- **Content:** 36,733 hourly aggregates from one turbine, 2011-2015, five CSVs (`gt_2011.csv` ... `gt_2015.csv`), 9 sensor inputs, targets CO and NOx.
- **Features (X):** AT, AP, AH, AFDP, GTEP, TIT, TAT, TEY, CDP. CO is the target; NOx and `year` are never features.

| Version | Years | Use |
|---|---|---|
| v1 | 2011-2012 | initial training data |
| v2 | 2011-2014 | new validated version -> triggers real retraining |
| eval_2015 | 2015 | locked evaluation; never fitted or tuned on |

Development validation: expanding forward splits inside the version's years (`ml/train.py`).

## Audit (fill in after `python -m ml.prepare_data`)
- Row counts per year, missing values, duplicates: see `data/processed/audit.json`
- Humidity above 100 %: `<count>` rows (kept, flagged)
- AP unit check: `<observed range>`
- Raw data commit / DVC hash: `<data/raw.dvc md5>`; processed snapshot hashes: `<v1>`, `<v2>`, `<eval>`
- Git commit that produced the snapshots: `<sha>`
