# Experiments and quality gates

- **Primary metric:** RMSE (lower is better), mg/m3. Secondary: MAE, R2. `DummyRegressor(mean)` is the reference.
- **Candidates:** Ridge, HistGradientBoosting, Extra Trees (CPU only, fixed seeds). Best non-dummy by forward-validation RMSE is registered.
- **Frozen gates (`ml/gates.json`):** absolute RMSE ceiling and minimum relative improvement (2 % proposed).
  Set these from the development experiments **before** the first 2015 evaluation and never lower them afterwards.
  The committed ceiling `2.0` is a placeholder - replace it with the value justified below.
- **Promotion:** both gates must pass on identical 2015 rows; otherwise the champion stays. First release uses the absolute gate only.

## Evidence (fill in)
| Run | Dataset | Model | Dev RMSE | MLflow run ID | Decision |
|---|---|---|---|---|---|
| | v1 | | | | |
| | v2 | | | | |

Reasoning for the ceiling and improvement threshold: `<write here, with the date it was frozen and the commit>`.
