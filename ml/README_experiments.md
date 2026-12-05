# Experiments and quality gates

Person B will complete this record after running the experiments.

- **Primary metric:** RMSE in mg/m³ (lower is better). Record why it matters for the app. Record MAE and R² as secondary metrics.
- **Development runs:** Record the chronological validation design, reference estimator, model configurations and selection rationale. Fit and tune inside the training years.
- **Frozen gates:** Record the absolute RMSE ceiling, minimum improvement and the date and Git commit at which they were frozen. Set both from development evidence before opening the 2015 evaluation set.
- **Promotion evidence:** Compare the candidate and champion on identical held-out rows. Record both scores, the improvement, gate results, the action taken and the approved registry version. The first approved release uses the absolute gate.

| Run | Dataset and DVC ID | Git SHA | Configuration | Dev and held-out metrics | MLflow run ID | Registry version and decision |
|---|---|---|---|---|---|---|
| Baseline | v1 | | | | | |
| Retraining | v2 | | | | | |

Record the initial approved release, actual v2 retraining, a promotion, a retained champion and verification after rollback.
