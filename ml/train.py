"""Train baseline + candidates, log every run to MLflow, register the best one.

Model selection uses forward (expanding-window) validation INSIDE the training years only.
The locked 2015 evaluation set is never touched here (see ml/promote.py).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
from mlflow.models import infer_signature
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common.config import FEATURES, TARGET, YEAR_COL
from common.profile import build_profile
from ml.data import PROCESSED, VERSIONS, file_hash, load_version
from ml.registry import EXPERIMENT, get_client, model_name, write_output

SEED = 42


def candidates() -> dict:
    return {
        "dummy_mean": (DummyRegressor(strategy="mean"), {"strategy": "mean"}),
        "ridge": (make_pipeline(StandardScaler(), Ridge(alpha=1.0)), {"alpha": 1.0}),
        "hist_gbr": (HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=SEED),
            {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31}),
        "extra_trees": (ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
            {"n_estimators": 300, "min_samples_leaf": 2}),
    }


def rmse(y, p) -> float:
    return float(np.sqrt(mean_squared_error(y, p)))


def forward_validation(make_model, df) -> dict:
    """Expanding window: train on years < y, validate on year y (only years in this version)."""
    years = sorted(df[YEAR_COL].unique())
    rm, ma, r2 = [], [], []
    for y in years[1:]:
        tr, va = df[df[YEAR_COL] < y], df[df[YEAR_COL] == y]
        m = make_model().fit(tr[FEATURES], tr[TARGET])
        p = np.clip(m.predict(va[FEATURES]), 0, None)
        rm.append(rmse(va[TARGET], p))
        ma.append(float(mean_absolute_error(va[TARGET], p)))
        r2.append(float(r2_score(va[TARGET], p)))
    return {"dev_rmse": float(np.mean(rm)), "dev_mae": float(np.mean(ma)),
            "dev_r2": float(np.mean(r2)), "dev_folds": len(rm)}


def git_sha() -> str:
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def dvc_hash(version: str) -> str:
    """Hash of the released snapshot (matches the DVC-tracked file content)."""
    return file_hash(PROCESSED / f"{version}.csv")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-version", required=True, choices=sorted(VERSIONS))
    ap.add_argument("--out", default="artifacts/candidate.json")
    a = ap.parse_args()

    client = get_client()
    mlflow.set_experiment(EXPERIMENT)
    df = load_version(a.dataset_version)
    profile = build_profile(df[FEATURES], a.dataset_version)
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/training-profile.json").write_text(json.dumps(profile))
    sha, data_md5 = git_sha(), dvc_hash(a.dataset_version)

    results = {}
    for name, (_model, params) in candidates().items():
        with mlflow.start_run(run_name=f"{a.dataset_version}-{name}") as run:
            mlflow.set_tags({"git_sha": sha, "dataset_version": a.dataset_version,
                             "dvc_data_md5": data_md5, "candidate": name})
            mlflow.log_params({"model": name, "train_rows": len(df),
                               "train_years": ",".join(map(str, VERSIONS[a.dataset_version])),
                               **params})
            metrics = forward_validation(lambda n=name: candidates()[n][0], df)
            mlflow.log_metrics(metrics)
            fitted = candidates()[name][0].fit(df[FEATURES], df[TARGET])  # final fit
            sample = df[FEATURES].head(5)
            mlflow.sklearn.log_model(fitted, "model",
                                     signature=infer_signature(sample, fitted.predict(sample)))
            mlflow.log_artifact("artifacts/training-profile.json")
            mlflow.log_dict(metrics, "validation-report.json")
            results[name] = {"run_id": run.info.run_id, **metrics}
            print(f"{name}: dev RMSE={metrics['dev_rmse']:.4f} (run {run.info.run_id})")

    best = min((n for n in results if n != "dummy_mean"), key=lambda n: results[n]["dev_rmse"])
    best_run = results[best]["run_id"]
    mv = mlflow.register_model(f"runs:/{best_run}/model", model_name())
    client.set_model_version_tag(model_name(), mv.version, "dataset_version", a.dataset_version)
    client.set_model_version_tag(model_name(), mv.version, "git_sha", sha)
    client.set_model_version_tag(model_name(), mv.version, "candidate", best)

    out = {"model_name": model_name(), "version": str(mv.version), "run_id": best_run,
           "dataset_version": a.dataset_version, "candidate": best, "dev_results": results}
    Path(a.out).write_text(json.dumps(out, indent=2))
    write_output(candidate_version=mv.version, candidate_name=best)
    return 0


if __name__ == "__main__":
    sys.exit(main())
