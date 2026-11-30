"""CT decide step: evaluate champion vs candidate on the SAME locked 2015 rows, apply frozen gates.

Exit codes: 0 = promoted, 10 = rejected (champion retained), 1 = error (champion unchanged).
"""
import argparse
import json
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

from common.config import CHAMPION_ALIAS, FEATURES, TARGET
from common.contract import validate_frame
from ml.data import load_eval
from ml.gates import decide, load_gates
from ml.registry import EXPERIMENT, champion_version, get_client, model_name, write_output
from ml.train import rmse


def score(model, ev) -> dict:
    p = np.clip(model.predict(ev[FEATURES]), 0, None)
    return {"rmse": rmse(ev[TARGET], p), "mae": float(mean_absolute_error(ev[TARGET], p)),
            "r2": float(r2_score(ev[TARGET], p))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-version", required=True)
    ap.add_argument("--gates", default="ml/gates.json")
    a = ap.parse_args()

    client, name = get_client(), model_name()
    gates = load_gates(a.gates)
    ev = load_eval()
    validation = validate_frame(ev)
    cand_mv = client.get_model_version(name, a.candidate_version)
    champ_mv = champion_version(client, name)
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name=f"promotion-v{a.candidate_version}") as run:
        mlflow.set_tags({"stage": "promotion-decision", "candidate_version": a.candidate_version,
                         "dataset_version": cand_mv.tags.get("dataset_version", "?")})
        mlflow.log_dict(gates, "frozen-gates.json")

        if validation["errors"]:
            result = decide(0.0, None, gates, validation_ok=False)
            mlflow.log_dict({"validation": validation, "decision": result}, "decision.json")
            mlflow.set_tag("decision", "rejected")
            write_output(decision="rejected", reason="validation failed")
            print("validation failed; champion unchanged:", validation["errors"])
            return 10

        cand = score(mlflow.sklearn.load_model(f"models:/{name}/{a.candidate_version}"), ev)
        champ = None
        if champ_mv is not None:
            champ = score(mlflow.sklearn.load_model(f"models:/{name}/{champ_mv.version}"), ev)
            mlflow.log_metrics({f"champion_{k}": v for k, v in champ.items()})
        mlflow.log_metrics({f"candidate_{k}": v for k, v in cand.items()})

        result = decide(cand["rmse"], champ["rmse"] if champ else None, gates)
        mlflow.log_metric("improvement", result["improvement"] or 0.0)
        mlflow.log_dict({"candidate": cand, "champion": champ, "decision": result,
                         "eval_rows": int(len(ev))}, "decision.json")
        mlflow.set_tag("decision", "promoted" if result["promote"] else "rejected")

        if not result["promote"]:
            write_output(decision="rejected", reason=result["reason"])
            print("REJECTED:", result["reason"], json.dumps(result))
            return 10

        # Store profile + approval run ID BEFORE moving the alias so the app never sees an
        # alias without monitoring data.
        profile_path = client.download_artifacts(cand_mv.run_id, "training-profile.json")
        mlflow.log_artifact(profile_path)
        client.set_model_version_tag(name, a.candidate_version, "approval_run_id", run.info.run_id)
        client.set_model_version_tag(name, a.candidate_version, "approved", "true")
        previous = champ_mv.version if champ_mv else ""
        client.set_model_version_tag(name, a.candidate_version, "replaced_version", previous)
        client.set_registered_model_alias(name, CHAMPION_ALIAS, a.candidate_version)
        mlflow.set_tag("previous_champion", previous)

    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/decision.json").write_text(json.dumps(result))
    write_output(decision="promoted", version=a.candidate_version, previous_version=previous,
                 reason=result["reason"])
    print("PROMOTED v", a.candidate_version, "replacing", previous or "nothing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
