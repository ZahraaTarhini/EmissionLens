"""Restore the champion alias to a previously approved model version."""
import argparse
import sys

import mlflow

from common.config import CHAMPION_ALIAS
from ml.registry import EXPERIMENT, champion_version, get_client, model_name, write_output


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--to-version", required=True)
    ap.add_argument("--reason", default="manual rollback")
    a = ap.parse_args()
    client, name = get_client(), model_name()
    target = client.get_model_version(name, a.to_version)
    if target.tags.get("approved") != "true" or not target.tags.get("approval_run_id"):
        print(f"v{a.to_version} was never approved; refusing to roll back to it")
        return 1
    current = champion_version(client, name)
    client.set_registered_model_alias(name, CHAMPION_ALIAS, a.to_version)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"rollback-to-v{a.to_version}"):
        mlflow.set_tags({"stage": "rollback", "reason": a.reason,
                         "from_version": current.version if current else "",
                         "to_version": a.to_version})
    write_output(rolled_back_to=a.to_version, from_version=current.version if current else "")
    print(f"champion alias restored: v{current.version if current else '-'} -> v{a.to_version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
