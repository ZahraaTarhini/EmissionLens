"""CT step 1: validate the selected dataset version and the split. Exit 1 stops the pipeline."""
import argparse
import json
import sys

from common.config import YEAR_COL
from common.contract import validate_frame
from ml.data import EVAL_YEAR, VERSIONS, load_eval, load_version


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-version", required=True, choices=sorted(VERSIONS))
    a = ap.parse_args()
    train, ev = load_version(a.dataset_version), load_eval()
    problems = []
    for label, frame in (("train", train), ("eval", ev)):
        res = validate_frame(frame)
        problems += [f"{label}: {e}" for e in res["errors"]]
        for w in res["warnings"]:
            print(f"WARNING {label}: {w}")
    if set(train[YEAR_COL]) & set(ev[YEAR_COL]):
        problems.append("training and evaluation years overlap")
    if set(ev[YEAR_COL]) != {EVAL_YEAR}:
        problems.append(f"evaluation set must contain only {EVAL_YEAR}")
    if set(train[YEAR_COL]) != set(VERSIONS[a.dataset_version]):
        problems.append("training years do not match the declared dataset version")
    print(json.dumps({"dataset_version": a.dataset_version, "problems": problems}))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
