"""Replay rows against the API (normal traffic or a controlled shifted batch).

Examples
  python scripts/replay.py --csv data/processed/v2.csv --year 2014 --n 600 --url http://localhost:8000
  python scripts/replay.py --csv data/processed/v2.csv --year 2014 --n 600 --shift AT=+12 TIT=-25

Sends the true CO value back via /labels so RMSE/MAE by version can be monitored.
Never replay the locked 2015 evaluation set for tuning.
"""
import argparse
import sys

import pandas as pd

from common.config import FEATURES, RANGES, TARGET, YEAR_COL
from scripts.verify_deploy import call


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--year", type=int, default=None)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--shift", nargs="*", default=[], help="FEATURE=+delta (controlled shift)")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    if a.year is not None:
        df = df[df[YEAR_COL] == a.year]
    df = df.sample(min(a.n, len(df)), random_state=1)
    for item in a.shift:
        feat, delta = item.split("=")
        lo, hi = RANGES[feat]
        df[feat] = (df[feat] + float(delta)).clip(lo, hi)

    ok = labelled = 0
    for _, r in df.iterrows():
        status, body = call(f"{a.url.rstrip('/')}/predict", "POST",
                            {f: float(r[f]) for f in FEATURES}, key=a.api_key)
        if status != 200:
            print("predict failed", status, body)
            continue
        ok += 1
        s2, _ = call(f"{a.url.rstrip('/')}/labels", "POST",
                     {"prediction_id": body["prediction_id"], "true_co": float(r[TARGET])},
                     key=a.api_key)
        labelled += s2 == 200
    print(f"replayed {ok}/{len(df)} rows, labelled {labelled}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
