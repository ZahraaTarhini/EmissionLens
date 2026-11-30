"""Build v1 / v2 / locked evaluation snapshots from the raw UCI CSVs and audit them.

Nothing is silently deleted or converted: audit findings are written to audit.json.
"""
import json
import sys

from common.config import FEATURES, OTHER_TARGET, TARGET, YEAR_COL
from common.contract import validate_frame
from ml.data import EVAL_YEAR, PROCESSED, RAW, VERSIONS, load_raw


def main() -> int:
    df = load_raw(RAW)
    cols = FEATURES + [TARGET, OTHER_TARGET, YEAR_COL]
    df = df[cols]
    PROCESSED.mkdir(parents=True, exist_ok=True)

    audit = {"rows_total": int(len(df)), "rows_by_year": df[YEAR_COL].value_counts().sort_index()
             .to_dict(), "missing_values": int(df.isna().sum().sum()),
             "duplicates": int(df.duplicated().sum()),
             "humidity_above_100": int((df["AH"] > 100).sum()),
             "AP_range": [float(df["AP"].min()), float(df["AP"].max())], "snapshots": {}}
    failed = False

    for name, years in VERSIONS.items():
        snap = df[df[YEAR_COL].isin(years)].reset_index(drop=True)
        res = validate_frame(snap)
        audit["snapshots"][name] = {"years": list(years), "rows": int(len(snap)), **res}
        failed |= bool(res["errors"])
        snap.to_csv(PROCESSED / f"{name}.csv", index=False)

    ev = df[df[YEAR_COL] == EVAL_YEAR].reset_index(drop=True)
    res = validate_frame(ev)
    audit["snapshots"]["eval"] = {"years": [EVAL_YEAR], "rows": int(len(ev)), **res}
    failed |= bool(res["errors"])
    ev.to_csv(PROCESSED / f"eval_{EVAL_YEAR}.csv", index=False)

    # no training/evaluation overlap
    assert EVAL_YEAR not in {y for ys in VERSIONS.values() for y in ys}, "evaluation leakage"

    (PROCESSED / "audit.json").write_text(json.dumps(audit, indent=2, default=int))
    print(json.dumps(audit, indent=2, default=int))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
