import hashlib
from pathlib import Path

import pandas as pd

from common.config import YEAR_COL

PROCESSED = Path("data/processed")
RAW = Path("data/raw")
VERSIONS = {"v1": (2011, 2012), "v2": (2011, 2012, 2013, 2014)}
EVAL_YEAR = 2015


def load_raw(raw_dir: Path = RAW) -> pd.DataFrame:
    frames = []
    for year in range(2011, 2016):
        path = raw_dir / f"gt_{year}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing - run scripts/download_data.py")
        df = pd.read_csv(path)
        df[YEAR_COL] = year
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_version(version: str, processed: Path = PROCESSED) -> pd.DataFrame:
    return pd.read_csv(processed / f"{version}.csv")


def load_eval(processed: Path = PROCESSED) -> pd.DataFrame:
    return pd.read_csv(processed / f"eval_{EVAL_YEAR}.csv")


def file_hash(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)
    h.update(path.read_bytes())
    return h.hexdigest()
