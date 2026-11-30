"""Training profile + total-variation-distance drift. Shared by CT and live monitoring."""
import numpy as np
import pandas as pd

from common.config import FEATURES, N_BINS


def _proportions(values: np.ndarray, edges: list[float]) -> list[float]:
    idx = np.digitize(values, edges)  # 0..len(edges)
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    return (counts / max(counts.sum(), 1.0)).tolist()


def build_profile(X: pd.DataFrame, dataset_version: str = "unknown") -> dict:
    """Fixed quantile bins per feature, computed once on the training data."""
    feats = {}
    for f in FEATURES:
        v = X[f].to_numpy(dtype=float)
        edges = sorted(set(np.quantile(v, np.linspace(0, 1, N_BINS + 1)[1:-1]).tolist()))
        feats[f] = {"edges": edges, "proportions": _proportions(v, edges)}
    return {"dataset_version": dataset_version, "n_rows": int(len(X)), "features": feats}


def tvd(p, q) -> float:
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    return float(0.5 * np.abs(p - q).sum())


def drift_scores(profile: dict, rows: pd.DataFrame) -> dict[str, float]:
    """Per-feature total variation distance between live rows and training bins."""
    out = {}
    for f in FEATURES:
        spec = profile["features"][f]
        live = _proportions(rows[f].to_numpy(dtype=float), spec["edges"])
        out[f] = tvd(spec["proportions"], live)
    return out


def drift_value(profile: dict, rows: pd.DataFrame) -> float:
    """Single drift number = worst feature."""
    return max(drift_scores(profile, rows).values())
