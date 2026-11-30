"""Promotion policy (pure functions: easy to unit test)."""
import json
from pathlib import Path


def load_gates(path: str | Path = "ml/gates.json") -> dict:
    g = json.loads(Path(path).read_text())
    return {"ceiling": float(g["absolute_rmse_ceiling"]),
            "min_improvement": float(g["min_relative_improvement"])}


def decide(candidate_rmse: float, champion_rmse: float | None, gates: dict,
           validation_ok: bool = True) -> dict:
    """Promote only if BOTH gates pass. First release: absolute gate only."""
    if not validation_ok:
        return {"promote": False, "reason": "validation failed", "absolute_gate": False,
                "improvement_gate": False, "improvement": None}
    absolute = candidate_rmse <= gates["ceiling"]
    if champion_rmse is None:
        return {"promote": absolute, "absolute_gate": absolute, "improvement_gate": True,
                "improvement": None,
                "reason": "first release" if absolute else "fails absolute RMSE ceiling"}
    improvement = (champion_rmse - candidate_rmse) / champion_rmse
    imp_ok = improvement >= gates["min_improvement"]
    reasons = []
    if not absolute:
        reasons.append("fails absolute RMSE ceiling")
    if not imp_ok:
        reasons.append("fails minimum improvement")
    return {"promote": absolute and imp_ok, "absolute_gate": absolute,
            "improvement_gate": imp_ok, "improvement": improvement,
            "reason": "; ".join(reasons) or "passes both gates"}
