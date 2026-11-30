import json

import pytest

from ml.gates import decide, load_gates

GATES = {"ceiling": 2.0, "min_improvement": 0.02}


def test_passes_both_gates():
    d = decide(1.5, 1.8, GATES)
    assert d["promote"] and d["absolute_gate"] and d["improvement_gate"]


def test_fails_absolute_gate():
    d = decide(2.5, 3.5, GATES)  # big improvement but above ceiling
    assert not d["promote"] and not d["absolute_gate"] and d["improvement_gate"]


def test_fails_improvement_gate():
    d = decide(1.79, 1.8, GATES)  # under ceiling but <2 % better
    assert not d["promote"] and d["absolute_gate"] and not d["improvement_gate"]


def test_equal_or_worse_is_rejected():
    assert not decide(1.8, 1.8, GATES)["promote"]
    assert not decide(1.9, 1.8, GATES)["promote"]


def test_first_release_uses_absolute_gate_only():
    assert decide(1.9, None, GATES)["promote"]
    assert not decide(2.1, None, GATES)["promote"]


def test_validation_failure_never_promotes():
    d = decide(0.1, 5.0, GATES, validation_ok=False)
    assert not d["promote"] and d["reason"] == "validation failed"


def test_load_gates(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps({"absolute_rmse_ceiling": 1.2, "min_relative_improvement": 0.05}))
    assert load_gates(p) == {"ceiling": 1.2, "min_improvement": 0.05}


@pytest.mark.parametrize("cand,champ,expected", [(1.0, 1.03, True), (1.0, 1.0205, True),
                                                 (1.0, 1.02, False)])
def test_improvement_threshold_boundary(cand, champ, expected):
    assert decide(cand, champ, {"ceiling": 5, "min_improvement": 0.02})["promote"] is expected
