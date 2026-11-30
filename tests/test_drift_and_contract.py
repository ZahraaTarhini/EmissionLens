
from app.drift import DriftMonitor
from common.config import FEATURES
from common.contract import validate_frame
from common.profile import build_profile, drift_value, tvd
from ml.synthetic import synthetic_frame


def test_tvd_basics():
    assert tvd([0.5, 0.5], [0.5, 0.5]) == 0
    assert tvd([1, 0], [0, 1]) == 1


def test_same_distribution_has_low_drift_and_shifted_high():
    train = synthetic_frame(2000, seed=0)
    prof = build_profile(train[FEATURES])
    same = synthetic_frame(500, seed=1)
    shifted = synthetic_frame(500, seed=2, shift={"TIT": 25})
    assert drift_value(prof, same[FEATURES]) < 0.2
    assert drift_value(prof, shifted[FEATURES]) >= 0.2


def test_monitor_recomputes_every_100_and_resets():
    prof = build_profile(synthetic_frame(2000)[FEATURES])
    mon = DriftMonitor(window=500, every=100)
    mon.reset(prof)
    rows = synthetic_frame(250, seed=3)[FEATURES].to_dict("records")
    results = [mon.add(r) for r in rows]
    assert [i for i, v in enumerate(results) if v is not None] == [99, 199]
    mon.reset(prof)
    assert mon.value == 0 and len(mon.rows) == 0


def test_drift_gauge_updates_in_app(client, valid):
    for _ in range(100):
        client.post("/predict", json=valid)
    line = [x for x in client.get("/metrics").text.splitlines() if x.startswith("feature_drift ")]
    assert line and float(line[0].split()[1]) > 0.2  # constant input vs training spread


def test_contract_accepts_good_frame():
    assert validate_frame(synthetic_frame(50))["errors"] == []


def test_contract_flags_problems_without_fixing():
    df = synthetic_frame(50)
    df.loc[0, "CO"] = -1
    df.loc[1, "AT"] = float("nan")
    df.loc[2, "AH"] = 101  # audit warning only
    res = validate_frame(df)
    assert any("NaN" in e for e in res["errors"])
    assert any("negative" in e for e in res["errors"])
    assert validate_frame(df.drop(columns=["TIT"]))["errors"]
    clean = synthetic_frame(50)
    clean.loc[2, "AH"] = 101
    res = validate_frame(clean)
    assert not res["errors"] and any("humidity" in w for w in res["warnings"])
    assert clean.loc[2, "AH"] == 101  # value was not silently changed
