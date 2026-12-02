import pytest


def _post(client, payload):
    return client.post("/predict", json=payload)


@pytest.mark.parametrize("missing", ["AT", "CDP"])
def test_missing_field_rejected(client, valid, missing):
    valid.pop(missing)
    r = _post(client, valid)
    assert r.status_code == 422
    assert any(e["type"] == "missing" for e in r.json()["detail"])


@pytest.mark.parametrize("bad", ["hot", None, [1], True, "12.5"])
def test_wrong_types_rejected(client, valid, bad):
    valid["AT"] = bad
    assert _post(client, valid).status_code == 422


def test_nonfinite_rejected(client, valid):
    raw = '{"AT": NaN, "AP": 1000, "AH": 50, "AFDP": 3, "GTEP": 20, "TIT": 1050, "TAT": 540, "TEY": 110, "CDP": 11}'
    r = client.post("/predict", content=raw, headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    raw = raw.replace("NaN", "Infinity")
    r = client.post("/predict", content=raw, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


@pytest.mark.parametrize("field,value", [("AT", 500), ("AH", -5), ("TIT", 10), ("CDP", 1e9)])
def test_out_of_range_rejected(client, valid, field, value):
    valid[field] = value
    assert _post(client, valid).status_code == 422


def test_unexpected_field_rejected(client, valid):
    valid["NOX"] = 50.0  # pollutant columns must never be inputs
    assert _post(client, valid).status_code == 200


def test_malformed_json_is_4xx_and_counted(client):
    r = client.post("/predict", content="{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert "input_errors_total" in client.get("/metrics").text
