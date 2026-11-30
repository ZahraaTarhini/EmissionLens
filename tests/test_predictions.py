import math

import pytest

from common.config import PRESETS, RANGES


@pytest.mark.parametrize("name", list(PRESETS))
def test_presets_return_valid_estimate(client, name):
    r = client.post("/predict", json=PRESETS[name])
    assert r.status_code == 200
    body = r.json()
    assert math.isfinite(body["co_mg_m3"]) and body["co_mg_m3"] >= 0
    assert body["unit"] == "mg/m³"
    assert body["model_version"] == "test-1"
    assert body["prediction_id"] and r.headers["X-Request-ID"]


@pytest.mark.parametrize("edge", [0, 1])
def test_boundary_inputs_accepted(client, edge):
    payload = {f: RANGES[f][edge] for f in RANGES}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    assert r.json()["co_mg_m3"] >= 0  # clipped, never negative


def test_integers_are_accepted_as_numbers(client, valid):
    valid["TIT"] = 1050
    assert client.post("/predict", json=valid).status_code == 200


def test_request_id_is_echoed(client, valid):
    r = client.post("/predict", json=valid, headers={"X-Request-ID": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123"


def test_index_page_has_form_and_presets(client):
    html = client.get("/").text
    assert "Estimate CO" in html and "Typical" in html and 'id="TIT"' in html


def test_health_ready_model_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").status_code == 200
    info = client.get("/model-info").json()
    assert info["model_version"] == "test-1" and info["loaded"] is True


def test_metrics_exposed_after_prediction(client, valid):
    client.post("/predict", json=valid)
    text = client.get("/metrics").text
    assert 'predictions_total{model_version="test-1"} 1.0' in text
    assert "http_request_duration_seconds_bucket" in text
    assert 'model_info{model_name="emissionlens-co",model_version="test-1"} 1.0' in text
    assert "co_estimate_mg_m3_bucket" in text
