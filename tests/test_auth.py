import pytest

from app.auth import hash_password

USERS = {
    "admin": (hash_password("admin-pass"), "admin"),
    "op": (hash_password("op-pass"), "operator"),
}


@pytest.fixture
def secure(make_client):
    return make_client(auth_enabled=True, users=USERS, api_key="k3y", session_secret="s")


def _login(c, user, pw):
    return c.post("/login", data={"username": user, "password": pw}, follow_redirects=False)


def test_predict_requires_login(secure, valid):
    assert secure.post("/predict", json=valid).status_code == 401
    assert secure.get("/", follow_redirects=False).status_code == 303


def test_invalid_login_rejected_and_counted(secure):
    assert _login(secure, "op", "wrong").status_code == 401
    assert _login(secure, "nobody", "x").status_code == 401
    assert 'login_attempts_total{result="failure"} 2.0' in secure.get("/metrics").text


def test_operator_can_predict_but_not_admin(secure, valid):
    assert _login(secure, "op", "op-pass").status_code == 303
    assert secure.post("/predict", json=valid).status_code == 200
    assert secure.get("/admin").status_code == 403
    assert secure.post("/admin/reload").status_code == 403
    assert 'login_attempts_total{result="success"} 1.0' in secure.get("/metrics").text


def test_admin_access(secure):
    _login(secure, "admin", "admin-pass")
    r = secure.get("/admin")
    assert r.status_code == 200 and "Feature drift" in r.text


def test_logout_ends_session(secure, valid):
    _login(secure, "op", "op-pass")
    secure.post("/logout")
    assert secure.post("/predict", json=valid).status_code == 401


def test_api_key_for_automation(secure, valid):
    assert secure.post("/predict", json=valid, headers={"X-API-Key": "k3y"}).status_code == 200
    assert secure.post("/predict", json=valid, headers={"X-API-Key": "bad"}).status_code == 401
    assert secure.post("/admin/reload", headers={"X-API-Key": "k3y"}).status_code == 200


def test_login_rate_limit(secure):
    codes = [_login(secure, "op", "wrong").status_code for _ in range(7)]
    assert codes[:5] == [401] * 5 and codes[5:] == [429, 429]
    assert _login(secure, "op", "op-pass").status_code == 429  # even the right password is blocked


def test_fault_injection_only_when_enabled(make_client, valid):
    off = make_client()
    assert off.post("/predict", json=valid, headers={"X-Inject-Fault": "1"}).status_code == 200
    on = make_client(enable_fault_injection=True)
    assert on.post("/predict", json=valid, headers={"X-Inject-Fault": "1"}).status_code == 500


def test_labels_update_performance_metrics(client, valid):
    pid = client.post("/predict", json=valid).json()["prediction_id"]
    r = client.post("/labels", json={"prediction_id": pid, "true_co": 2.0})
    assert r.status_code == 200 and r.json()["n"] == 1
    assert 'model_rmse{model_version="test-1"}' in client.get("/metrics").text
    assert client.post("/labels", json={"prediction_id": "nope", "true_co": 1.0}).status_code == 404
