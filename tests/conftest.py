import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from common.config import PRESETS
from ml.synthetic import build_test_model


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    return build_test_model(tmp_path_factory.mktemp("model"), version="test-1")


@pytest.fixture
def valid():
    return dict(PRESETS["Typical"])


@pytest.fixture
def make_client(model_dir):
    clients = []

    def _make(**overrides):
        settings = Settings(local_model_dir=str(model_dir), **overrides)
        c = TestClient(create_app(settings))
        c.__enter__()
        clients.append(c)
        return c

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return make_client()
