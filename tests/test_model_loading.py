import mlflow
import mlflow.sklearn
import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient
from sklearn.linear_model import Ridge

from app.config import Settings
from app.main import create_app
from app.model_store import LocalSource, MlflowSource, ModelLoadError, ModelStore
from common.config import FEATURES, TARGET
from ml.synthetic import synthetic_frame

NAME = "emissionlens-co"


@pytest.fixture
def registry(tmp_path):
    """A separate throw-away MLflow registry with two versions; champion -> v1."""
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    exp = mlflow.create_experiment("t", artifact_location=str(tmp_path / "art"))
    df = synthetic_frame(200)
    for _ in range(2):
        with mlflow.start_run(experiment_id=exp) as run:
            mlflow.sklearn.log_model(Ridge().fit(df[FEATURES], df[TARGET]), "model")
            mlflow.register_model(f"runs:/{run.info.run_id}/model", NAME)
    client.set_registered_model_alias(NAME, "champion", "1")
    return uri, client


def test_champion_loads_even_when_newer_version_exists(registry):
    uri, _ = registry
    loaded = MlflowSource(uri, NAME, "champion").load()
    assert loaded.version == "1"  # concrete champion version, not latest (2)


def test_moving_alias_changes_loaded_version(registry):
    uri, client = registry
    client.set_registered_model_alias(NAME, "champion", "2")
    assert MlflowSource(uri, NAME, "champion").load().version == "2"


def test_missing_alias_raises(registry):
    uri, _ = registry
    with pytest.raises(ModelLoadError):
        MlflowSource(uri, NAME, "does-not-exist").load()


def test_failed_artifact_load_keeps_previous_model(registry, monkeypatch):
    uri, _ = registry
    store = ModelStore(MlflowSource(uri, NAME, "champion"))
    assert store.load() and store.current.version == "1"

    def boom(*a, **k):
        raise OSError("artifact store unreachable")

    monkeypatch.setattr(mlflow.sklearn, "load_model", boom)
    assert store.load() is False
    assert store.current.version == "1"  # still serving the last good model
    assert "artifact load failed" in store.last_error
    assert store.ready()[0] is True


def test_local_source_missing_files_raises(tmp_path):
    with pytest.raises(ModelLoadError):
        LocalSource(str(tmp_path)).load()


def test_not_ready_when_no_model_returns_503(tmp_path):
    app = create_app(Settings(local_model_dir=str(tmp_path)))
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200  # alive
        assert c.get("/ready").status_code == 503  # but not ready
        assert c.get("/model-info").status_code == 503
        r = c.post("/predict", json={f: 1 for f in FEATURES})
        assert r.status_code in (422, 503)


def test_not_ready_when_prediction_check_fails(model_dir):
    class BrokenModel:
        def predict(self, X):
            raise RuntimeError("corrupt model")

    class Src:
        def load(self):
            lm = LocalSource(str(model_dir)).load()
            lm.model = BrokenModel()
            return lm

    store = ModelStore(Src())
    assert store.load() is False and store.ready()[0] is False


def test_admin_reload_picks_up_new_model(make_client, model_dir):
    c = make_client()
    assert c.post("/admin/reload").json()["model_version"] == "test-1"
