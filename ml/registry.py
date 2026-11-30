import os

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from common.config import CHAMPION_ALIAS, DEFAULT_MODEL_NAME

EXPERIMENT = "emissionlens"


def model_name() -> str:
    return os.environ.get("MODEL_NAME", DEFAULT_MODEL_NAME)


def get_client() -> MlflowClient:
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        raise SystemExit("MLFLOW_TRACKING_URI is not set")
    import mlflow
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def champion_version(client: MlflowClient, name: str):
    """Return the champion ModelVersion or None."""
    try:
        return client.get_model_version_by_alias(name, CHAMPION_ALIAS)
    except MlflowException:
        return None


def write_output(**kv) -> None:
    """Expose values to later GitHub Actions steps."""
    path = os.environ.get("GITHUB_OUTPUT")
    lines = [f"{k}={v}" for k, v in kv.items()]
    print("\n".join(lines))
    if path:
        with open(path, "a") as fh:
            fh.write("\n".join(lines) + "\n")
