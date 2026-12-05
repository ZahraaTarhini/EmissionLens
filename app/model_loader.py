"""Load the appropriate model according to the application environment."""
# load_test_model(): Loads Person A's synthetic model from a local directory.

# load_champion_model(): Connects to MLflow and loads Person B's approved champion model.

# load_model(): Selects the correct model based on the environment and checks whether it can make a valid prediction.
import json
import math
import os
from pathlib import Path

import joblib
import pandas as pd

from common.config import FEATURES, SMOKE_INPUT


def load_test_model():
    directory = Path(os.environ["LOCAL_MODEL_DIR"])

    metadata = json.loads(
        (directory / "model-meta.json").read_text(encoding="utf-8")
    )

    version = metadata["version"]

    if (
        metadata.get("dataset_version") != "synthetic"
        or not isinstance(version, str)
        or not version
    ):
        raise ValueError("Invalid synthetic model metadata")

    model = joblib.load(directory / "model.joblib")

    return model, version, "synthetic"


def load_champion_model():
    import mlflow.sklearn
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])

    registry_uri = os.getenv("MLFLOW_REGISTRY_URI")
    if registry_uri:
        mlflow.set_registry_uri(registry_uri)

    model_name = os.getenv("MLFLOW_MODEL_NAME", "EmissionLens-CO")

    client = MlflowClient()

    version = client.get_model_version_by_alias(
        model_name, "champion"
    ).version

    model = mlflow.sklearn.load_model(
        f"models:/{model_name}/{version}"
    )

    return model, str(version), "mlflow"


def load_model():
    environment = os.getenv("APP_ENV")

    if environment == "test":
        model, version, source = load_test_model()

    elif environment == "production":
        model, version, source = load_champion_model()

    else:
        raise ValueError("APP_ENV must be test or production")

    sample = pd.DataFrame([SMOKE_INPUT], columns=FEATURES)
    prediction = float(model.predict(sample)[0])

    if not math.isfinite(prediction):
        raise ValueError("Model returned an invalid prediction")

    return model, version, source
