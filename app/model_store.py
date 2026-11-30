"""Model loading. The app always loads a CONCRETE registry version resolved from an alias."""
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np
import pandas as pd
import structlog

from common.config import FEATURES, PRESETS

log = structlog.get_logger()


class ModelLoadError(RuntimeError):
    pass


@dataclass
class LoadedModel:
    model: Any
    name: str
    version: str
    alias: str | None
    run_id: str | None
    dataset_version: str | None
    source: str
    profile: dict | None
    loaded_at: float


class ModelSource(Protocol):
    def load(self) -> LoadedModel: ...


class LocalSource:
    """Offline/test mode: a folder with model.joblib, model-meta.json, training-profile.json."""

    def __init__(self, directory: str):
        self.directory = Path(directory)

    def load(self) -> LoadedModel:
        try:
            meta = json.loads((self.directory / "model-meta.json").read_text())
            model = joblib.load(self.directory / "model.joblib")
            prof_path = self.directory / "training-profile.json"
            profile = json.loads(prof_path.read_text()) if prof_path.exists() else None
        except Exception as e:  # noqa: BLE001
            raise ModelLoadError(f"local model load failed: {e}") from e
        return LoadedModel(
            model=model, name=meta["name"], version=str(meta["version"]), alias=None,
            run_id=meta.get("run_id"), dataset_version=meta.get("dataset_version"),
            source="local", profile=profile, loaded_at=time.time())


class MlflowSource:
    def __init__(self, tracking_uri: str, name: str, alias: str):
        self.tracking_uri, self.name, self.alias = tracking_uri, name, alias

    def load(self) -> LoadedModel:
        import mlflow
        import mlflow.sklearn
        from mlflow import MlflowClient
        from mlflow.exceptions import MlflowException

        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_registry_uri(self.tracking_uri)
        client = MlflowClient(tracking_uri=self.tracking_uri, registry_uri=self.tracking_uri)
        try:
            mv = client.get_model_version_by_alias(self.name, self.alias)
        except MlflowException as e:
            raise ModelLoadError(f"alias '{self.alias}' not found for '{self.name}': {e}") from e
        try:
            model = mlflow.sklearn.load_model(f"models:/{self.name}/{mv.version}")
        except Exception as e:  # noqa: BLE001
            raise ModelLoadError(f"artifact load failed for v{mv.version}: {e}") from e

        approval_run = mv.tags.get("approval_run_id")
        profile = None
        if approval_run:
            try:
                path = client.download_artifacts(approval_run, "training-profile.json")
                profile = json.loads(Path(path).read_text())
            except Exception as e:  # noqa: BLE001
                log.warning("profile_load_failed", error=str(e))
        return LoadedModel(
            model=model, name=self.name, version=str(mv.version), alias=self.alias,
            run_id=mv.run_id, dataset_version=mv.tags.get("dataset_version"),
            source="mlflow", profile=profile, loaded_at=time.time())


def to_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)[FEATURES].astype(float)


class ModelStore:
    def __init__(self, source: ModelSource):
        self.source = source
        self.current: LoadedModel | None = None
        self.last_error: str | None = None
        self._lock = threading.Lock()

    @staticmethod
    def _predict(lm: LoadedModel, X: pd.DataFrame) -> np.ndarray:
        y = np.asarray(lm.model.predict(X[FEATURES]), dtype=float)
        if not np.isfinite(y).all():
            raise ModelLoadError("model produced non-finite output")
        return np.clip(y, 0.0, None)  # CO concentration cannot be negative

    def load(self) -> bool:
        """Load from source; keep the previous model if anything fails."""
        try:
            new = self.source.load()
            self._predict(new, to_frame([PRESETS["Typical"]]))  # readiness prediction check
        except Exception as e:  # noqa: BLE001
            self.last_error = str(e)
            log.error("model_load_failed", error=str(e),
                      kept_version=self.current.version if self.current else None)
            return False
        with self._lock:
            self.current = new
            self.last_error = None
        log.info("model_loaded", model_name=new.name, model_version=new.version, source=new.source)
        return True

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, LoadedModel]:
        """Returns predictions and the exact model object that produced them."""
        lm = self.current
        if lm is None:
            raise ModelLoadError("no model loaded")
        return self._predict(lm, X), lm

    def ready(self) -> tuple[bool, str]:
        lm = self.current
        if lm is None:
            return False, self.last_error or "model not loaded"
        try:
            self._predict(lm, to_frame([PRESETS["Typical"]]))
        except Exception as e:  # noqa: BLE001
            return False, f"prediction check failed: {e}"
        return True, "ok"
