"""Temporary synthetic prediction service for local Docker and PR smoke checks."""
import json
import logging
import math
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.logging_conf import configure_logging
from common.config import FEATURES, SMOKE_INPUT

log = logging.getLogger(__name__)


def predict_sample(model, sample: dict[str, float]) -> float:
    estimate = float(model.predict(pd.DataFrame([sample], columns=FEATURES))[0])
    if not math.isfinite(estimate):
        raise ValueError("synthetic fixture returned a nonfinite prediction")
    return max(0.0, estimate)


@asynccontextmanager
async def lifespan(service: FastAPI):
    configure_logging(os.getenv("LOG_LEVEL", "INFO"))
    service.state.fixture = None
    directory = os.getenv("LOCAL_MODEL_DIR")
    if os.getenv("APP_ENV") == "test" and directory:
        fixture_dir = Path(directory)
        try:
            metadata = json.loads((fixture_dir / "model-meta.json").read_text(encoding="utf-8"))
            version = metadata["version"]
            if metadata.get("dataset_version") != "synthetic" or not isinstance(version, str) or not version:
                raise ValueError("missing synthetic fixture metadata")
            # joblib artifacts must come from the trusted local generator.
            model = joblib.load(fixture_dir / "model.joblib")
            predict_sample(model, SMOKE_INPUT)
        except Exception:
            log.exception("Could not start the synthetic fixture")
        else:
            service.state.fixture = (model, version)
            log.info("Loaded synthetic fixture version %s", version)
    yield


app = FastAPI(
    title="EmissionLens CI smoke fixture",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


def loaded_fixture() -> tuple:
    if app.state.fixture is None:
        raise HTTPException(503, "Synthetic fixture unavailable. Enable test mode and mount the fixture.")
    return app.state.fixture


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict[str, str]:
    _, version = loaded_fixture()
    return {"status": "ready", "model_version": version}


@app.get("/model-info")
def model_info() -> dict[str, str]:
    _, version = loaded_fixture()
    return {"source": "synthetic", "model_version": version}


@app.post("/predict")
def predict(sample: dict[str, float]) -> dict[str, str | float]:
    model, version = loaded_fixture()
    if sample != SMOKE_INPUT:
        raise HTTPException(400, "The fixture accepts the documented synthetic smoke input.")
    return {
        "prediction_id": uuid.uuid4().hex,
        "co_mg_m3": predict_sample(model, sample),
        "unit": "mg/m³",
        "model_version": version,
    }
