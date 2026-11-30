from pydantic import BaseModel, ConfigDict, Field, create_model

from common.config import FEATURES, RANGES

_fields = {
    f: (float, Field(strict=True, allow_inf_nan=False, ge=RANGES[f][0], le=RANGES[f][1]))
    for f in FEATURES
}
# Strict: strings are rejected; extra fields are rejected; NaN/inf are rejected.
PredictRequest = create_model("PredictRequest", __config__=ConfigDict(extra="forbid"), **_fields)


class LabelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prediction_id: str
    true_co: float = Field(strict=True, allow_inf_nan=False, ge=0)
