import os
from dataclasses import dataclass, field

from common.config import DEFAULT_MODEL_NAME, DRIFT_THRESHOLD


def _bool(v: str | None, default=False) -> bool:
    return default if v is None else v.strip().lower() in {"1", "true", "yes", "on"}


def parse_users(raw: str) -> dict[str, tuple[str, str]]:
    """'alice:<bcrypt>:admin,guest:<bcrypt>:operator' -> {name: (hash, role)}"""
    users = {}
    for item in filter(None, (s.strip() for s in raw.split(","))):
        name, pw_hash, role = item.split(":")
        if role not in {"operator", "admin"}:
            raise ValueError(f"invalid role for {name}: {role}")
        users[name] = (pw_hash, role)
    return users


@dataclass
class Settings:
    model_name: str = DEFAULT_MODEL_NAME
    model_alias: str = "champion"
    mlflow_tracking_uri: str | None = None
    local_model_dir: str | None = None
    auth_enabled: bool = False
    session_secret: str = "dev-only-secret"
    session_https_only: bool = False
    users: dict = field(default_factory=dict)
    api_key: str | None = None
    metrics_token: str | None = None
    enable_fault_injection: bool = False
    log_level: str = "INFO"
    drift_threshold: float = DRIFT_THRESHOLD

    @classmethod
    def from_env(cls) -> "Settings":
        e = os.environ.get
        return cls(
            model_name=e("MODEL_NAME", DEFAULT_MODEL_NAME),
            model_alias=e("MODEL_ALIAS", "champion"),
            mlflow_tracking_uri=e("MLFLOW_TRACKING_URI") or None,
            local_model_dir=e("LOCAL_MODEL_DIR") or None,
            auth_enabled=_bool(e("AUTH_ENABLED"), False),
            session_secret=e("SESSION_SECRET", "dev-only-secret"),
            session_https_only=_bool(e("SESSION_HTTPS_ONLY"), False),
            users=parse_users(e("AUTH_USERS", "")),
            api_key=e("API_KEY") or None,
            metrics_token=e("METRICS_TOKEN") or None,
            enable_fault_injection=_bool(e("ENABLE_FAULT_INJECTION"), False),
            log_level=e("LOG_LEVEL", "INFO").upper(),
            drift_threshold=float(e("DRIFT_THRESHOLD", DRIFT_THRESHOLD)),
        )
