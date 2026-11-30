import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import structlog
from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.middleware.sessions import SessionMiddleware

from app.auth import RateLimiter, api_key_ok, hash_password, verify_password
from app.config import Settings
from app.drift import DriftMonitor
from app.logging_conf import configure_logging
from app.metrics import Metrics
from app.model_store import LocalSource, MlflowSource, ModelLoadError, ModelStore, to_frame
from app.schemas import LabelRequest, PredictRequest
from common.config import FEATURES, PRESETS, RANGES, UNITS

BASE = Path(__file__).parent
log = structlog.get_logger()
HISTORY_MAX = 5000
LOGIN_MAX_FAILURES, LOGIN_WINDOW = 5, 300
PREDICT_LIMIT, PREDICT_WINDOW = 120, 60


class _NoSource:
    def load(self):
        raise ModelLoadError("no model source configured (set MLFLOW_TRACKING_URI or LOCAL_MODEL_DIR)")


def create_app(settings: Settings | None = None, source=None) -> FastAPI:
    settings = settings or Settings.from_env()
    configure_logging(settings.log_level)
    metrics = Metrics()
    metrics.drift_threshold.set(settings.drift_threshold)
    drift = DriftMonitor()
    limiter = RateLimiter()
    history: OrderedDict[str, dict] = OrderedDict()
    templates = Jinja2Templates(directory=str(BASE / "templates"))
    dummy_hash = hash_password("not-a-real-password")

    if source is None:
        if settings.local_model_dir:
            source = LocalSource(settings.local_model_dir)
        elif settings.mlflow_tracking_uri:
            source = MlflowSource(settings.mlflow_tracking_uri, settings.model_name,
                                  settings.model_alias)
        else:
            source = _NoSource()
    store = ModelStore(source)

    def refresh_model() -> bool:
        before = store.current.version if store.current else None
        ok = store.load()
        lm = store.current
        if ok and lm and (lm.version != before or before is None):
            metrics.model_info.clear()
            metrics.model_info.labels(lm.name, lm.version).set(1)
            drift.reset(lm.profile)  # new model -> new reference profile, fresh window
            metrics.feature_drift.set(0)
        return ok

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        refresh_model()
        yield

    app = FastAPI(title="EmissionLens AI", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        SessionMiddleware, secret_key=settings.session_secret, same_site="lax",
        https_only=settings.session_https_only, max_age=8 * 3600, session_cookie="el_session")
    app.state.store, app.state.metrics, app.state.drift = store, metrics, drift
    app.state.settings, app.state.history = settings, history

    # ---------- auth helpers ----------
    def get_user(request: Request) -> dict | None:
        if not settings.auth_enabled:
            return {"name": "anonymous", "role": "admin"}
        if api_key_ok(request.headers.get("x-api-key"), settings.api_key):
            return {"name": "api-key", "role": "admin"}
        return request.session.get("user")

    def require(role: str):
        def dep(request: Request) -> dict:
            user = get_user(request)
            if not user:
                raise HTTPException(401, "authentication required")
            if role == "admin" and user["role"] != "admin":
                log.warning("admin_denied", user=user["name"], path=request.url.path)
                raise HTTPException(403, "admin role required")
            return user
        return dep

    def client_ip(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    # ---------- middleware / errors ----------
    @app.middleware("http")
    async def observe(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=rid)
        request.state.log_extra = {}
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001
            log.exception("unhandled_error", path=request.url.path)
            response = JSONResponse({"detail": "internal server error"}, status_code=500)
        dur = time.perf_counter() - start
        route = request.scope.get("route")
        path = route.path if route else "unmatched"
        metrics.requests.labels(request.method, path, str(response.status_code)).inc()
        metrics.latency.labels(path).observe(dur)
        response.headers["X-Request-ID"] = rid
        lm = store.current
        log.info("request", method=request.method, path=request.url.path,
                 status=response.status_code, duration_ms=round(dur * 1000, 2),
                 model_version=lm.version if lm else None, **request.state.log_extra)
        return response

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(request: Request, exc: RequestValidationError):
        errs = exc.errors()
        metrics.input_errors.inc()
        request.state.log_extra = {
            "feature_count": len(FEATURES),
            "missing_count": sum(1 for e in errs if e["type"] == "missing"),
            "error_count": len(errs),
        }
        detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in errs]
        return JSONResponse({"detail": detail}, status_code=422)

    # ---------- ops endpoints ----------
    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        ok, reason = store.ready()
        if not ok:
            return JSONResponse({"status": "not ready", "reason": reason}, status_code=503)
        return {"status": "ready", "model_version": store.current.version}

    @app.get("/model-info")
    def model_info():
        lm = store.current
        if lm is None:
            return JSONResponse({"loaded": False, "error": store.last_error}, status_code=503)
        return {"loaded": True, "model_name": lm.name, "model_version": lm.version,
                "alias": lm.alias, "source": lm.source, "run_id": lm.run_id,
                "dataset_version": lm.dataset_version, "has_training_profile": bool(lm.profile),
                "loaded_at": lm.loaded_at}

    @app.get("/metrics")
    def metrics_endpoint(request: Request):
        if settings.metrics_token:
            expected = f"Bearer {settings.metrics_token}"
            if not api_key_ok(request.headers.get("authorization"), expected):
                raise HTTPException(401, "metrics token required")
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    # ---------- prediction ----------
    @app.post("/predict")
    def predict(payload: PredictRequest, request: Request, user: dict = Depends(require("operator"))):
        if not limiter.allow(f"predict:{user['name']}:{client_ip(request)}",
                             PREDICT_LIMIT, PREDICT_WINDOW):
            raise HTTPException(429, "rate limit exceeded")
        if settings.enable_fault_injection and request.headers.get("x-inject-fault") == "1":
            log.error("injected_fault")
            raise HTTPException(500, "injected fault (staging test)")
        ok, reason = store.ready()
        if not ok:
            raise HTTPException(503, f"model not ready: {reason}")

        row = payload.model_dump()
        y, lm = store.predict(to_frame([row]))
        co = float(y[0])
        pid = uuid.uuid4().hex
        history[pid] = {"time": time.time(), "version": lm.version, "co": co, "label": None}
        if len(history) > HISTORY_MAX:
            history.popitem(last=False)

        metrics.predictions.labels(lm.version).inc()
        metrics.co_estimate.observe(co)
        new_drift = drift.add(row)
        if new_drift is not None:
            metrics.feature_drift.set(new_drift)
            if new_drift >= settings.drift_threshold:
                log.warning("feature_drift_high", drift=round(new_drift, 4),
                            threshold=settings.drift_threshold, model_version=lm.version)
        request.state.log_extra = {
            "prediction_id": pid, "co_estimate": round(co, 4), "feature_count": len(FEATURES),
            "missing_count": 0}
        return {"prediction_id": pid, "co_mg_m3": round(co, 4), "unit": "mg/m³",
                "model_name": lm.name, "model_version": lm.version}

    def perf_by_version() -> dict[str, dict]:
        groups: dict[str, list[tuple[float, float]]] = {}
        for rec in history.values():
            if rec["label"] is not None:
                groups.setdefault(rec["version"], []).append((rec["co"], rec["label"]))
        out = {}
        for ver, pairs in groups.items():
            err = np.array([p - t for p, t in pairs])
            out[ver] = {"n": len(pairs), "rmse": float(np.sqrt((err ** 2).mean())),
                        "mae": float(np.abs(err).mean())}
            metrics.rmse.labels(ver).set(out[ver]["rmse"])
            metrics.mae.labels(ver).set(out[ver]["mae"])
        return out

    @app.post("/labels")
    def add_label(body: LabelRequest, user: dict = Depends(require("operator"))):
        rec = history.get(body.prediction_id)
        if rec is None:
            raise HTTPException(404, "unknown prediction_id")
        rec["label"] = body.true_co
        perf = perf_by_version().get(rec["version"], {})
        return {"model_version": rec["version"], **perf}

    # ---------- UI / auth ----------
    @app.get("/")
    def index(request: Request):
        user = get_user(request)
        if not user:
            return RedirectResponse("/login", status_code=303)
        lm = store.current
        ctx = {
            "user": user, "auth_enabled": settings.auth_enabled, "presets": PRESETS,
            "features": [{"name": f, "unit": UNITS[f], "lo": RANGES[f][0], "hi": RANGES[f][1]}
                         for f in FEATURES],
            "model_version": lm.version if lm else None,
            "model_name": lm.name if lm else None,
        }
        return templates.TemplateResponse(request, "index.html", ctx)

    @app.get("/login")
    def login_page(request: Request):
        return templates.TemplateResponse(request, "login.html", {"error": None})

    @app.post("/login")
    def login(request: Request, username: str = Form(...), password: str = Form(...)):
        ip = client_ip(request)
        key = f"login:{ip}"
        if limiter.count(key, LOGIN_WINDOW) >= LOGIN_MAX_FAILURES:
            metrics.logins.labels("blocked").inc()
            log.warning("login_blocked", ip=ip)
            return templates.TemplateResponse(
                request, "login.html", {"error": "Too many attempts. Try again later."},
                status_code=429)
        entry = settings.users.get(username)
        ok = verify_password(password, entry[0] if entry else dummy_hash) and entry is not None
        if not ok:
            limiter.record(key)
            metrics.logins.labels("failure").inc()
            log.warning("login_failure", username=username[:64], ip=ip)
            return templates.TemplateResponse(
                request, "login.html", {"error": "Invalid username or password."}, status_code=401)
        request.session.clear()
        request.session["user"] = {"name": username, "role": entry[1]}
        limiter.clear(key)
        metrics.logins.labels("success").inc()
        log.info("login_success", username=username, role=entry[1])
        return RedirectResponse("/", status_code=303)

    @app.post("/logout")
    def logout(request: Request):
        request.session.clear()
        return RedirectResponse("/login", status_code=303)

    # ---------- admin ----------
    @app.get("/admin")
    def admin_page(request: Request, user: dict = Depends(require("admin"))):
        recent = [{"id": k, **v} for k, v in list(history.items())[-20:]][::-1]
        ctx = {
            "user": user, "info": model_info() if store.current else {},
            "ready": store.ready(), "drift": drift.value, "drift_scores": drift.scores,
            "threshold": settings.drift_threshold, "recent": recent,
            "perf": perf_by_version(), "window": len(drift.rows),
        }
        return templates.TemplateResponse(request, "admin.html", ctx)

    @app.post("/admin/reload")
    def admin_reload(user: dict = Depends(require("admin"))):
        ok = refresh_model()
        lm = store.current
        log.info("model_reload", ok=ok, user=user["name"],
                 model_version=lm.version if lm else None)
        body = {"reloaded": ok, "model_version": lm.version if lm else None,
                "error": store.last_error}
        return JSONResponse(body, status_code=200 if ok else 502)

    return app


app = create_app()
