from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class Metrics:
    """Per-app registry so tests can create many apps without duplicate-metric errors."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "http_requests_total", "HTTP requests", ["method", "path", "status"], registry=r)
        self.latency = Histogram(
            "http_request_duration_seconds", "Request latency", ["path"], registry=r)
        self.predictions = Counter(
            "predictions_total", "Predictions served", ["model_version"], registry=r)
        self.model_info = Gauge(
            "model_info", "Loaded model (value 1)", ["model_name", "model_version"], registry=r)
        self.feature_drift = Gauge(
            "feature_drift", "Max feature total-variation distance vs training", registry=r)
        self.drift_threshold = Gauge("feature_drift_threshold", "Drift alert threshold", registry=r)
        self.co_estimate = Histogram(
            "co_estimate_mg_m3", "Predicted CO distribution",
            buckets=(0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10, 20, 50), registry=r)
        self.input_errors = Counter("input_errors_total", "Rejected inputs (4xx)", registry=r)
        self.logins = Counter("login_attempts_total", "Login attempts", ["result"], registry=r)
        self.rmse = Gauge("model_rmse", "RMSE on labelled predictions", ["model_version"], registry=r)
        self.mae = Gauge("model_mae", "MAE on labelled predictions", ["model_version"], registry=r)
