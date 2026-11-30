"""Generate the Grafana dashboard JSON and the three alert rules (committed outputs)."""
import json
from pathlib import Path

import yaml

OUT = Path(__file__).parent / "grafana"
DS = {"type": "prometheus", "uid": "prometheus"}


def panel(pid, title, exprs, x, y, kind="timeseries", unit=None, w=12, h=8):
    targets = [{"refId": chr(65 + i), "expr": e, "legendFormat": lg, "datasource": DS}
               for i, (e, lg) in enumerate(exprs)]
    p = {"id": pid, "type": kind, "title": title, "datasource": DS, "targets": targets,
         "gridPos": {"x": x, "y": y, "w": w, "h": h}, "fieldConfig": {"defaults": {}, "overrides": []}}
    if unit:
        p["fieldConfig"]["defaults"]["unit"] = unit
    return p


PRED = 'path="/predict"'
panels = [
    panel(1, "Request rate (/predict)", [(f"sum(rate(http_requests_total{{{PRED}}}[1m]))", "req/s")], 0, 0, unit="reqps"),
    panel(2, "5xx error rate % (/predict)", [(
        f'100 * sum(rate(http_requests_total{{{PRED},status=~"5.."}}[2m])) / sum(rate(http_requests_total{{{PRED}}}[2m]))',
        "5xx %")], 12, 0, unit="percent"),
    panel(3, "P95 latency (/predict)", [(
        f"histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket{{{PRED}}}[5m])))",
        "p95")], 0, 8, unit="s"),
    panel(4, "CO estimate distribution (p50 / p95)", [
        ("histogram_quantile(0.5, sum by (le) (rate(co_estimate_mg_m3_bucket[5m])))", "p50"),
        ("histogram_quantile(0.95, sum by (le) (rate(co_estimate_mg_m3_bucket[5m])))", "p95")],
        12, 8, unit="none"),
    panel(5, "Feature drift vs threshold", [("feature_drift", "drift (max TVD)"),
                                            ("feature_drift_threshold", "threshold")], 0, 16),
    panel(6, "Current model version", [("model_info", "v{{model_version}}")], 12, 16, kind="stat", w=6),
    panel(7, "RMSE by version (labelled)", [("model_rmse", "v{{model_version}}")], 18, 16, w=6),
    panel(8, "Login attempts", [("sum by (result) (increase(login_attempts_total[5m]))", "{{result}}")],
          0, 24),
    panel(9, "Rejected inputs (4xx)", [("increase(input_errors_total[5m])", "errors")], 12, 24),
]
dashboard = {"uid": "emissionlens", "title": "EmissionLens API", "schemaVersion": 39, "version": 1,
             "refresh": "10s", "time": {"from": "now-30m", "to": "now"}, "panels": panels}
(OUT / "dashboards" / "emissionlens.json").write_text(json.dumps(dashboard, indent=2))


def rule(uid, title, expr, evaluator, params, for_, summary, no_data):
    expr_ds = {"type": "__expr__", "uid": "__expr__"}
    return {
        "uid": uid, "title": title, "condition": "C", "for": for_,
        "noDataState": no_data, "execErrState": "Error",
        "annotations": {"summary": summary,
                        "runbook": "See DEPLOYMENT.md#alert-runbook"},
        "labels": {"severity": "critical" if uid == "el-api-down" else "warning"},
        "data": [
            {"refId": "A", "relativeTimeRange": {"from": 300, "to": 0}, "datasourceUid": "prometheus",
             "model": {"refId": "A", "expr": expr, "instant": True, "datasource": DS}},
            {"refId": "B", "datasourceUid": "__expr__",
             "model": {"refId": "B", "type": "reduce", "expression": "A", "reducer": "last",
                       "datasource": expr_ds}},
            {"refId": "C", "datasourceUid": "__expr__",
             "model": {"refId": "C", "type": "threshold", "expression": "B", "datasource": expr_ds,
                       "conditions": [{"evaluator": {"type": evaluator, "params": params}}]}},
        ],
    }


rules = {"apiVersion": 1, "groups": [{
    "orgId": 1, "name": "emissionlens", "folder": "EmissionLens", "interval": "1m",
    "rules": [
        rule("el-api-down", "API down", 'min(up{job="emissionlens-api"})', "lt", [1], "1m",
             "EmissionLens API has been down for 1 minute", "Alerting"),
        rule("el-high-5xx", "High error rate",
             f'100 * sum(rate(http_requests_total{{{PRED},status=~"5.."}}[2m])) / sum(rate(http_requests_total{{{PRED}}}[2m]))',
             "gt", [5], "2m", "More than 5% of /predict requests return 5xx", "OK"),
        rule("el-feature-drift", "Feature drift", "max(feature_drift)", "gt", [0.199999], "2m",
             "Feature drift >= 0.20 versus the champion training profile. Investigate; do not auto-promote.",
             "OK"),
    ]}]}
(OUT / "provisioning" / "alerting" / "alert-rules.yml").write_text(yaml.safe_dump(rules, sort_keys=False))
print("generated dashboard + alert rules")
