"""Verify a running service: ready, real prediction, exact loaded model version.

--expect-version accepts a number, or 'champion' to resolve it from the MLflow registry.
Uses only the standard library (plus mlflow when expect-version=champion).
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request

SAMPLE = dict(AT=6.86, AP=1007.9, AH=96.8, AFDP=3.5, GTEP=19.66, TIT=1059.2,
              TAT=550.0, TEY=114.7, CDP=10.6)


def call(url, method="GET", body=None, key=None, timeout=30):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["X-API-Key"] = key
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers)  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def resolve_champion() -> str:
    from ml.registry import champion_version, get_client, model_name
    mv = champion_version(get_client(), model_name())
    if mv is None:
        raise SystemExit("no champion alias in registry")
    return str(mv.version)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--expect-version", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--reload", action="store_true", help="POST /admin/reload first")
    ap.add_argument("--timeout", type=int, default=300)
    a = ap.parse_args()
    base = a.url.rstrip("/")
    expect = resolve_champion() if a.expect_version == "champion" else a.expect_version

    if a.reload:
        status, body = call(f"{base}/admin/reload", "POST", key=a.api_key)
        print("reload:", status, body)
        if status != 200:
            return 1

    deadline, ready = time.time() + a.timeout, False
    while time.time() < deadline:
        try:
            status, body = call(f"{base}/ready")
            if status == 200:
                ready = True
                break
            print("not ready yet:", status, body)
        except Exception as e:  # noqa: BLE001
            print("waiting:", e)
        time.sleep(5)
    if not ready:
        print("FAIL: service never became ready")
        return 1

    status, info = call(f"{base}/model-info")
    if status != 200 or (expect and str(info.get("model_version")) != str(expect)):
        print(f"FAIL: model-info status={status} loaded={info.get('model_version')} expected={expect}")
        return 1

    status, pred = call(f"{base}/predict", "POST", SAMPLE, key=a.api_key)
    co = pred.get("co_mg_m3")
    if status != 200 or co is None or co < 0 or str(pred.get("model_version")) != str(info["model_version"]):
        print("FAIL: prediction check", status, pred)
        return 1
    print(f"OK: version {info['model_version']} predicted CO={co} mg/m3")
    return 0


if __name__ == "__main__":
    sys.exit(main())
