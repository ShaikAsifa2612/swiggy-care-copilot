"""Part F: start the API locally, send real requests, time both prediction modes, write docs/api_log.md.

Run:  python -m src.make_api_log
"""
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

from src.predict import load_model, predict_batch, predict_one

BASE = "http://127.0.0.1:8000"
COMMAND = "uvicorn app:app --host 127.0.0.1 --port 8000"


def call(path: str, payload=None) -> tuple:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            status, body = response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        status, body = error.code, json.loads(error.read())
    return status, body, 1000 * (time.perf_counter() - start)


def main() -> None:
    orders = pd.read_csv("data/processed/orders_clean.csv").drop(columns="refund_requested")
    records = json.loads(orders.head(100).to_json(orient="records"))
    server = subprocess.Popen([sys.executable, "-m", *COMMAND.split()])
    try:
        for _ in range(120):
            try:
                health = call("/health")
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise SystemExit("server did not start")
        requests = {
            "/predict-risk": [records[0], records[1], {**records[2], "items_count": -1}],
            "/triage": [{"text": "my order has not arrived and it is late"},
                        {"text": "money got debited but the order was not confirmed"}, {"text": "   "}],
            "/ask": [{"message": "ORD000266 was delivered so late, what do I get?", "session_id": "s1"},
                     {"message": "How long does a card refund take?", "session_id": "s1"},
                     {"message": "Hello"}],
        }
        parts = [f"# API log\n\nStart command (from the repository root):\n\n```\n{COMMAND}\n```\n\n"
                 f"GET /health -> {health[0]} `{json.dumps(health[1])}` ({health[2]:.1f} ms)\n\n"
                 "The first call to an endpoint can be slower because models load on first use.\n"]
        for path, payloads in requests.items():
            parts.append(f"\n## POST {path}\n")
            for number, payload in enumerate(payloads, 1):
                status, body, ms = call(path, payload)
                label = "valid request" if status == 200 else "invalid request, rejected"
                parts.append(f"\n### Call {number}: {label} (HTTP {status}, {ms:.1f} ms)\n\n"
                             f"Request\n```json\n{json.dumps(payload)}\n```\nResponse\n```json\n{json.dumps(body)}\n```\n")
    finally:
        server.terminate()
        server.wait()

    load_model("v2")
    predict_one(records[0])  # warm up
    start = time.perf_counter()
    for record in records:
        predict_one(record)
    one = (time.perf_counter() - start) / len(records)
    start = time.perf_counter()
    batch = predict_batch("data/processed/orders_clean.csv", "data/processed/predictions.csv")
    total = time.perf_counter() - start
    difference = max(abs(predict_one(records[i]) - batch["risk_probability"].iloc[i]) for i in range(20))
    assert difference <= 1e-9

    table = pd.DataFrame([
        {"mode": "predict_one (mean of 100 calls)", "total time (ms)": 1000 * one * 100, "per order (ms)": 1000 * one},
        {"mode": f"predict_batch ({len(batch)} orders)", "total time (ms)": 1000 * total,
         "per order (ms)": 1000 * total / len(batch)}])
    parts.append(f"""
## Batch versus real-time prediction

{table.to_markdown(index=False, floatfmt='.3f')}

Largest difference between the two modes over 20 orders: {difference:.1e}.

- Batch suits the nightly list of orders to check proactively: many orders at once, no one waiting, and a far lower cost per order.
- Real-time suits a live chat or a single order just delivered: one customer is waiting and needs the score immediately.
- Both use the same feature code and model file, so the two modes give the same probability.
""")
    with open("docs/api_log.md", "w") as f:
        f.write("".join(parts))
    print("wrote docs/api_log.md")


if __name__ == "__main__":
    main()
