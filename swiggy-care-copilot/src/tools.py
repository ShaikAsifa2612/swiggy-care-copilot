"""Part E: the four tools the agent can call. Each returns a dictionary."""
import re
from functools import lru_cache

import pandas as pd

from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDER_ID = re.compile(r"ORD\d{6}")


@lru_cache(maxsize=1)
def _orders() -> pd.DataFrame:
    return pd.read_csv("data/processed/orders_clean.csv").set_index("order_id", drop=False)


def _row(order_id: str) -> tuple:
    """(row, None) or (None, error message)."""
    if not isinstance(order_id, str) or not ORDER_ID.fullmatch(order_id):
        return None, "malformed order ID: expected ORD followed by six digits"
    if order_id not in _orders().index:
        return None, "order not found"
    return _orders().loc[order_id].to_dict(), None


def get_order_details(order_id: str) -> dict:
    """Look up one order and return its main delivery and payment facts."""
    row, error = _row(order_id)
    if error:
        return {"error": error}
    return {"order_id": order_id, "city": row["city"], "payment_mode": row["payment_mode"],
            "promised_eta_min": int(row["promised_eta_min"]), "actual_delivery_min": int(row["actual_delivery_min"]),
            "delay_min": int(row["actual_delivery_min"] - row["promised_eta_min"]),
            "order_value_inr": int(row["order_value_inr"]), "membership_level": row["membership_level"]}


def check_delay_compensation(order_id: str) -> dict:
    """Policy P01: 60+ minutes late gives INR 100, 30+ gives INR 50, otherwise INR 0."""
    details = get_order_details(order_id)
    if "error" in details:
        return details
    delay = details["delay_min"]
    amount = 100 if delay >= 60 else 50 if delay >= 30 else 0
    return {"order_id": order_id, "delay_min": delay, "compensation_inr": amount, "policy_id": "P01"}


def predict_refund_risk(order_id: str) -> dict:
    """Refund probability from model_v2 and whether it reaches RISK_THRESHOLD."""
    row, error = _row(order_id)
    if error:
        return {"error": error}
    row.pop("refund_requested", None)
    probability = predict_one(row)
    return {"order_id": order_id, "risk_probability": round(probability, 4),
            "high_risk": probability >= RISK_THRESHOLD}


def search_policy(query: str) -> dict:
    """Top-3 policy sections for a question."""
    return {"results": [{"chunk_id": c["chunk_id"], "text": c["text"], "score": round(c["score"], 4)}
                        for c in retrieve(query, k=3)]}
