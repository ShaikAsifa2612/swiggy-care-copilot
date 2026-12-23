"""Parts B and F: load a saved model and score one order or a whole file.

Run:  python -m src.predict
"""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.features import build_features

# Cheapest threshold in the cost table of docs/modelling_report.md (checked by src/train.py).
RISK_THRESHOLD = 0.2

SEGMENTS_PATH = "data/processed/customer_segments.csv"
SEGMENTER_PATH = "models/segmenter.pkl"


@lru_cache(maxsize=None)
def load_model(version: str = "v2") -> dict:
    """Return the saved bundle {model, columns, ...} for 'v1' or 'v2'."""
    if version not in ("v1", "v2"):
        raise ValueError("version must be 'v1' or 'v2'")
    return joblib.load(f"models/model_{version}.pkl")


@lru_cache(maxsize=None)
def _segment_lookup() -> dict:
    table = pd.read_csv(SEGMENTS_PATH)
    return dict(zip(table["customer_id"], table["segment"]))


def add_segment(features: pd.DataFrame) -> pd.DataFrame:
    """Look up each customer's segment; unknown customers are assigned by the saved K-Means."""
    out = features.copy()
    out["segment"] = out["customer_id"].map(_segment_lookup())
    unknown = out["segment"].isna()
    if unknown.any():
        segmenter = joblib.load(SEGMENTER_PATH)
        x = segmenter["scaler"].transform(out.loc[unknown, segmenter["columns"]])
        out.loc[unknown, "segment"] = segmenter["kmeans"].predict(x)
    out["segment"] = out["segment"].astype(int)
    return out


def model_matrix(table: pd.DataFrame, columns: list) -> pd.DataFrame:
    """One-hot encode segment and return the model's input columns in order."""
    out = table.copy()
    for column in columns:
        if column.startswith("segment_"):
            out[column] = (out["segment"] == int(column.split("_")[1])).astype(int)
    return out[columns].astype(float)


def _probabilities(orders: pd.DataFrame, version: str) -> np.ndarray:
    bundle = load_model(version)
    orders = orders.copy()
    if "is_high_value_order" not in orders.columns:
        low, high = bundle["value_fences"]
        orders["is_high_value_order"] = (orders["order_value_inr"] < low) | (orders["order_value_inr"] > high)
    table = add_segment(build_features(orders))
    return bundle["model"].predict_proba(model_matrix(table, bundle["columns"]))[:, 1]


def predict_one(order_dict: dict, version: str = "v2") -> float:
    """Refund probability of a single cleaned order."""
    return float(_probabilities(pd.DataFrame([order_dict]), version)[0])


def predict_batch(input_csv: str, output_csv: str, version: str = "v2") -> pd.DataFrame:
    """Score a file of cleaned orders, write the result and return it (full precision)."""
    orders = pd.read_csv(input_csv)
    probability = _probabilities(orders, version)
    result = pd.DataFrame({"order_id": orders["order_id"], "risk_probability": probability,
                           "risk_flag": probability >= RISK_THRESHOLD})
    result.to_csv(output_csv, index=False)
    return result


def main() -> None:
    result = predict_batch("data/processed/orders_clean.csv", "data/processed/predictions.csv")
    print("scored", len(result), "orders | flagged", int(result["risk_flag"].sum()))


if __name__ == "__main__":
    main()
