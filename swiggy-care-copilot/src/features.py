"""Part A: feature engineering on the cleaned order table.

Run from the repository root:  python -m src.features
"""
import numpy as np
import pandas as pd

DISTANCE_EDGES = [0, 2, 4, 6, 9, np.inf]
DISTANCE_LABELS = ["0-2 km", "2-4 km", "4-6 km", "6-9 km", "9+ km"]
MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}

# Fixed category lists, so that a single order gets the same one-hot columns as the full table.
NOMINAL_CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a new table with the engineered features added. No scaling is done here."""
    out = df.copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format="ISO8601")

    out["order_month"] = out["order_date"].dt.month
    out["order_dayofweek"] = out["order_date"].dt.dayofweek  # Monday = 0
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    out["distance_band"] = pd.cut(out["delivery_distance_km"], bins=DISTANCE_EDGES,
                                  labels=DISTANCE_LABELS, include_lowest=True)

    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_ORDER)
    if out["membership_level_code"].isna().any():
        raise ValueError("unknown membership_level")

    for column, categories in NOMINAL_CATEGORIES.items():
        unknown = set(out[column]) - set(categories)
        if unknown:
            raise ValueError(f"unknown {column}: {sorted(map(str, unknown))}")
        for category in categories:
            out[f"{column}_{category}"] = (out[column] == category).astype(int)

    return out


def main() -> None:
    orders = pd.read_csv("data/processed/orders_clean.csv")
    features = build_features(orders)
    features.to_csv("data/processed/orders_features.csv", index=False)
    print("features", features.shape, "| missing distance_band:", int(features["distance_band"].isna().sum()))


if __name__ == "__main__":
    main()
