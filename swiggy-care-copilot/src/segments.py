"""Part B: customer segmentation with K-Means.

Run:  python -m src.segments
"""
import json

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEG_COLUMNS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def customer_table(orders: pd.DataFrame) -> pd.DataFrame:
    """One row per customer with the three segmentation columns."""
    return orders.groupby("customer_id", as_index=False)[SEG_COLUMNS].first()


def evaluate_k(x) -> pd.DataFrame:
    """Inertia and silhouette score for K = 2..6."""
    rows = []
    for k in range(2, 7):
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(x)
        rows.append({"K": k, "inertia": model.inertia_, "silhouette": silhouette_score(x, model.labels_)})
    return pd.DataFrame(rows)


def business_names(profile: pd.DataFrame) -> dict:
    """Name each segment from its mean order frequency, basket size and tenure."""
    names = {}
    for seg, row in profile.iterrows():
        if row["orders_last_90d"] == profile["orders_last_90d"].max():
            names[seg] = "Loyal frequent orderers"
        elif row["avg_order_value_inr"] == profile["avg_order_value_inr"].max():
            names[seg] = "High-value occasional"
        elif row["customer_tenure_days"] == profile["customer_tenure_days"].min():
            names[seg] = "New low-frequency"
        else:
            names[seg] = f"Regular group {seg}"
    return names


def main() -> None:
    orders = pd.read_csv("data/processed/orders_features.csv")
    customers = customer_table(orders)
    scaler = StandardScaler()
    x = scaler.fit_transform(customers[SEG_COLUMNS])
    scores = evaluate_k(x)
    k = int(scores.loc[scores["silhouette"].idxmax(), "K"])
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42).fit(x)
    customers["segment"] = kmeans.labels_

    joined = orders.merge(customers[["customer_id", "segment"]], on="customer_id", how="left")
    profile = customers.groupby("segment")[SEG_COLUMNS].mean()
    names = business_names(profile)
    table = profile.copy()
    table.insert(0, "customers", customers.groupby("segment").size())
    table["order refund rate (%)"] = 100 * joined.groupby("segment")["refund_requested"].mean()
    table.insert(0, "name", pd.Series(names))

    joined.to_csv("data/processed/orders_model.csv", index=False)
    customers[["customer_id", "segment"]].to_csv("data/processed/customer_segments.csv", index=False)
    joblib.dump({"scaler": scaler, "kmeans": kmeans, "columns": SEG_COLUMNS, "names": names}, "models/segmenter.pkl")
    with open("data/processed/segment_report.json", "w") as f:
        json.dump({"customers": len(customers), "k": k, "scores": scores.to_dict("records"),
                   "profile": table.round(2).reset_index().to_dict("records")}, f, indent=2)
    print(scores.round(4).to_string(index=False))
    print("chosen K =", k)
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()
