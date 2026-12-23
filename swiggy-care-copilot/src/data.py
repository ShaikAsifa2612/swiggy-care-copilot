"""Part A: reading, auditing, exploring and cleaning the data.

Run from the repository root:  python -m src.data
Writes docs/data_audit.md, docs/eda_findings.md and data/processed/orders_clean.csv.
"""
import platform

import numpy as np
import pandas as pd

from src.features import DISTANCE_EDGES, DISTANCE_LABELS, MEMBERSHIP_ORDER

EDA_COLUMNS = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]


def read_orders(path: str) -> pd.DataFrame:
    """Read an orders CSV file."""
    return pd.read_csv(path)


def read_tickets(path: str) -> pd.DataFrame:
    """Read a tickets CSV file."""
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict:
    """Shape, data types, missing counts, duplicate rows and numeric summary."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe(include="number"),
    }


def iqr_fences(series: pd.Series) -> tuple:
    """Lower and upper 1.5 x IQR fences."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, parse dates, fill missing values and flag high-value orders."""
    out = df.drop_duplicates(keep="first").reset_index(drop=True)
    out["order_date"] = pd.to_datetime(out["order_date"], format="%d-%m-%Y")
    for column in ["restaurant_rating", "customer_age"]:
        out[column] = out[column].fillna(out[column].median())
    low, high = iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (out["order_value_inr"] < low) | (out["order_value_inr"] > high)
    return out


def _table(frame: pd.DataFrame, index: bool = False) -> str:
    return frame.to_markdown(index=index)


def write_audit(raw: pd.DataFrame, clean: pd.DataFrame, path: str) -> None:
    audit = audit_orders(raw)
    unique = raw.drop_duplicates()
    columns = pd.DataFrame({"column": raw.columns,
                            "dtype": audit["dtypes"].values,
                            "missing (raw)": audit["missing"].values,
                            "missing (after removing duplicates)": unique.isna().sum().values})
    describe = audit["describe"].round(2).T.reset_index().rename(columns={"index": "column"})
    low, high = iqr_fences(unique["order_value_inr"])
    flagged = int(clean["is_high_value_order"].sum())
    bands = ", ".join(DISTANCE_LABELS)
    edges = ", ".join(str(e) for e in DISTANCE_EDGES)
    order = " < ".join(MEMBERSHIP_ORDER)

    text = f"""# Data audit: raw orders

Versions used for this run: Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}.

## Shape and duplicates

| item | value |
|:--|--:|
| rows | {audit['shape'][0]} |
| columns | {audit['shape'][1]} |
| fully duplicated rows | {audit['duplicate_rows']} |
| rows after removing duplicates | {len(unique)} |
| distinct customers | {unique['customer_id'].nunique()} |
| orders with refund_requested = 1 | {int(unique['refund_requested'].sum())} ({100 * unique['refund_requested'].mean():.3f}%) |

## Data types and missing values

{_table(columns)}

## describe() of numeric columns (raw file)

{_table(describe)}

## Cleaning choices

**Duplicates.** The {audit['duplicate_rows']} rows are exact copies, so the first occurrence is kept. Keeping them would count some orders twice and could put the same order in both the train and test sets.

**order_date.** Parsed with the explicit format `%d-%m-%Y`, so that day and month cannot be swapped.

**restaurant_rating.** Missing values are filled with the median, {unique['restaurant_rating'].median():.1f}. Ratings are bounded (2.5 to 5.0) and the median is a typical real rating that is not pulled by the ends of the range.

**customer_age.** Missing values are filled with the median, {unique['customer_age'].median():.0f}. The median is a whole, plausible age and is robust to the shape of the distribution.

**High order values.** `is_high_value_order` marks values below {low:.1f} or above {high:.1f} INR (1.5 x IQR rule): {flagged} orders ({100 * flagged / len(clean):.1f}%). They are flagged and not deleted. Large orders are plausible business events, they may carry a different refund risk, and deleting about a tenth of the orders would bias the data.

## Feature choices

**distance_band.** Bin edges (km): {edges}; labels: {bands}. Intervals include their right edge and the first also includes 0. The last band is open-ended, so every distance lands in a band.

**membership_level_code.** Explicit mapping {order} to 0, 1, 2. An alphabetical encoding would give Basic = 0, Gold = 1, Silver = 2, which puts Gold below Silver. A model would then read a false ranking of the membership levels.

**Scaling.** `build_features` does not scale. The modelling scaler in Part B is fitted on the training part only, so that the mean and spread of the test set do not leak into training. Known simplification: the cleaning statistics (medians, IQR fences) here and the segmentation statistics in Part B are computed on all rows, as the brief specifies.
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def write_eda(raw: pd.DataFrame, path: str) -> None:
    df = raw.drop_duplicates()
    summary, outliers = [], []
    for column in EDA_COLUMNS:
        s = df[column].dropna()
        q = s.quantile([0, 0.25, 0.5, 0.75, 1]).values
        summary.append([column, *q.round(2), round(s.skew(), 2)])
        low, high = iqr_fences(s)
        outliers.append([column, round(low, 2), round(high, 2), int((s < low).sum()), int((s > high).sum()),
                         int(((s < low) | (s > high)).sum())])
    summary = pd.DataFrame(summary, columns=["column", "min", "Q1", "median", "Q3", "max", "skewness"])
    outliers = pd.DataFrame(outliers, columns=["column", "lower fence", "upper fence", "below", "above", "total outliers"])
    skewed = summary.loc[summary["skewness"].abs().idxmax()]

    corr = df.select_dtypes("number").corr()["refund_requested"].drop("refund_requested")
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index)
    corr = corr.round(4).rename_axis("column").reset_index(name="correlation")

    rates = []
    for column in ["city_tier", "payment_mode", "weather"]:
        g = df.groupby(column)["refund_requested"].agg(["size", "sum", "mean"]).reset_index()
        g["mean"] = (100 * g["mean"]).round(2)
        g.columns = [column, "orders", "refunds", "refund rate (%)"]
        rates.append(f"### By {column}\n\n{_table(g)}")

    text = f"""# EDA findings

All figures use the {len(df)} unique orders, before any missing value is filled.

## (a) Five-number summary

{_table(summary)}

Most skewed: **{skewed['column']}** (skewness {skewed['skewness']}), because a few very large values, including the injected extreme orders, stretch its right tail far beyond Q3.

## (b) Outliers by the 1.5 x IQR rule

{_table(outliers)}

## (c) Correlation with refund_requested, sorted by absolute value

{_table(corr)}

The strongest is {corr.iloc[0, 0]} ({corr.iloc[0, 1]}). Correlation measures only a linear link with one column at a time.

## (d) Refund rate by group

{(chr(10) * 2).join(rates)}
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main() -> None:
    raw = read_orders("data/raw/orders.csv")
    clean = clean_orders(raw)
    write_audit(raw, clean, "docs/data_audit.md")
    write_eda(raw, "docs/eda_findings.md")
    clean.to_csv("data/processed/orders_clean.csv", index=False)
    print("clean", clean.shape, "| missing:", int(clean.isna().sum().sum()),
          "| duplicate order_id:", int(clean["order_id"].duplicated().sum()))


if __name__ == "__main__":
    main()
