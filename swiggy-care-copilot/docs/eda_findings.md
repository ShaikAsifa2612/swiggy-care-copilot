# EDA findings

All figures use the 4000 unique orders, before any missing value is filled.

## (a) Five-number summary

| column               |   min |    Q1 |   median |    Q3 |   max |   skewness |
|:---------------------|------:|------:|---------:|------:|------:|-----------:|
| order_value_inr      |  95   | 245   |    311   | 429   |  8874 |      12.59 |
| delivery_distance_km |   0.4 |   2.4 |      3.7 |   5.4 |    14 |       1.06 |
| actual_delivery_min  |  13   |  39   |     49   |  59   |   290 |       2.6  |
| restaurant_rating    |   2.5 |   3.7 |      4.1 |   4.4 |     5 |      -0.14 |

Most skewed: **order_value_inr** (skewness 12.59), because a few very large values, including the injected extreme orders, stretch its right tail far beyond Q3.

## (b) Outliers by the 1.5 x IQR rule

| column               |   lower fence |   upper fence |   below |   above |   total outliers |
|:---------------------|--------------:|--------------:|--------:|--------:|-----------------:|
| order_value_inr      |        -31    |        705    |       0 |     410 |              410 |
| delivery_distance_km |         -2.1  |          9.9  |       0 |     105 |              105 |
| actual_delivery_min  |          9    |         89    |       0 |     105 |              105 |
| restaurant_rating    |          2.65 |          5.45 |      12 |       0 |               12 |

## (c) Correlation with refund_requested, sorted by absolute value

| column               |   correlation |
|:---------------------|--------------:|
| actual_delivery_min  |        0.3323 |
| restaurant_rating    |       -0.1226 |
| order_hour           |        0.0784 |
| items_count          |        0.0503 |
| avg_order_value_inr  |        0.0366 |
| orders_last_90d      |       -0.0364 |
| customer_tenure_days |       -0.0175 |
| delivery_distance_km |        0.0161 |
| promised_eta_min     |        0.0143 |
| customer_age         |       -0.0074 |
| order_value_inr      |        0.0032 |

The strongest is actual_delivery_min (0.3323). Correlation measures only a linear link with one column at a time.

## (d) Refund rate by group

### By city_tier

| city_tier   |   orders |   refunds |   refund rate (%) |
|:------------|---------:|----------:|------------------:|
| Metro       |     3183 |       320 |             10.05 |
| Tier-2      |      817 |       107 |             13.1  |

### By payment_mode

| payment_mode     |   orders |   refunds |   refund rate (%) |
|:-----------------|---------:|----------:|------------------:|
| Card             |      743 |        80 |             10.77 |
| Cash on Delivery |      694 |        84 |             12.1  |
| UPI              |     2157 |       217 |             10.06 |
| Wallet           |      406 |        46 |             11.33 |

### By weather

| weather   |   orders |   refunds |   refund rate (%) |
|:----------|---------:|----------:|------------------:|
| Clear     |     3230 |       314 |              9.72 |
| Rain      |      770 |       113 |             14.68 |
