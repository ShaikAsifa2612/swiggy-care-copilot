# Data audit: raw orders

Versions used for this run: Python 3.13.18, NumPy 2.5.3, pandas 3.0.5.

## Shape and duplicates

| item | value |
|:--|--:|
| rows | 4080 |
| columns | 21 |
| fully duplicated rows | 80 |
| rows after removing duplicates | 4000 |
| distinct customers | 1048 |
| orders with refund_requested = 1 | 427 (10.675%) |

## Data types and missing values

| column               | dtype   |   missing (raw) |   missing (after removing duplicates) |
|:---------------------|:--------|----------------:|--------------------------------------:|
| order_id             | str     |               0 |                                     0 |
| customer_id          | str     |               0 |                                     0 |
| order_date           | str     |               0 |                                     0 |
| order_hour           | int64   |               0 |                                     0 |
| city                 | str     |               0 |                                     0 |
| city_tier            | str     |               0 |                                     0 |
| cuisine_category     | str     |               0 |                                     0 |
| membership_level     | str     |               0 |                                     0 |
| payment_mode         | str     |               0 |                                     0 |
| weather              | str     |               0 |                                     0 |
| items_count          | int64   |               0 |                                     0 |
| order_value_inr      | int64   |               0 |                                     0 |
| delivery_distance_km | float64 |               0 |                                     0 |
| promised_eta_min     | int64   |               0 |                                     0 |
| actual_delivery_min  | int64   |               0 |                                     0 |
| restaurant_rating    | float64 |             169 |                                   165 |
| customer_age         | float64 |             195 |                                   189 |
| customer_tenure_days | int64   |               0 |                                     0 |
| orders_last_90d      | int64   |               0 |                                     0 |
| avg_order_value_inr  | int64   |               0 |                                     0 |
| refund_requested     | int64   |               0 |                                     0 |

## describe() of numeric columns (raw file)

| column               |   count |   mean |    std |   min |    25% |   50% |   75% |   max |
|:---------------------|--------:|-------:|-------:|------:|-------:|------:|------:|------:|
| order_hour           |    4080 |  17.28 |   3.78 |  10   |  14    |  18   |  20   |    23 |
| items_count          |    4080 |   3.59 |   1.58 |   1   |   2    |   3   |   5   |     9 |
| order_value_inr      |    4080 | 397.34 | 370.4  |  95   | 244.75 | 312   | 430   |  8874 |
| delivery_distance_km |    4080 |   4.13 |   2.37 |   0.4 |   2.4  |   3.7 |   5.4 |    14 |
| promised_eta_min     |    4080 |  36.51 |   9.92 |  15   |  29    |  35   |  42   |    80 |
| actual_delivery_min  |    4080 |  50.96 |  18.84 |  13   |  39    |  49   |  59   |   290 |
| restaurant_rating    |    3911 |   4.08 |   0.49 |   2.5 |   3.7  |   4.1 |   4.4 |     5 |
| customer_age         |    3885 |  40.8  |  13.89 |  18   |  28    |  41   |  53   |    65 |
| customer_tenure_days |    4080 | 557.57 | 293.42 |   3   | 417.75 | 588   | 755   |  1309 |
| orders_last_90d      |    4080 |  10.91 |   5.78 |   1   |   5    |  13   |  15   |    22 |
| avg_order_value_inr  |    4080 | 370.72 | 184.17 | 156   | 262    | 298.5 | 355   |   963 |
| refund_requested     |    4080 |   0.11 |   0.31 |   0   |   0    |   0   |   0   |     1 |

## Cleaning choices

**Duplicates.** The 80 rows are exact copies, so the first occurrence is kept. Keeping them would count some orders twice and could put the same order in both the train and test sets.

**order_date.** Parsed with the explicit format `%d-%m-%Y`, so that day and month cannot be swapped.

**restaurant_rating.** Missing values are filled with the median, 4.1. Ratings are bounded (2.5 to 5.0) and the median is a typical real rating that is not pulled by the ends of the range.

**customer_age.** Missing values are filled with the median, 41. The median is a whole, plausible age and is robust to the shape of the distribution.

**High order values.** `is_high_value_order` marks values below -31.0 or above 705.0 INR (1.5 x IQR rule): 410 orders (10.2%). They are flagged and not deleted. Large orders are plausible business events, they may carry a different refund risk, and deleting about a tenth of the orders would bias the data.

## Feature choices

**distance_band.** Bin edges (km): 0, 2, 4, 6, 9, inf; labels: 0-2 km, 2-4 km, 4-6 km, 6-9 km, 9+ km. Intervals include their right edge and the first also includes 0. The last band is open-ended, so every distance lands in a band.

**membership_level_code.** Explicit mapping Basic < Silver < Gold to 0, 1, 2. An alphabetical encoding would give Basic = 0, Gold = 1, Silver = 2, which puts Gold below Silver. A model would then read a false ranking of the membership levels.

**Scaling.** `build_features` does not scale. The modelling scaler in Part B is fitted on the training part only, so that the mean and spread of the test set do not leak into training. Known simplification: the cleaning statistics (medians, IQR fences) here and the segmentation statistics in Part B are computed on all rows, as the brief specifies.
