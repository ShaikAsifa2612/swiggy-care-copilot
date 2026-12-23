# Modelling report

## 1. Customer segments (1048 customers)

|      K |   inertia |   silhouette |
|-------:|----------:|-------------:|
| 2.0000 | 1473.6338 |       0.5337 |
| 3.0000 |  465.9061 |       0.7000 |
| 4.0000 |  362.4480 |       0.5825 |
| 5.0000 |  305.2331 |       0.5777 |
| 6.0000 |  260.3505 |       0.4919 |

K = 3 has the highest silhouette score. Inertia falls steeply up to K = 3 and much more slowly afterwards (the elbow), so both measures support it.

|   segment | name                    |   customers |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   order refund rate (%) |
|----------:|:------------------------|------------:|------------------:|----------------------:|-----------------------:|------------------------:|
|         0 | New low-frequency       |         366 |              2.22 |                325.95 |                  60.99 |                   11.41 |
|         1 | Loyal frequent orderers |         412 |             14.00 |                278.58 |                 704.57 |                    9.90 |
|         2 | High-value occasional   |         270 |              5.12 |                740.00 |                 510.99 |                   12.78 |

## 2. Split (80/20, stratified, random_state=42)

| part   |   orders |   no refund |   refund |   refund rate (%) |
|:-------|---------:|------------:|---------:|------------------:|
| train  |     3200 |        2858 |      342 |             10.69 |
| test   |      800 |         715 |       85 |             10.62 |

## 3. Baselines

A model that always predicts "no refund" has test accuracy 0.8938. That looks high but it finds none of the refunds, because only about one order in ten is positive. Precision, recall, F1 and ROC AUC show how well the rare class is found.

### Logistic regression confusion matrix (threshold 0.5)

| | predicted no refund | predicted refund |
|:--|--:|--:|
| actual no refund | 713 | 2 |
| actual refund | 67 | 18 |

| model               |   precision |   recall |     F1 |   ROC AUC |
|:--------------------|------------:|---------:|-------:|----------:|
| logistic regression |      0.9000 |   0.2118 | 0.3429 |    0.7901 |

## 4. Ensembles and 5-fold stratified cross-validation

Test metrics use threshold 0.5.

| model               |   precision |   recall |     F1 |   ROC AUC |   CV AUC mean |   CV AUC std |
|:--------------------|------------:|---------:|-------:|----------:|--------------:|-------------:|
| logistic regression |      0.9000 |   0.2118 | 0.3429 |    0.7901 |        0.7636 |       0.0245 |
| random forest       |      0.9412 |   0.1882 | 0.3137 |    0.7375 |        0.7388 |       0.0199 |
| XGBoost             |      0.6296 |   0.2000 | 0.3036 |    0.6929 |        0.7169 |       0.0311 |

Overfitting check (training ROC AUC minus cross-validated ROC AUC; a gap above 0.05 is read as overfitting):

| model               |   train AUC |   CV AUC |    gap | overfitting?   |
|:--------------------|------------:|---------:|-------:|:---------------|
| logistic regression |      0.7867 |   0.7636 | 0.0230 | no clear sign  |
| random forest       |      1.0000 |   0.7388 | 0.2612 | yes            |
| XGBoost             |      1.0000 |   0.7169 | 0.2831 | yes            |

## 5. Tuning

Scoring metric: average_precision. With about 10.7% positives it measures how well refunds are ranked above non-refunds and is not inflated by the many easy negatives.

| model               |   combinations |   CV average_precision |   precision |   recall |     F1 |   ROC AUC |
|:--------------------|---------------:|-----------------------:|------------:|---------:|-------:|----------:|
| tuned random forest |             27 |                 0.4002 |      1.0000 |   0.1765 | 0.3000 |    0.7794 |
| tuned XGBoost       |             20 |                 0.3940 |      1.0000 |   0.1059 | 0.1915 |    0.7844 |

- Random forest best_params_: `{'max_depth': 4, 'min_samples_leaf': 5, 'n_estimators': 300}`
- XGBoost best_params_ (n_iter=20): `{'colsample_bytree': 0.8446612641953124, 'learning_rate': 0.011413261043943482, 'max_depth': 2, 'n_estimators': 98, 'subsample': 0.8099098641033556}`

**Champion: tuned random forest**, chosen by cross-validated average_precision, not by test score.

The plain logistic regression has a higher cross-validated ROC AUC than the champion. The champion is the better of the two tuned ensemble models, as the tuning task asks; the simpler model remains a strong alternative.

## 6. Decision threshold

False positive costs INR 15; false negative costs INR 120.

|   threshold |   TP |   FP |   FN |   TN |   precision |   recall |     F1 |   cost (INR) |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|-------------:|
|      0.2000 |   28 |   26 |   57 |  689 |      0.5185 |   0.3294 | 0.4029 |         7230 |
|      0.3000 |   18 |    2 |   67 |  713 |      0.9000 |   0.2118 | 0.3429 |         8070 |
|      0.4000 |   16 |    1 |   69 |  714 |      0.9412 |   0.1882 | 0.3137 |         8295 |
|      0.5000 |   15 |    0 |   70 |  715 |      1.0000 |   0.1765 | 0.3000 |         8400 |

Cheapest: **0.2**, recorded as RISK_THRESHOLD. Limitation: this choice was made on the test set, so the cost shown for it is optimistic.

## 7. Regularization

| penalty   | solver    |      C |   coefficients |   exactly zero |
|:----------|:----------|-------:|---------------:|---------------:|
| L2        | liblinear | 0.0500 |             36 |              0 |
| L1        | liblinear | 0.0500 |             36 |             30 |

Features removed by L1: order_hour, order_value_inr, delivery_distance_km, promised_eta_min, customer_age, customer_tenure_days, avg_order_value_inr, is_high_value_order, order_month, order_dayofweek, is_weekend, delay_ratio, value_per_item, membership_level_code, city_tier_Metro, city_tier_Tier-2, cuisine_category_Biryani, cuisine_category_Chinese, cuisine_category_Desserts, cuisine_category_Fast Food, cuisine_category_North Indian, cuisine_category_South Indian, payment_mode_Card, payment_mode_Cash on Delivery, payment_mode_Wallet, weather_Clear, weather_Rain, segment_0, segment_1, segment_2.

## 8. Feature importance (tuned random forest)

Out-of-bag accuracy: 0.9038 (compare with about 0.89 for always predicting "no refund").

| feature              |   impurity importance |   permutation mean |   permutation std |
|:---------------------|----------------------:|-------------------:|------------------:|
| delay_min            |                0.2708 |             0.0273 |            0.0126 |
| delay_ratio          |                0.2471 |             0.0391 |            0.0156 |
| actual_delivery_min  |                0.2164 |             0.0144 |            0.0087 |
| restaurant_rating    |                0.0421 |             0.0220 |            0.0072 |
| order_hour           |                0.0310 |            -0.0039 |            0.0080 |
| delivery_distance_km |                0.0238 |            -0.0011 |            0.0030 |
| promised_eta_min     |                0.0237 |            -0.0026 |            0.0021 |
| value_per_item       |                0.0196 |             0.0003 |            0.0021 |
| order_value_inr      |                0.0195 |            -0.0009 |            0.0020 |
| customer_tenure_days |                0.0133 |             0.0009 |            0.0011 |

Delivery time, delay and restaurant rating are the drivers that make business sense for refunds. No real signal on the test set (permutation mean within one standard deviation of zero or below): order_hour, delivery_distance_km, promised_eta_min, value_per_item, order_value_inr, customer_tenure_days.

## 9. Fairness by city_tier (champion at 0.2)

| group   |   test orders |   positives |   predicted risky share |   recall |   precision |
|:--------|--------------:|------------:|------------------------:|---------:|------------:|
| Metro   |           634 |          67 |                  0.0584 |   0.3134 |      0.5676 |
| Tier-2  |           166 |          18 |                  0.1024 |   0.3889 |      0.4118 |

| measure               |   absolute gap | acceptable (gap <= 0.10)?   |
|:----------------------|---------------:|:----------------------------|
| predicted risky share |         0.0441 | yes                         |
| recall                |         0.0755 | yes                         |
| precision             |         0.1558 | no                          |

All gaps acceptable: no. The predicted risky share is the demographic parity check; recall and precision are the equalized odds check. If a gap were not acceptable, the first mitigation to try is a separate threshold per tier, chosen on a validation split. Tier-2 has only 18 positive test orders, so these gaps are indicative only.
