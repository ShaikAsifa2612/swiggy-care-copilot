# Model registry

| version   | file         | training data                               | model type          | key hyperparameters                                          |   test ROC AUC |   test F1 @0.5 |   test F1 @threshold | date       |
|:----------|:-------------|:--------------------------------------------|:--------------------|:-------------------------------------------------------------|---------------:|---------------:|---------------------:|:-----------|
| v1        | model_v1.pkl | data/processed/orders_model.csv (80% split) | logistic regression | {'C': 1.0}                                                   |         0.7901 |         0.3429 |               0.3889 | 2026-12-23 |
| v2        | model_v2.pkl | data/processed/orders_model.csv (80% split) | tuned random forest | {'max_depth': 4, 'min_samples_leaf': 5, 'n_estimators': 300} |         0.7794 |         0.3000 |               0.4029 | 2026-12-23 |
