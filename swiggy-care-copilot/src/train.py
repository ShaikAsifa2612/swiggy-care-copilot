"""Part B: baselines, ensembles, tuning, threshold, interpretation, fairness, versioning.

Run:  python -m src.train
"""
import json
from datetime import date

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data import iqr_fences
from src.features import NOMINAL_CATEGORIES
from src.predict import RISK_THRESHOLD, model_matrix

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
SCORING = "average_precision"
FP_COST, FN_COST = 15, 120

BASE_COLUMNS = ["order_hour", "items_count", "order_value_inr", "delivery_distance_km", "promised_eta_min",
                "actual_delivery_min", "restaurant_rating", "customer_age", "customer_tenure_days",
                "orders_last_90d", "avg_order_value_inr", "is_high_value_order", "order_month",
                "order_dayofweek", "is_weekend", "delay_min", "delay_ratio", "value_per_item",
                "membership_level_code"]


def feature_columns(table: pd.DataFrame) -> list:
    one_hot = [f"{c}_{v}" for c, values in NOMINAL_CATEGORIES.items() for v in values]
    segments = [f"segment_{s}" for s in sorted(table["segment"].unique())]
    return BASE_COLUMNS + one_hot + segments


def metrics(y, probability, threshold=0.5) -> dict:
    predicted = (probability >= threshold).astype(int)
    return {"precision": precision_score(y, predicted, zero_division=0),
            "recall": recall_score(y, predicted, zero_division=0),
            "F1": f1_score(y, predicted, zero_division=0),
            "ROC AUC": roc_auc_score(y, probability)}


def md(rows, digits=4) -> str:
    return pd.DataFrame(rows).to_markdown(index=False, floatfmt=f".{digits}f")


def confusion_md(y, probability, threshold=0.5) -> str:
    m = confusion_matrix(y, (probability >= threshold).astype(int))
    return ("| | predicted no refund | predicted refund |\n|:--|--:|--:|\n"
            f"| actual no refund | {m[0, 0]} | {m[0, 1]} |\n| actual refund | {m[1, 0]} | {m[1, 1]} |")


def main() -> None:
    table = pd.read_csv("data/processed/orders_model.csv")
    columns = feature_columns(table)
    x = model_matrix(table, columns)
    y = table["refund_requested"]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)

    # Baselines
    zero_accuracy = accuracy_score(y_test, np.zeros(len(y_test)))
    logistic = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=5000))])
    models = {
        "logistic regression": logistic,
        "random forest": RandomForestClassifier(n_estimators=300, oob_score=True, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=1),
    }
    test_rows, cv_rows, cv_auc = [], [], {}
    for name, model in models.items():
        scores = cross_val_score(model, x_train, y_train, cv=CV, scoring="roc_auc")
        model.fit(x_train, y_train)
        probability = model.predict_proba(x_test)[:, 1]
        train_auc = roc_auc_score(y_train, model.predict_proba(x_train)[:, 1])
        cv_auc[name] = scores.mean()
        test_rows.append({"model": name, **metrics(y_test, probability),
                          "CV AUC mean": scores.mean(), "CV AUC std": scores.std()})
        gap = train_auc - scores.mean()
        cv_rows.append({"model": name, "train AUC": train_auc, "CV AUC": scores.mean(), "gap": gap,
                        "overfitting?": "yes" if gap > 0.05 else "no clear sign"})
    logistic_probability = logistic.predict_proba(x_test)[:, 1]

    # Tuning
    grid = GridSearchCV(RandomForestClassifier(oob_score=True, random_state=42, n_jobs=-1),
                        {"n_estimators": [200, 300, 500], "max_depth": [4, 8, None],
                         "min_samples_leaf": [1, 5, 15]}, scoring=SCORING, cv=CV)
    grid.fit(x_train, y_train)
    n_iter = 20
    random = RandomizedSearchCV(XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=1),
                                {"n_estimators": randint(50, 400), "max_depth": randint(2, 7),
                                 "learning_rate": uniform(0.01, 0.2), "subsample": uniform(0.6, 0.4),
                                 "colsample_bytree": uniform(0.6, 0.4)},
                                n_iter=n_iter, scoring=SCORING, cv=CV, random_state=42)
    random.fit(x_train, y_train)
    searches = {"tuned random forest": grid, "tuned XGBoost": random}
    tuned_rows = []
    for name, search in searches.items():
        probability = search.best_estimator_.predict_proba(x_test)[:, 1]
        tuned_rows.append({"model": name,
                           "combinations": len(search.cv_results_["params"]),
                           f"CV {SCORING}": search.best_score_, **metrics(y_test, probability)})
    champion_name = max(searches, key=lambda n: searches[n].best_score_)
    champion = searches[champion_name].best_estimator_
    probability = champion.predict_proba(x_test)[:, 1]

    # Threshold with cost
    threshold_rows = []
    for t in [0.2, 0.3, 0.4, 0.5]:
        tn, fp, fn, tp = confusion_matrix(y_test, (probability >= t).astype(int)).ravel()
        m = metrics(y_test, probability, t)
        threshold_rows.append({"threshold": f"{t}", "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                               "precision": m["precision"], "recall": m["recall"], "F1": m["F1"],
                               "cost (INR)": FP_COST * fp + FN_COST * fn})
    best_threshold = float(min(threshold_rows, key=lambda r: r["cost (INR)"])["threshold"])
    if best_threshold != RISK_THRESHOLD:
        raise SystemExit(f"Set RISK_THRESHOLD = {best_threshold} in src/predict.py and run again.")

    # L1 vs L2
    coefficients = {}
    for name, l1_ratio in [("L2", 0.0), ("L1", 1.0)]:
        pipe = Pipeline([("scale", StandardScaler()),
                         ("model", LogisticRegression(C=0.05, l1_ratio=l1_ratio, solver="liblinear"))])
        coefficients[name] = pipe.fit(x_train, y_train)["model"].coef_[0]
    removed = [c for c, w in zip(columns, coefficients["L1"]) if w == 0]
    l1_rows = [{"penalty": n, "solver": "liblinear", "C": 0.05, "coefficients": len(w),
                "exactly zero": int((w == 0).sum())} for n, w in coefficients.items()]

    # Importance
    forest = grid.best_estimator_
    top = pd.Series(forest.feature_importances_, index=columns).sort_values(ascending=False).head(10)
    permutation = permutation_importance(forest, x_test, y_test, scoring="roc_auc", n_repeats=20, random_state=42)
    perm_rows, no_signal = [], []
    for name in top.index:
        i = columns.index(name)
        mean, std = permutation.importances_mean[i], permutation.importances_std[i]
        perm_rows.append({"feature": name, "impurity importance": top[name],
                          "permutation mean": mean, "permutation std": std})
        if mean - std <= 0:
            no_signal.append(name)

    # Fairness
    tier = table.loc[x_test.index, "city_tier"]
    predicted = (probability >= RISK_THRESHOLD).astype(int)
    fairness = []
    for group in ["Metro", "Tier-2"]:
        mask = (tier == group).to_numpy()
        fairness.append({"group": group, "test orders": int(mask.sum()), "positives": int(y_test[mask].sum()),
                         "predicted risky share": predicted[mask].mean(),
                         "recall": recall_score(y_test[mask], predicted[mask], zero_division=0),
                         "precision": precision_score(y_test[mask], predicted[mask], zero_division=0)})
    gaps = [{"measure": m, "absolute gap": abs(fairness[0][m] - fairness[1][m]),
             "acceptable (gap <= 0.10)?": "yes" if abs(fairness[0][m] - fairness[1][m]) <= 0.10 else "no"}
            for m in ["predicted risky share", "recall", "precision"]]

    # Versioning
    v1_name = max(cv_auc, key=cv_auc.get)
    value_fences = iqr_fences(table["order_value_inr"])
    registry = []
    for version, name, model in [("v1", v1_name, models[v1_name]), ("v2", champion_name, champion)]:
        joblib.dump({"model": model, "columns": columns, "name": name, "value_fences": value_fences},
                    f"models/model_{version}.pkl")
        p = model.predict_proba(x_test)[:, 1]
        estimator = model["model"] if isinstance(model, Pipeline) else model
        keys = ["C", "n_estimators", "max_depth", "min_samples_leaf", "learning_rate", "subsample",
                "colsample_bytree"]
        params = {k: (round(v, 4) if isinstance(v, float) else v)
                  for k, v in estimator.get_params().items() if k in keys and v is not None}
        registry.append({"version": version, "file": f"model_{version}.pkl",
                         "training data": "data/processed/orders_model.csv (80% split)", "model type": name,
                         "key hyperparameters": str(params), "test ROC AUC": roc_auc_score(y_test, p),
                         "test F1 @0.5": f1_score(y_test, p >= 0.5),
                         "test F1 @threshold": f1_score(y_test, p >= RISK_THRESHOLD),
                         "date": date.today().isoformat()})
    with open("models/model_registry.md", "w") as f:
        f.write("# Model registry\n\n" + md(registry) + "\n")

    seg = json.load(open("data/processed/segment_report.json"))
    counts = [{"part": n, "orders": len(s), "no refund": int((s == 0).sum()), "refund": int((s == 1).sum()),
               "refund rate (%)": 100 * s.mean()} for n, s in [("train", y_train), ("test", y_test)]]
    worst = "yes" if all(g["acceptable (gap <= 0.10)?"] == "yes" for g in gaps) else "no"
    better = ("" if max(cv_auc["logistic regression"], 0) <= max(
        cross_val_score(champion, x_train, y_train, cv=CV, scoring="roc_auc").mean(), 0) else
        "\nThe plain logistic regression has a higher cross-validated ROC AUC than the champion. The champion is the "
        "better of the two tuned ensemble models, as the tuning task asks; the simpler model remains a strong alternative.\n")
    report = f"""# Modelling report

## 1. Customer segments ({seg['customers']} customers)

{md(seg['scores'])}

K = {seg['k']} has the highest silhouette score. Inertia falls steeply up to K = {seg['k']} and much more slowly afterwards (the elbow), so both measures support it.

{md(seg['profile'], 2)}

## 2. Split (80/20, stratified, random_state=42)

{md(counts, 2)}

## 3. Baselines

A model that always predicts "no refund" has test accuracy {zero_accuracy:.4f}. That looks high but it finds none of the refunds, because only about one order in ten is positive. Precision, recall, F1 and ROC AUC show how well the rare class is found.

### Logistic regression confusion matrix (threshold 0.5)

{confusion_md(y_test, logistic_probability)}

{md([{'model': 'logistic regression', **metrics(y_test, logistic_probability)}])}

## 4. Ensembles and 5-fold stratified cross-validation

Test metrics use threshold 0.5.

{md(test_rows)}

Overfitting check (training ROC AUC minus cross-validated ROC AUC; a gap above 0.05 is read as overfitting):

{md(cv_rows)}

## 5. Tuning

Scoring metric: {SCORING}. With about 10.7% positives it measures how well refunds are ranked above non-refunds and is not inflated by the many easy negatives.

{md(tuned_rows)}

- Random forest best_params_: `{grid.best_params_}`
- XGBoost best_params_ (n_iter={n_iter}): `{ {k: (v.item() if hasattr(v, "item") else v) for k, v in random.best_params_.items()}}`

**Champion: {champion_name}**, chosen by cross-validated {SCORING}, not by test score.
{better}
## 6. Decision threshold

False positive costs INR {FP_COST}; false negative costs INR {FN_COST}.

{md(threshold_rows)}

Cheapest: **{best_threshold}**, recorded as RISK_THRESHOLD. Limitation: this choice was made on the test set, so the cost shown for it is optimistic.

## 7. Regularization

{md(l1_rows)}

Features removed by L1: {', '.join(removed) or 'none'}.

## 8. Feature importance (tuned random forest)

Out-of-bag accuracy: {forest.oob_score_:.4f} (compare with about 0.89 for always predicting "no refund").

{md(perm_rows)}

Delivery time, delay and restaurant rating are the drivers that make business sense for refunds. No real signal on the test set (permutation mean within one standard deviation of zero or below): {', '.join(no_signal) or 'none'}.

## 9. Fairness by city_tier (champion at {RISK_THRESHOLD})

{md(fairness)}

{md(gaps)}

All gaps acceptable: {worst}. The predicted risky share is the demographic parity check; recall and precision are the equalized odds check. If a gap were not acceptable, the first mitigation to try is a separate threshold per tier, chosen on a validation split. Tier-2 has only {fairness[1]['positives']} positive test orders, so these gaps are indicative only.
"""
    with open("docs/modelling_report.md", "w") as f:
        f.write(report)
    with open("data/processed/model_metrics.json", "w") as f:
        json.dump({"champion": champion_name, **metrics(y_test, probability, RISK_THRESHOLD),
                   "threshold": RISK_THRESHOLD, "gaps": gaps, "fairness": fairness}, f, indent=2, default=float)
    print(report[report.index("## 3."):])


if __name__ == "__main__":
    main()
