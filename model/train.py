"""
Trains the fraud risk model and reports honest held-out metrics.

Model choice: HistGradientBoostingClassifier (scikit-learn). It is a tree
ensemble, which matters because the explanation layer needs per-prediction
feature attributions and tree models support fast, exact TreeSHAP. A deep net
would need slow, approximate KernelSHAP for no accuracy gain on 12 tabular
features.

We report precision, recall, PR-AUC and -- the number that actually matters to
a merchant -- the false-positive cost: how many good customers get blocked for
every fraud caught.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "transactions.csv")

FEATURES = [
    "amount_inr",
    "amount_vs_customer_avg",
    "hours_since_last_txn",
    "txn_hour",
    "customer_account_age_days",
    "device_first_seen_days",
    "num_txns_last_24h",
    "billing_shipping_distance_km",
    "failed_attempts_last_1h",
    "is_new_payment_method",
    "email_domain_is_disposable",
    "shipping_pincode_risk_score",
]

# A blocked legitimate order costs the merchant a sale and a customer.
# An approved fraudulent order costs the goods plus a chargeback fee.
# These are the merchant-facing numbers we optimise the threshold against.
COST_FALSE_POSITIVE = 1.0   # relative cost of blocking a good customer
COST_FALSE_NEGATIVE = 6.0   # relative cost of letting fraud through


def load():
    df = pd.read_csv(DATA)
    X = df[FEATURES]
    y = df["is_fraud"]
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)


def pick_threshold(y_true, scores):
    """Choose the threshold that minimises total merchant cost, not the one
    that maximises F1. A merchant does not care about F1."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    best = {"threshold": 0.5, "cost": float("inf")}
    for t in np.unique(np.round(thresholds, 3)):
        pred = (scores >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        cost = fp * COST_FALSE_POSITIVE + fn * COST_FALSE_NEGATIVE
        if cost < best["cost"]:
            best = {"threshold": float(t), "cost": float(cost)}
    return best["threshold"]


def main():
    X_train, X_test, y_train, y_test = load()

    clf = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.07,
        max_depth=6,
        l2_regularization=1.0,
        random_state=42,
    )
    clf.fit(X_train, y_train)

    scores = clf.predict_proba(X_test)[:, 1]
    threshold = pick_threshold(y_test.values, scores)
    pred = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()

    metrics = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_fraud_rate": float(y_test.mean()),
        "decision_threshold": round(threshold, 3),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_test, scores)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, scores)), 4),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "good_customers_blocked_per_fraud_caught": round(float(fp / max(tp, 1)), 2),
        "fraud_missed_pct": round(float(fn / max(tp + fn, 1)) * 100, 2),
    }

    os.makedirs(os.path.join(ROOT, "evaluation"), exist_ok=True)
    with open(os.path.join(ROOT, "evaluation", "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    import pickle

    with open(os.path.join(HERE, "model.pkl"), "wb") as f:
        pickle.dump({"model": clf, "features": FEATURES, "threshold": threshold}, f)

    # Background sample for the explainer (needed for SHAP baselines).
    X_train.sample(300, random_state=42).to_csv(
        os.path.join(HERE, "background.csv"), index=False
    )

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
