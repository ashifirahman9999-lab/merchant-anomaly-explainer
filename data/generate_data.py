"""
Generates a synthetic Indian e-commerce transaction dataset with NAMED features.

Why synthetic: public fraud datasets (e.g. Kaggle Credit Card Fraud) ship with
PCA-anonymised columns V1..V28. Those are fine for training a classifier, but
useless for this project -- you cannot explain "V17 contributed +0.32" to a
shopkeeper. Named, business-meaningful features are a hard requirement for the
explanation layer, so we simulate them instead.

Fraud signal is injected through realistic correlations, not a hard-coded rule,
so the model has to actually learn it.
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

N_ROWS = 12000
FRAUD_RATE = 0.06  # ~6%, deliberately imbalanced like real merchant traffic

FEATURE_ORDER = [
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


def _clip(x, lo, hi):
    return np.clip(x, lo, hi)


def generate(n_rows: int = N_ROWS, fraud_rate: float = FRAUD_RATE) -> pd.DataFrame:
    n_fraud = int(n_rows * fraud_rate)
    n_legit = n_rows - n_fraud

    # ---------- legitimate traffic ----------
    legit = {
        "amount_inr": _clip(RNG.lognormal(6.4, 0.85, n_legit), 49, 200000),
        "amount_vs_customer_avg": _clip(RNG.normal(1.0, 0.35, n_legit), 0.05, 12),
        "hours_since_last_txn": _clip(RNG.exponential(70, n_legit), 0, 900),
        "txn_hour": RNG.choice(
            np.arange(24),
            n_legit,
            p=np.array(
                [1, 1, 1, 1, 1, 2, 4, 6, 8, 9, 9, 9, 8, 8, 8, 8, 9, 10, 12, 13, 12, 9, 5, 3]
            ).astype(float)
            / 157,
        ).astype(float),
        "customer_account_age_days": _clip(RNG.gamma(3.2, 130, n_legit), 0, 2200),
        "device_first_seen_days": _clip(RNG.gamma(2.6, 95, n_legit), 0, 1500),
        "num_txns_last_24h": _clip(RNG.poisson(1.3, n_legit), 0, 40).astype(float),
        "billing_shipping_distance_km": _clip(RNG.exponential(28, n_legit), 0, 2500),
        "failed_attempts_last_1h": _clip(RNG.poisson(0.18, n_legit), 0, 15).astype(float),
        "is_new_payment_method": RNG.binomial(1, 0.17, n_legit).astype(float),
        "email_domain_is_disposable": RNG.binomial(1, 0.02, n_legit).astype(float),
        "shipping_pincode_risk_score": _clip(RNG.beta(2, 6, n_legit) * 100, 0, 100),
    }

    # ---------- fraudulent traffic ----------
    # Overlapping distributions on purpose: no single feature separates the
    # classes, so the model must combine evidence (and SHAP has something
    # interesting to attribute).
    fraud = {
        "amount_inr": _clip(RNG.lognormal(7.3, 1.05, n_fraud), 49, 400000),
        "amount_vs_customer_avg": _clip(RNG.normal(3.1, 1.9, n_fraud), 0.05, 25),
        "hours_since_last_txn": _clip(RNG.exponential(14, n_fraud), 0, 900),
        "txn_hour": RNG.choice(
            np.arange(24),
            n_fraud,
            p=np.array(
                [8, 9, 10, 9, 7, 5, 3, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5, 6, 7, 8, 8]
            ).astype(float)
            / 119,
        ).astype(float),
        "customer_account_age_days": _clip(RNG.exponential(38, n_fraud), 0, 2200),
        "device_first_seen_days": _clip(RNG.exponential(9, n_fraud), 0, 1500),
        "num_txns_last_24h": _clip(RNG.poisson(4.2, n_fraud), 0, 40).astype(float),
        "billing_shipping_distance_km": _clip(RNG.exponential(410, n_fraud), 0, 2500),
        "failed_attempts_last_1h": _clip(RNG.poisson(1.9, n_fraud), 0, 15).astype(float),
        "is_new_payment_method": RNG.binomial(1, 0.71, n_fraud).astype(float),
        "email_domain_is_disposable": RNG.binomial(1, 0.28, n_fraud).astype(float),
        "shipping_pincode_risk_score": _clip(RNG.beta(5, 3, n_fraud) * 100, 0, 100),
    }

    df_legit = pd.DataFrame(legit)
    df_legit["is_fraud"] = 0
    df_fraud = pd.DataFrame(fraud)
    df_fraud["is_fraud"] = 1

    df = pd.concat([df_legit, df_fraud], ignore_index=True)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Label noise: ~2% of labels flipped. Real merchant chargeback labels are
    # imperfect (customers dispute legitimate orders, real fraud goes
    # unreported). Without this the model scores unrealistically well.
    flip_idx = RNG.choice(len(df), size=int(0.02 * len(df)), replace=False)
    df.loc[flip_idx, "is_fraud"] = 1 - df.loc[flip_idx, "is_fraud"]

    df["order_id"] = [f"order_{i:06d}" for i in range(len(df))]
    return df[["order_id"] + FEATURE_ORDER + ["is_fraud"]]


if __name__ == "__main__":
    import os

    out = os.path.join(os.path.dirname(__file__), "transactions.csv")
    df = generate()
    df.to_csv(out, index=False)
    print(f"wrote {out}")
    print(f"rows={len(df)}  fraud_rate={df.is_fraud.mean():.3f}")
