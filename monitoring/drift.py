"""
Feature drift monitoring.

Fraud is adversarial. The patterns that define it in March are not the patterns
that define it in June, and a model trained once will quietly decay while its
reported metrics -- computed on a frozen test set -- stay reassuringly high.
That gap between "the numbers look fine" and "the model is now wrong" is the
thing that actually hurts in production.

This computes Population Stability Index per feature between the training
distribution and whatever traffic is arriving now.

    PSI < 0.10   stable
    0.10 - 0.25  moderate shift, worth watching
    PSI > 0.25   significant shift, investigate before trusting the scores

PSI is a blunt instrument -- it detects that a distribution moved, not whether
the move hurts accuracy. A feature can drift harmlessly, and a model can degrade
with no drift at all if the relationship between features and fraud changes.
It is an early warning to go look, not a verdict.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

THRESH_MODERATE = 0.10
THRESH_SIGNIFICANT = 0.25


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two samples of one feature.

    Bin edges come from the expected (training) distribution via quantiles, so
    bins are populated evenly at baseline. Epsilon floor avoids division by
    zero when a bin empties out entirely -- which is itself a strong drift
    signal, not an error to crash on.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        # Near-constant feature (e.g. a binary flag): compare value shares.
        vals = np.unique(np.concatenate([expected, actual]))
        e = np.array([(expected == v).mean() for v in vals])
        a = np.array([(actual == v).mean() for v in vals])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        e = np.histogram(expected, bins=edges)[0] / len(expected)
        a = np.histogram(actual, bins=edges)[0] / len(actual)

    eps = 1e-6
    e = np.clip(e, eps, None)
    a = np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def band(value: float) -> str:
    if value < THRESH_MODERATE:
        return "stable"
    if value < THRESH_SIGNIFICANT:
        return "moderate"
    return "significant"


def compare(baseline: pd.DataFrame, current: pd.DataFrame, features) -> dict:
    per_feature = {}
    for f in features:
        if f in baseline.columns and f in current.columns:
            v = psi(baseline[f].values, current[f].values)
            per_feature[f] = {"psi": round(v, 4), "band": band(v)}

    flagged = [f for f, v in per_feature.items() if v["band"] != "stable"]
    worst = max(per_feature.items(), key=lambda kv: kv[1]["psi"], default=(None, {}))

    return {
        "n_baseline": len(baseline),
        "n_current": len(current),
        "features": per_feature,
        "n_drifting": len(flagged),
        "drifting_features": flagged,
        "worst_feature": worst[0],
        "worst_psi": worst[1].get("psi"),
        "verdict": ("retrain recommended"
                    if any(v["band"] == "significant" for v in per_feature.values())
                    else "monitor" if flagged else "stable"),
    }


def simulate_drifted(df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Synthesise a plausible drifted month for demonstration.

    Models a specific, realistic attack shift: fraudsters move to aged accounts
    and older devices to evade exactly the signals this model leans on hardest.
    That is the failure mode worth showing, because those two features carry
    the most weight in the current model.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    n = len(out)
    out["customer_account_age_days"] = np.clip(
        out["customer_account_age_days"] + rng.exponential(180, n), 0, 2200)
    out["device_first_seen_days"] = np.clip(
        out["device_first_seen_days"] + rng.exponential(120, n), 0, 1500)
    out["num_txns_last_24h"] = np.clip(
        out["num_txns_last_24h"] + rng.poisson(1.2, n), 0, 40)
    return out


def main():
    sys.path.insert(0, ROOT)
    from model.train import FEATURES

    df = pd.read_csv(os.path.join(ROOT, "data", "transactions.csv"))
    baseline = df.head(9000)
    current = simulate_drifted(df.tail(3000))

    rep = compare(baseline, current, FEATURES)

    print("\nDrift report — training baseline vs simulated later traffic")
    print("=" * 66)
    for f, v in sorted(rep["features"].items(), key=lambda kv: -kv[1]["psi"]):
        mark = {"stable": " ", "moderate": "!", "significant": "!!"}[v["band"]]
        print(f" {mark:<2} {f:<44} PSI {v['psi']:>7.4f}  {v['band']}")
    print("=" * 66)
    print(f" {rep['n_drifting']} of {len(rep['features'])} features drifting")
    print(f" worst: {rep['worst_feature']} (PSI {rep['worst_psi']})")
    print(f" verdict: {rep['verdict']}\n")


if __name__ == "__main__":
    main()
