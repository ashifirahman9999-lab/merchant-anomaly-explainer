"""
Per-prediction feature attribution -- the grounding layer.

This is the part that stops the explanation being a guess. The LLM never sees
the raw transaction and is never asked "why is this risky". It only ever sees
the factors this module says the model actually used, and by how much.

Two backends:
  1. shap.TreeExplainer  -- exact TreeSHAP, used automatically if `shap` is
     installed. Fast and exact for tree ensembles.
  2. Monte-Carlo Shapley -- a dependency-free sampling estimator of the same
     Shapley values. Slower and approximate, but identical in what it measures,
     so the project runs even if `shap` fails to install.

Both return the same structure, so the downstream layers do not care which ran.
"""

import os
import pickle

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

from explain import i18n

def load_artifacts():
    with open(os.path.join(ROOT, "model", "model.pkl"), "rb") as f:
        bundle = pickle.load(f)
    background = pd.read_csv(os.path.join(ROOT, "model", "background.csv"))
    return bundle["model"], bundle["features"], bundle["threshold"], background


def _p(model, features, arr):
    """predict_proba on a single row, keeping feature names so sklearn is quiet."""
    return float(model.predict_proba(pd.DataFrame([arr], columns=features))[0, 1])


def _monte_carlo_shapley(model, features, background, row, n_samples=60, seed=0):
    """Sampling estimator of Shapley values for one prediction.

    For each feature we average, over random permutations of the feature
    ordering, the change in model output caused by revealing that feature.
    That average IS the Shapley value -- this is the same quantity TreeSHAP
    computes exactly, just estimated.
    """
    rng = np.random.default_rng(seed)
    x = row[features].to_numpy(dtype=float)
    bg = background[features].to_numpy(dtype=float)
    d = len(features)
    phi = np.zeros(d)

    for _ in range(n_samples):
        ref = bg[rng.integers(len(bg))]
        order = rng.permutation(d)
        cur = ref.copy()
        prev = _p(model, features, cur)
        for j in order:
            cur[j] = x[j]
            new = _p(model, features, cur)
            phi[j] += new - prev
            prev = new

    return phi / n_samples


# Attribution cache, keyed by order id.
#
# Shapley values are numeric and language-independent -- only the labels wrapped
# around them change. Without this, switching the UI from English to Hindi
# recomputed every attribution from scratch, which on the sampled backend is
# ~60 model calls per order. Eight orders per page made a language click cost
# roughly 500 predictions and several seconds of staring at a blank tab.
#
# Caching the phi vector makes the first load slow and every subsequent view
# instant, which is the right trade for both a merchant and a live demo.
_PHI_CACHE = {}


def clear_cache():
    _PHI_CACHE.clear()


def _phi_for(model, features, background, row):
    key = str(row.get("order_id", id(row)))
    if key in _PHI_CACHE:
        return _PHI_CACHE[key]

    try:
        import shap  # noqa

        explainer = shap.TreeExplainer(model, background[features])
        vals = explainer.shap_values(row[features].to_frame().T)
        phi = np.array(vals).reshape(-1)[: len(features)]
        backend = "TreeSHAP (exact)"
    except Exception:
        phi = _monte_carlo_shapley(model, features, background, row)
        backend = "Monte-Carlo Shapley (sampled)"

    _PHI_CACHE[key] = (phi, backend)
    return phi, backend


def attribute(model, features, background, row, top_k=4, lang="en"):
    """Return the top_k factors the model actually used for this prediction."""
    phi, backend = _phi_for(model, features, background, row)

    order = np.argsort(-np.abs(phi))[:top_k]
    factors = []
    for i in order:
        name = features[i]
        raw = float(row[name])
        factors.append(
            {
                "feature": name,
                "label": i18n.label(name, lang),
                "label_en": i18n.label(name, "en"),
                "value_display": i18n.value_display(name, raw, lang),
                "value_display_en": i18n.value_display(name, raw, "en"),
                "raw_value": raw,
                "contribution": round(float(phi[i]), 4),
                "direction": "increases risk" if phi[i] > 0 else "decreases risk",
            }
        )
    return {"factors": factors, "backend": backend}


def score_and_explain(model, features, threshold, background, row, top_k=4, lang="en"):
    risk = float(model.predict_proba(row[features].to_frame().T)[0, 1])
    out = attribute(model, features, background, row, top_k=top_k, lang=lang)
    out["risk_score"] = round(risk, 4)
    out["flagged"] = bool(risk >= threshold)
    out["threshold"] = round(float(threshold), 3)
    out["lang"] = lang
    out["order_id"] = str(row.get("order_id", ""))
    return out


if __name__ == "__main__":
    model, features, threshold, background = load_artifacts()
    df = pd.read_csv(os.path.join(ROOT, "data", "transactions.csv"))
    row = df[df.is_fraud == 1].iloc[0]
    import json

    print(json.dumps(score_and_explain(model, features, threshold, background, row), indent=2))
