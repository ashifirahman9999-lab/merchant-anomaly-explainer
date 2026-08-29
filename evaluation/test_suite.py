"""
Tests for the parts that are easy to get wrong.

Weighted toward the explanation layer, because that is where a bug is both most
likely and least visible: a wrong sentence still reads fluently, so nothing
crashes and nothing looks broken. Section 3 exists specifically because a bug
of that shape shipped and survived a passing test suite.

Run:  python evaluation/test_suite.py
"""

import os
import sys
import tempfile
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from explain import i18n  # noqa: E402
from explain.llm_translator import (  # noqa: E402
    ACTION_KEYS, default_action, explain, is_decision_consistent,
    is_faithful, template_explanation,
)
from explain.shap_pipeline import load_artifacts, score_and_explain  # noqa: E402
from feedback import store  # noqa: E402
from monitoring import drift  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
passed = failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
        print(f"  PASS  {name}")
    else:
        failed += 1
        print(f"  FAIL  {name}")


def main():
    model, features, threshold, background = load_artifacts()
    df = pd.read_csv(os.path.join(ROOT, "data", "transactions.csv"))
    scores = model.predict_proba(df[features])[:, 1]
    df = df.assign(_s=scores)

    fake_flagged = {
        "risk_score": 0.9, "flagged": True, "threshold": 0.26, "order_id": "t1",
        "factors": [{"feature": "device_first_seen_days",
                     "label": "how long we've seen this device",
                     "label_en": "how long we've seen this device",
                     "value_display": "2d", "value_display_en": "2d",
                     "raw_value": 2.0, "contribution": 0.4,
                     "direction": "increases risk"}],
    }
    fake_clear = dict(fake_flagged, risk_score=0.12, flagged=False, order_id="t2")

    print("\n1. Faithfulness gate")
    check("accepts text citing the top factor's value",
          is_faithful("The device was first seen only 2d ago.", fake_flagged))
    check("rejects an invented, unrelated reason",
          not is_faithful("The order total is unusually large for this region.", fake_flagged))
    check("rejects empty output", not is_faithful("", fake_flagged))
    check("rejects whitespace-only output", not is_faithful("   \n ", fake_flagged))

    print("\n2. Decision-consistency gate")
    check("rejects 'flagged' wording on a cleared order",
          not is_decision_consistent("This order was flagged for review.", fake_clear))
    check("accepts neutral wording on a cleared order",
          is_decision_consistent("This order looks fine overall.", fake_clear))
    check("allows 'flagged' wording on a genuinely flagged order",
          is_decision_consistent("This order was flagged.", fake_flagged))
    check("catches Hindi flag-word on a cleared order",
          not is_decision_consistent("यह ऑर्डर रोका गया है।", fake_clear, "hi"))
    check("catches Assamese flag-word on a cleared order",
          not is_decision_consistent("এই অৰ্ডাৰটো ৰখোৱা হৈছে।", fake_clear, "as"))

    print("\n3. Regression: cleared orders never described as flagged")
    print("     (this is the bug that shipped — see README)")
    cleared = df.query("_s < @threshold").head(40)
    bad = []
    for _, row in cleared.iterrows():
        res = score_and_explain(model, features, threshold, background, row, top_k=3)
        text = template_explanation(res, "en")
        if not is_decision_consistent(text, res, "en"):
            bad.append(row["order_id"])
    check(f"0 of 40 cleared orders claim a flag (found {len(bad)})", not bad)

    print("\n4. Bounded actions")
    check("every risk level maps to a known action",
          all(default_action(s) in ACTION_KEYS for s in [0.0, 0.2, 0.3, 0.6, 0.9, 1.0]))
    check("low risk never escalates to do-not-ship",
          default_action(0.05) == "SAFE_TO_SHIP")
    check("very high risk escalates", default_action(0.97) == "DO_NOT_SHIP")
    check("action text exists in every language",
          all(i18n.action_text(k, lg) for k in ACTION_KEYS for lg in i18n.LANGUAGES))

    print("\n5. Multilingual coverage")
    for lg in i18n.LANGUAGES:
        missing = [f for f in features if f not in i18n.FEATURE_LABELS.get(lg, {})]
        check(f"{lg}: all 12 features have labels", not missing)
    check("every language has all sentence templates",
          all(set(i18n.TEMPLATES["en"]) == set(i18n.TEMPLATES[lg]) for lg in i18n.LANGUAGES))
    row = df.iloc[0]
    outs = {}
    for lg in i18n.LANGUAGES:
        res = score_and_explain(model, features, threshold, background, row, top_k=3, lang=lg)
        outs[lg] = explain(res, lang=lg, use_llm=False)["explanation"]
    check("each language produces a distinct sentence",
          len(set(outs.values())) == len(i18n.LANGUAGES))
    check("unreviewed languages are marked as such",
          i18n.REVIEWED["en"] and not i18n.REVIEWED["as"])

    print("\n6. Pipeline runs with no LLM and no shap")
    res = score_and_explain(model, features, threshold, background, row, top_k=3)
    out = explain(res, use_llm=False)
    check("produces an explanation", len(out["explanation"]) > 10)
    check("produces a bounded action", out["action_key"] in ACTION_KEYS)
    check("reports its attribution backend", "Shapley" in res["backend"])

    print("\n7. Feedback store")
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "fb.jsonl")
        check("empty store reports cleanly", store.report(p)["n"] == 0)
        store.record("o1", 0.9, "DO_NOT_SHIP", "x", "en",
                     outcome="legitimate", top_factor="amount_inr", path=p)
        store.record("o2", 0.1, "SAFE_TO_SHIP", "x", "en",
                     outcome="fraud", top_factor="txn_hour", path=p)
        r = store.report(p)
        check("counts a false alarm", r["false_alarms"] == 1)
        check("counts missed fraud", r["missed_fraud"] == 1)
        check("surfaces the factor behind false alarms",
              r["false_alarm_top_factors"][0][0] == "amount_inr")
        rec = store.threshold_recommendation(p)
        check("refuses to move threshold on thin data",
              rec["recommendation"] == "insufficient_data")
        for i in range(25):
            store.record(f"f{i}", 0.9, "DO_NOT_SHIP", "x", "en",
                         outcome="legitimate", top_factor="amount_inr", path=p)
        rec = store.threshold_recommendation(p, current_threshold=0.26)
        check("recommends raising threshold under heavy false alarms",
              rec["recommendation"] == "raise_threshold")
        check("suggested threshold moves in the right direction",
              rec["suggested_threshold"] > 0.26)
        bad_input = False
        try:
            store.record("o3", 0.5, "HOLD_REVIEW", "x", "en", outcome="banana", path=p)
        except ValueError:
            bad_input = True
        check("rejects an invalid outcome value", bad_input)

    print("\n8. Drift monitor")
    base = df.head(9000)
    check("identical distributions give PSI ~ 0",
          drift.psi(base["amount_inr"].values, base["amount_inr"].values) < 0.01)
    drifted = drift.simulate_drifted(df.tail(3000))
    rep = drift.compare(base, drifted, features)
    check("detects the injected drift", rep["n_drifting"] >= 2)
    check("recommends retraining on significant drift",
          rep["verdict"] == "retrain recommended")
    check("leaves untouched features alone",
          rep["features"]["email_domain_is_disposable"]["band"] == "stable")

    print(f"\n{passed} passed, {failed} failed\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
