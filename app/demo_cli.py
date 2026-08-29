"""
End-to-end CLI demo.

  python app/demo_cli.py                  English, 4 orders
  python app/demo_cli.py --lang as        Assamese
  python app/demo_cli.py --all-langs      same order in every language
  python app/demo_cli.py --no-llm         force template explanations

Shows the full path per order:
  transaction -> risk -> attributed factors -> merchant sentence -> action
"""

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from explain import i18n  # noqa: E402
from explain.llm_translator import explain  # noqa: E402
from explain.shap_pipeline import load_artifacts, score_and_explain  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def band(score, threshold):
    if score >= 0.85:
        return "HIGH"
    if score >= 0.55:
        return "MEDIUM"
    return "LOW" if score >= threshold else "CLEAR"


def show(row, model, features, threshold, background, lang, use_llm):
    res = score_and_explain(model, features, threshold, background, row, lang=lang)
    out = explain(res, lang=lang, use_llm=use_llm)

    print("=" * 74)
    print(f"ORDER {row['order_id']}   Rs {row['amount_inr']:,.0f}")
    print(f"risk {res['risk_score']:.0%}  [{band(res['risk_score'], threshold)}]"
          f"   flagged={res['flagged']}   {res['backend']}")
    print("-" * 74)
    print("What the model actually used:")
    for f in res["factors"]:
        arrow = "^" if f["contribution"] > 0 else "v"
        print(f"  {arrow} {f['label_en']:<46}{f['value_display_en']:>14}"
              f"  ({f['contribution']:+.3f})")
    print("-" * 74)
    print(f"[{lang}] {out['explanation']}")
    print(f"Action: {out['action']}")
    print(f"Source: {out['explanation_source']}")
    if not out["lang_reviewed"]:
        print("        (machine-drafted translation, pending native review)")
    if "is_fraud" in row:
        print(f"Truth:  {'FRAUD' if row['is_fraud'] else 'legitimate'}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--lang", default="en", choices=list(i18n.LANGUAGES))
    ap.add_argument("--all-langs", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()

    model, features, threshold, background = load_artifacts()
    df = pd.read_csv(os.path.join(ROOT, "data", "transactions.csv"))
    df = df.assign(_s=model.predict_proba(df[features])[:, 1])

    # Deliberately spans the risk range. Demoing only dramatic fraud cases is
    # how the decision-consistency bug survived as long as it did.
    picks = pd.concat([
        df.nlargest(1, "_s"),
        df[(df._s > threshold) & (df._s < 0.6)].head(1),
        df[(df._s < threshold) & (df._s > 0.1)].head(1),
        df.nsmallest(1, "_s"),
    ]).head(args.n)

    if args.all_langs:
        row = picks.iloc[0]
        for lg in i18n.LANGUAGES:
            show(row, model, features, threshold, background, lg, not args.no_llm)
        return

    for _, row in picks.iterrows():
        show(row, model, features, threshold, background, args.lang, not args.no_llm)


if __name__ == "__main__":
    main()
