"""
Merchant feedback loop.

A risk tool that never learns what the merchant actually did is a tool that
repeats the same mistake forever. The merchant is the only source of ground
truth that arrives quickly -- chargeback labels take weeks, but "I shipped it
and it was fine" arrives the same day.

Two distinct signals get captured, and keeping them separate is the point:

  outcome   -- was the model right? (fraud / legitimate / unknown)
  clarity   -- did the merchant understand the explanation? (yes / no)

A system can be accurate and unusable, or clear and wrong. Collapsing these
into one "was this helpful" thumbs-up loses the ability to tell which one is
broken. The disagreement report below breaks them out separately.

Storage is JSONL. Append-only, human-readable, no database to stand up. At real
volume this would be a proper store, but the schema would not change.
"""

import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(HERE, "feedback.jsonl")

VALID_OUTCOMES = {"fraud", "legitimate", "unknown"}
VALID_CLARITY = {"clear", "unclear"}


def record(order_id, risk_score, action_key, explanation, lang,
           outcome="unknown", clarity=None, top_factor=None, note="", path=LOG_PATH):
    """Append one feedback event. Returns the stored record."""
    if outcome not in VALID_OUTCOMES:
        raise ValueError(f"outcome must be one of {sorted(VALID_OUTCOMES)}")
    if clarity is not None and clarity not in VALID_CLARITY:
        raise ValueError(f"clarity must be one of {sorted(VALID_CLARITY)}")

    entry = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "order_id": order_id,
        "risk_score": round(float(risk_score), 4),
        "action_key": action_key,
        "explanation": explanation,
        "lang": lang,
        "outcome": outcome,
        "clarity": clarity,
        "top_factor": top_factor,
        "note": note,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def load(path=LOG_PATH):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # skip corrupt lines rather than crashing the report
    return out


def report(path=LOG_PATH):
    """Turn raw feedback into the numbers you would actually act on."""
    rows = load(path)
    if not rows:
        return {"n": 0, "message": "No feedback recorded yet."}

    labelled = [r for r in rows if r["outcome"] in ("fraud", "legitimate")]

    # A disagreement is where the model's action and the real outcome diverge.
    # These are the rows worth a human's attention.
    blocked = {"HOLD_REVIEW", "DO_NOT_SHIP"}
    false_alarms = [r for r in labelled
                    if r["action_key"] in blocked and r["outcome"] == "legitimate"]
    missed = [r for r in labelled
              if r["action_key"] == "SAFE_TO_SHIP" and r["outcome"] == "fraud"]

    # Which factors show up most often when the model is wrong? A factor that
    # dominates the false-alarm list is a candidate for down-weighting.
    fa_factors = Counter(r["top_factor"] for r in false_alarms if r["top_factor"])
    miss_factors = Counter(r["top_factor"] for r in missed if r["top_factor"])

    clarity_rows = [r for r in rows if r["clarity"]]
    by_lang = defaultdict(lambda: {"clear": 0, "unclear": 0})
    for r in clarity_rows:
        by_lang[r["lang"]][r["clarity"]] += 1

    clarity_rate = {
        lang: round(v["clear"] / max(v["clear"] + v["unclear"], 1), 3)
        for lang, v in by_lang.items()
    }

    return {
        "n": len(rows),
        "n_labelled": len(labelled),
        "false_alarms": len(false_alarms),
        "missed_fraud": len(missed),
        "agreement_rate": round(
            1 - (len(false_alarms) + len(missed)) / max(len(labelled), 1), 3
        ),
        "false_alarm_top_factors": fa_factors.most_common(3),
        "missed_fraud_top_factors": miss_factors.most_common(3),
        "clarity_rate_by_language": clarity_rate,
        "n_clarity_responses": len(clarity_rows),
    }


def threshold_recommendation(path=LOG_PATH, current_threshold=0.261):
    """Suggest a threshold nudge from merchant-confirmed outcomes.

    Deliberately conservative and deliberately NOT automatic. Merchant feedback
    is biased -- people report the annoying false alarm far more often than the
    boring correct decision -- so treating it as clean training data would drag
    the threshold around based on who complained loudest. This surfaces a
    suggestion for a human to accept or ignore, and refuses to say anything at
    all below 20 labelled samples.
    """
    rows = [r for r in load(path) if r["outcome"] in ("fraud", "legitimate")]
    if len(rows) < 20:
        return {
            "recommendation": "insufficient_data",
            "n": len(rows),
            "message": f"Need 20+ labelled outcomes, have {len(rows)}. "
                       "Not enough to move a threshold responsibly.",
            "suggested_threshold": current_threshold,
        }

    blocked = {"HOLD_REVIEW", "DO_NOT_SHIP"}
    fa = sum(1 for r in rows if r["action_key"] in blocked and r["outcome"] == "legitimate")
    miss = sum(1 for r in rows if r["action_key"] == "SAFE_TO_SHIP" and r["outcome"] == "fraud")

    fa_rate = fa / len(rows)
    miss_rate = miss / len(rows)

    if fa_rate > 0.15 and fa_rate > miss_rate * 2:
        return {
            "recommendation": "raise_threshold",
            "n": len(rows),
            "message": f"{fa_rate:.0%} of reviewed orders were false alarms. "
                       "Consider raising the threshold to block fewer good customers.",
            "suggested_threshold": round(min(current_threshold + 0.05, 0.9), 3),
        }
    if miss_rate > 0.10 and miss_rate > fa_rate * 2:
        return {
            "recommendation": "lower_threshold",
            "n": len(rows),
            "message": f"{miss_rate:.0%} of reviewed orders were missed fraud. "
                       "Consider lowering the threshold to catch more.",
            "suggested_threshold": round(max(current_threshold - 0.05, 0.05), 3),
        }
    return {
        "recommendation": "hold",
        "n": len(rows),
        "message": "Error rates are balanced. No threshold change indicated.",
        "suggested_threshold": current_threshold,
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, ensure_ascii=False))
    print(json.dumps(threshold_recommendation(), indent=2, ensure_ascii=False))
