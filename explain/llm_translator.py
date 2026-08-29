"""
Turns attributed risk factors into merchant-facing language, in the merchant's
own language.

Design rule: the LLM is a TRANSLATOR, not a REASONER. It never sees the raw
transaction and is never asked why something is risky. It receives only the
factors the attribution layer produced, and must rewrite them in plain words.

Three safeguards on top:

1. Bounded actions. The action is decided by risk band, deterministically,
   before the LLM is ever called. The LLM cannot change it. A hallucinated
   sentence is a bad day; hallucinated advice about someone's money is a real
   loss.

2. Faithfulness gate. Every generated explanation must reference the top factor
   the model actually used. If it does not, we discard it and fall back to the
   template. This stops a fluent explanation that has quietly drifted from the
   model's real reasoning.

3. Decision-consistency gate. The explanation must not claim an order was
   flagged when it was not. This is a separate property from faithfulness --
   see the failure writeup in the README. An explanation can name only real
   factors and still contradict the decision.

If no API key is set, the template path runs. The system is fully functional
without an LLM: the LLM improves phrasing, it does not supply the logic.
"""

import os

from explain import i18n

ACTION_KEYS = ["SAFE_TO_SHIP", "VERIFY_FIRST", "HOLD_REVIEW", "DO_NOT_SHIP"]

# Words meaning "this was blocked". If these appear in a cleared order's
# explanation, the decision-consistency gate rejects it.
FLAG_WORDS = {
    "en": ["flagged", "blocked", "do not ship", "don't ship", "suspicious", "fraud"],
    "hi": ["रोका", "रोक", "धोखाधड़ी", "संदिग्ध", "मत भेज"],
    "as": ["ৰখোৱা", "ৰাখক", "প্ৰতাৰণা", "সন্দেহ", "নপঠিয়াব"],
    "hinglish": ["roka", "rok ", "fraud", "suspicious", "mat bhej"],
}


def default_action(risk_score: float, threshold: float = 0.26) -> str:
    """Deterministic. Decided by risk band before the LLM is involved."""
    if risk_score < threshold:
        return "SAFE_TO_SHIP"
    if risk_score < 0.55:
        return "VERIFY_FIRST"
    if risk_score < 0.85:
        return "HOLD_REVIEW"
    return "DO_NOT_SHIP"


def template_explanation(result: dict, lang: str = "en") -> str:
    """Deterministic fallback. Always faithful, because it only restates the
    attribution output, and always decision-consistent, because it branches on
    the flag.

    Note the flagged/not-flagged split. An early version said "this order was
    flagged because of X" for every order, including ones that passed. A
    shopkeeper reading that on a cleared order would hold a good customer's
    parcel for no reason. The wording has to track the decision, not just the
    factor list.
    """
    up = [f for f in result["factors"] if f["contribution"] > 0][:3]

    def fmt(f):
        return f"{f['label']} ({f['value_display']})"

    if not result["flagged"]:
        if not up:
            return i18n.template("clear_none", lang)
        return i18n.template("clear_mild", lang).format(top=fmt(up[0]))

    if not up:
        return i18n.template("flagged_nofactor", lang)

    parts = [fmt(f) for f in up]
    if len(parts) == 1:
        body = parts[0]
    else:
        body = ", ".join(parts[:-1]) + f" {i18n.template('and', lang)} {parts[-1]}"
    return i18n.template("flagged", lang).format(body=body)


def _build_prompt(result: dict, lang: str) -> str:
    lines = [
        f"- {f['label_en']}: {f['value_display_en']} — this {f['direction']} "
        f"(weight {abs(f['contribution']):.2f})"
        for f in result["factors"]
    ]
    factors_block = "\n".join(lines)
    lang_name = i18n.LANGUAGES.get(lang, "English")
    status = "was flagged for review" if result["flagged"] else "passed and was NOT flagged"

    return f"""You are writing for a small shop owner in India who is not technical.

A fraud model scored an order at {result['risk_score']:.0%} risk. The order {status}.

These are the ONLY factors the model used, with how much each one mattered:

{factors_block}

Write ONE short sentence (max 30 words) in {lang_name} explaining the result.

Rules:
- The order {status}. Your sentence must be consistent with that. Never say an
  order was blocked or flagged if it passed.
- Mention the highest-weighted factor explicitly, including its value.
- Use only the factors listed. Do not add any reason that is not above.
- No jargon: no "model", "score", "probability", "feature", "algorithm".
- Plain conversational language a shopkeeper would actually use.
- Keep money amounts and numbers in Latin digits.

Return only the sentence, nothing else."""


def is_faithful(text: str, result: dict) -> bool:
    """Gate 1: does the explanation reference the top factor the model used?

    Checks the displayed value first, since values like "11d" or "₹927" survive
    translation into any script. Falls back to English keyword overlap.
    """
    if not text or not text.strip():
        return False
    top = result["factors"][0]
    low = text.lower()

    val = top.get("value_display_en", "").lower()
    for token in [t for t in val.replace("(", " ").replace(")", " ").split() if len(t) > 1]:
        if token in low:
            return True

    stop = {"the", "of", "how", "long", "this", "a", "we", "and", "in", "last",
            "for", "ve", "their", "has", "had", "since", "was", "vs"}
    keywords = [w.strip("'").lower() for w in top.get("label_en", top["label"]).split()
                if w.lower() not in stop and len(w) > 3]
    return any(k[:6] in low for k in keywords)


def is_decision_consistent(text: str, result: dict, lang: str = "en") -> bool:
    """Gate 2: does the explanation agree with the decision that was made?

    This exists because gate 1 does not catch it. An explanation can name only
    real factors -- fully faithful -- and still tell a merchant their cleared
    order was flagged. Faithful to the attribution and correct about the
    outcome are two different properties.
    """
    if result["flagged"]:
        return True
    low = text.lower()
    return not any(w in low for w in FLAG_WORDS.get(lang, FLAG_WORDS["en"]))


def explain(result: dict, lang: str = "en", use_llm: bool = True) -> dict:
    """Returns the merchant-facing sentence, the bounded action, and provenance."""
    action_key = default_action(result["risk_score"], result.get("threshold", 0.26))
    sentence = template_explanation(result, lang)
    source = "template"

    if use_llm and os.environ.get("ANTHROPIC_API_KEY"):
        try:
            import anthropic

            client = anthropic.Anthropic()
            msg = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=300,
                messages=[{"role": "user", "content": _build_prompt(result, lang)}],
            )
            candidate = "".join(
                b.text for b in msg.content if getattr(b, "type", "") == "text"
            ).strip()

            if not is_faithful(candidate, result):
                source = "template (llm failed faithfulness gate)"
            elif not is_decision_consistent(candidate, result, lang):
                source = "template (llm failed decision-consistency gate)"
            else:
                sentence = candidate
                source = "llm (both gates passed)"
        except Exception as e:
            source = f"template (llm unavailable: {type(e).__name__})"

    return {
        "order_id": result.get("order_id", ""),
        "lang": lang,
        "lang_reviewed": i18n.REVIEWED.get(lang, False),
        "explanation": sentence,
        "action_key": action_key,
        "action": i18n.action_text(action_key, lang),
        "explanation_source": source,
        "risk_score": result["risk_score"],
        "flagged": result["flagged"],
        "factors": result["factors"],
    }
