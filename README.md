# Merchant Anomaly Explainer

**Fraud risk scoring that a shopkeeper can actually act on — in their own language.**

Razorpay serves millions of small Indian businesses. Most have no risk team, no
analyst, and no one to ask. When an order gets flagged, the merchant sees a
status and a number, and then has to decide right now whether to ship.

Two things go wrong. They ignore the flag and eat the fraud, or they cancel a
real customer's order out of caution. Both cost money. The detection was never
the problem; the handoff to a human was.

This keeps the detection and rebuilds the handoff. Every flag becomes one
plain-language sentence grounded in what the model actually used, plus one
concrete action, in English, Hindi, Assamese or Hinglish.

---

## The core idea

Most explainability demos wire a fraud score into an LLM and ask it to explain
the risk. The LLM does not know why the model fired, so it produces something
plausible instead of something true. When it is wrong, it is confidently wrong,
and the merchant has no way to tell.

The fix is to make the LLM a translator rather than a reasoner:

```
transaction
    ↓
[1] risk model              HistGradientBoosting → calibrated risk score
    ↓
[2] attribution             Shapley values → the 4 factors the model actually used
    ↓
[3] bounded action          risk band → one of 4 fixed actions (decided BEFORE the LLM)
    ↓
[4] translation             LLM rewrites THOSE FACTORS in the merchant's language
    ↓                       (never sees the raw transaction, never asked "why")
[5] faithfulness gate       does it cite the top factor? if not → discard
    ↓
[6] consistency gate        does it agree with the decision? if not → discard
    ↓
merchant sees: one sentence + one action
    ↓
[7] feedback loop           what actually happened → disagreement analysis
[8] drift monitor           has the traffic moved away from training?
```

Steps 2, 3, 5, 6 are the parts that matter. Step 4 is the easy part.

---

## Results

Held-out test set of 3,000 orders, 7.8% fraud rate. Threshold chosen by
minimising merchant cost, not F1 — a blocked good customer and an approved
fraud are not equally bad, so optimising a symmetric metric is the wrong move.

| Metric | Value |
|---|---|
| Precision | 0.978 |
| Recall | 0.773 |
| PR-AUC | 0.804 |
| ROC-AUC | 0.879 |
| Decision threshold | 0.261 |
| Good customers blocked per fraud caught | 0.02 |
| Fraud missed | 22.8% |

**Read the last two rows before the first two.** The model catches roughly three
fraud attempts in four and almost never blocks a good customer — 4 false
positives against 180 true positives. That trade is deliberate. With
`COST_FALSE_NEGATIVE = 6 × COST_FALSE_POSITIVE` the optimiser still lands on a
conservative threshold, which tells you the classes separate cleanly enough here
that precision is cheap.

**What these numbers are not.** The data is synthetic (see below), so treat them
as evidence the pipeline works end to end, not as a claim about real Razorpay
traffic. Real fraud is adversarial, drifts weekly, and has far messier labels.
Recall would be lower and would decay — which is exactly why the drift monitor
in section 8 exists.

Test suite: **36/36 passing** (`python evaluation/test_suite.py`).

---

## Why synthetic data

The obvious choice was a public fraud dataset. The standard ones (Kaggle Credit
Card Fraud, IEEE-CIS) ship with PCA-anonymised columns — `V1` through `V28`.

That kills this project. You cannot tell a shopkeeper "your order was flagged
because V17 contributed +0.32." The entire premise needs features with business
meaning. So the generator produces 12 named features with realistic
correlations, overlapping class distributions (no single feature separates them,
so the model must combine evidence), and 2% label noise to mimic imperfect
chargeback labels.

Trade-off, stated plainly: I control the signal, so the model looks better than
it would on real traffic. Swapping in a real labelled dataset with named
features is a drop-in change to `model/train.py`.

---

## Running it

```bash
pip install -r requirements.txt
bash run_all.sh              # data → train → tests → drift → demo
python app/server.py         # web UI at localhost:8000
```

Individual pieces:

```bash
python data/generate_data.py
python model/train.py                    # honest metrics → evaluation/metrics.json
python app/demo_cli.py                   # 4 orders, English
python app/demo_cli.py --lang as         # Assamese
python app/demo_cli.py --all-langs       # same order in all four
python evaluation/test_suite.py
python monitoring/drift.py
python feedback/store.py                 # feedback report
```

**Three things are optional by design.** `ANTHROPIC_API_KEY` (falls back to
templates), `shap` (falls back to a bundled Monte-Carlo Shapley estimator that
computes the same quantity by sampling), and any web framework at all — the UI
is standard library only. An explanation layer that breaks when a dependency is
missing is not one a merchant can rely on, so none of them are load-bearing.

---

## Language

Most of Razorpay's merchant base does not read English comfortably. A fraud
explanation the shopkeeper cannot read is the same as no explanation, so this
ships in English, Hindi, Assamese and Hinglish.

Every user-visible string lives in `explain/i18n.py`. Adding a language is a
translation task, not a code change.

Numbers stay in Latin digits in every language — Indian merchants read ₹927 as
₹927 regardless of script, and Devanagari numerals in a rupee figure look wrong
to most readers.

**The Hindi and Assamese strings are machine-drafted and marked as unreviewed in
both the UI and the CLI.** I speak Assamese and can vouch for that one; the
Hindi needs a fluent check before it goes near a real merchant. Bad Hindi in a
fraud warning is worse than English a merchant half-understands, because it
reads as untrustworthy. `i18n.REVIEWED` tracks this per language and the UI
displays a banner for anything not yet signed off — an unreviewed translation
presented as finished is its own kind of dishonesty.

---

## What broke, and how I got out

**The explanation said "flagged" for orders that were never flagged.**

The template built its sentence from the top positively-contributing factors.
That works for a flagged order. But every order has *some* factor pushing risk
upward, even a clean one — so a cleared order came back as:

> "This order was flagged mainly because of delivery pincode risk rating
> (83/100), and time since their last order (93.9 hours ago)."

Risk score 15%. Below threshold. The action line directly below it correctly
said "go ahead and ship." The two contradicted each other, and the sentence is
the part a merchant actually reads.

What bothered me is that it passed my faithfulness check. That check asks
whether the text matches the model's *attribution* — and it did. Every factor
named was real. The explanation was faithful to the attribution and wrong about
the decision.

I only found it by reading demo output for a low-risk order. The failure is
invisible if you demo the dramatic fraud cases, which is exactly what you are
tempted to do when a demo is due.

The fix was small: branch the template on `flagged`, and give cleared orders
wording that matches. The useful part was realising I needed a *second,
independent gate*. `is_faithful` and `is_decision_consistent` now check
different properties, because I had assumed one gate covered explanation
correctness when it covered one axis of it. Both run on every LLM output, in
every language, and there is a regression test that pushes 40 cleared orders
through the template and asserts none claim a flag.

That is also why `demo_cli.py` and the web queue both deliberately span the risk
range instead of showing the exciting cases. The bug survived because my demo
never looked at a boring order.

---

## Design decisions worth defending

**Tree model over a neural net.** 12 tabular features. A tree ensemble matches
or beats a small NN here, trains in seconds, and supports exact TreeSHAP. A net
would need slow approximate KernelSHAP for no accuracy gain. Using a neural
network here would have been a worse choice dressed up as a more impressive one.

**Cost-optimised threshold over F1.** F1 treats both errors as equal. Merchants
do not. The threshold minimises `FP×1 + FN×6`, and those weights are a config
value a merchant could tune per category — a jewellery seller and a stationery
seller have very different ratios.

**Actions decided before the LLM runs.** The risk band picks the action
deterministically; the LLM only phrases the explanation and cannot change what
the merchant is told to do. A hallucinated sentence is a bad day; hallucinated
advice about someone's money is a real loss.

**Feedback that suggests rather than acts.** `threshold_recommendation()`
refuses to say anything below 20 labelled outcomes and never applies a change
itself. Merchant feedback is biased — people report the annoying false alarm far
more often than the boring correct decision — so treating it as clean training
data would drag the threshold around based on who complained loudest. It also
separates *was the model right* from *did you understand this*, because a system
can be accurate and unusable, and collapsing both into one thumbs-up loses the
ability to tell which is broken.

**Where I chose not to use AI.** The action decision, the threshold, the
attribution, the drift detection and the feedback analysis are all
deterministic. Only the final phrasing is generated, and even that is
double-gated with a template fallback. AI is used where natural language is
genuinely needed and nowhere else.

---

## Honest limitations

- Synthetic data, so metrics are optimistic — see above
- Hindi and Assamese are machine-drafted pending native review; flagged in the UI
- Both gates are heuristics. Faithfulness is value-and-keyword matching, consistency is a flag-word blocklist. They catch gross drift, not subtle misemphasis. Semantic verification via a second model is the real answer and is not built
- Drift monitoring detects that a distribution moved, not whether the move hurts accuracy. A feature can drift harmlessly, and a model can degrade with no drift at all if the feature-fraud relationship changes. It is an early warning to go look, not a verdict
- The feedback loop collects and analyses but does not retrain. Closing that loop needs production volume and a human approval step
- Attributions are cached per order in memory and warmed at startup. That makes language switching instant, but the cache is unbounded and process-local — real volume needs TreeSHAP, an eviction policy, and a shared store
- Single-merchant view. Cross-merchant fraud rings are exactly the pattern this design cannot see

---

## Layout

```
data/generate_data.py           synthetic named-feature transactions
model/train.py                  training, honest metrics, threshold selection
explain/shap_pipeline.py        Shapley attribution (TreeSHAP or sampled)
explain/i18n.py                 all merchant-facing strings, 4 languages
explain/llm_translator.py       grounded translation + both gates
app/server.py                   web UI (standard library only)
app/demo_cli.py                 CLI demo
feedback/store.py               feedback log, disagreement analysis
monitoring/drift.py             PSI drift detection
evaluation/test_suite.py        36 tests
evaluation/metrics.json         generated by train.py
```
