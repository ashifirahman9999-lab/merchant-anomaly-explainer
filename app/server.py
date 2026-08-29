"""
Merchant-facing web UI.

Run:  python app/server.py    then open http://localhost:8000

Deliberately built on Python's standard library. Streamlit or Flask would be
fewer lines, but a demo that dies on `pip install` at the wrong moment is worth
less than one that runs anywhere Python does. Same reason the LLM and shap are
both optional: the thing has to work when a dependency is missing.

The UI shows the attribution block next to the sentence on purpose. A merchant
never needs to look at it, but anyone evaluating this can see immediately that
the sentence contains nothing the model did not actually use.
"""

import json
import os
import sys
import warnings
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from explain import i18n  # noqa: E402
from explain.llm_translator import explain  # noqa: E402
from explain.shap_pipeline import load_artifacts, score_and_explain  # noqa: E402
from feedback import store  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL, FEATURES, THRESHOLD, BACKGROUND = load_artifacts()
DF = pd.read_csv(os.path.join(ROOT, "data", "transactions.csv"))
SCORES = MODEL.predict_proba(DF[FEATURES])[:, 1]
DF = DF.assign(_score=SCORES)

# A fixed demo queue spanning the risk range. Showing only dramatic fraud cases
# is how the decision-consistency bug survived as long as it did.
QUEUE = pd.concat([
    DF.nlargest(2, "_score"),
    DF[(DF._score > THRESHOLD) & (DF._score < 0.6)].head(2),
    DF[(DF._score < THRESHOLD) & (DF._score > 0.10)].head(2),
    DF.nsmallest(2, "_score"),
]).drop_duplicates(subset="order_id").reset_index(drop=True)


def _warm_cache():
    """Compute every attribution once at startup.

    Attribution is the expensive step and it does not depend on language, so
    paying for it here means the first page load and every language switch are
    both instant. Better to make the operator wait ten seconds at boot than the
    merchant wait three seconds per click.
    """
    print(f"  warming attribution cache ({len(QUEUE)} orders)...", end="", flush=True)
    for _, row in QUEUE.iterrows():
        score_and_explain(MODEL, FEATURES, THRESHOLD, BACKGROUND, row)
    print(" done")

CSS = """
:root{--bg:#0f1115;--card:#181b22;--line:#272b35;--tx:#e8eaf0;--dim:#9aa3b2;
--hi:#e5484d;--med:#f5a524;--lo:#30a46c;--acc:#4c7dff}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);
font-family:ui-sans-serif,system-ui,"Segoe UI",Roboto,"Noto Sans Devanagari","Noto Sans Bengali",sans-serif;
line-height:1.55}
.wrap{max-width:1040px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:23px;margin:0 0 4px}
.sub{color:var(--dim);font-size:14px;margin-bottom:22px}
.bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:22px;
padding:12px;background:var(--card);border:1px solid var(--line);border-radius:10px}
.bar span{color:var(--dim);font-size:13px;margin-right:4px}
a.pill{padding:5px 12px;border-radius:20px;background:#222630;color:var(--tx);
text-decoration:none;font-size:13px;border:1px solid var(--line)}
a.pill.on{background:var(--acc);border-color:var(--acc);color:#fff}
.warn{background:#2a2213;border:1px solid #5a4520;color:#f5c76a;padding:9px 12px;
border-radius:8px;font-size:13px;margin-bottom:18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;
padding:18px;margin-bottom:16px}
.top{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
.oid{font-family:ui-monospace,monospace;color:var(--dim);font-size:13px}
.amt{font-size:19px;font-weight:600}
.badge{padding:3px 11px;border-radius:20px;font-size:12px;font-weight:600}
.b-hi{background:rgba(229,72,77,.16);color:var(--hi)}
.b-med{background:rgba(245,165,36,.16);color:var(--med)}
.b-lo{background:rgba(48,163,108,.16);color:var(--lo)}
.say{font-size:16px;margin:15px 0 12px;padding:13px 15px;background:#1e222b;
border-left:3px solid var(--acc);border-radius:0 8px 8px 0}
.act{font-size:14px;font-weight:600;margin-bottom:14px}
details{border-top:1px solid var(--line);padding-top:11px;margin-top:4px}
summary{cursor:pointer;color:var(--dim);font-size:13px;user-select:none}
table{width:100%;border-collapse:collapse;margin-top:11px;font-size:13px}
td{padding:6px 4px;border-bottom:1px solid #21252e}
td.v{text-align:right;color:var(--dim);white-space:nowrap}
td.c{text-align:right;font-family:ui-monospace,monospace;width:74px}
.up{color:var(--hi)}.dn{color:var(--lo)}
.prov{color:var(--dim);font-size:12px;margin-top:10px;font-family:ui-monospace,monospace}
.fb{margin-top:13px;padding-top:12px;border-top:1px solid var(--line);
display:flex;gap:7px;align-items:center;flex-wrap:wrap}
.fb span{font-size:12px;color:var(--dim);margin-right:3px}
.fb a{font-size:12px;padding:4px 11px;border:1px solid var(--line);border-radius:6px;
color:var(--tx);text-decoration:none;background:#222630}
.rep{font-family:ui-monospace,monospace;font-size:12px;white-space:pre-wrap;
color:var(--dim);margin:0}
"""


def band_of(score):
    if score >= 0.85:
        return "HIGH", "b-hi"
    if score >= 0.55:
        return "MEDIUM", "b-med"
    if score >= THRESHOLD:
        return "LOW", "b-med"
    return "CLEAR", "b-lo"


def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def render_card(row, lang, use_llm):
    res = score_and_explain(MODEL, FEATURES, THRESHOLD, BACKGROUND, row, lang=lang)
    out = explain(res, lang=lang, use_llm=use_llm)
    label, cls = band_of(res["risk_score"])

    rows = ""
    for f in res["factors"]:
        up = f["contribution"] > 0
        rows += (f"<tr><td>{esc(f['label'])}</td>"
                 f"<td class='v'>{esc(f['value_display'])}</td>"
                 f"<td class='c {'up' if up else 'dn'}'>{f['contribution']:+.3f}</td></tr>")

    oid = esc(row["order_id"])
    q = f"order={oid}&lang={lang}"
    fb = (f"<div class='fb'><span>What happened?</span>"
          f"<a href='/feedback?{q}&outcome=legitimate'>It was a real customer</a>"
          f"<a href='/feedback?{q}&outcome=fraud'>It was fraud</a>"
          f"<a href='/feedback?{q}&clarity=unclear'>I didn't understand this</a></div>")

    return f"""<div class="card">
<div class="top"><div><span class="amt">₹{row['amount_inr']:,.0f}</span>
&nbsp;<span class="oid">{oid}</span></div>
<span class="badge {cls}">{label} · {res['risk_score']:.0%}</span></div>
<div class="say">{esc(out['explanation'])}</div>
<div class="act">→ {esc(out['action'])}</div>
<details><summary>What the model actually used ({len(res['factors'])} factors)</summary>
<table>{rows}</table>
<div class="prov">attribution: {esc(res['backend'])}<br>explanation: {esc(out['explanation_source'])}</div>
</details>{fb}</div>"""


def render_page(lang, use_llm, msg=""):
    langs = "".join(
        f"<a class='pill {'on' if k == lang else ''}' href='/?lang={k}'>{esc(v)}</a>"
        for k, v in i18n.LANGUAGES.items())

    warn = ""
    if not i18n.REVIEWED.get(lang, False):
        warn = ("<div class='warn'>Machine-drafted translation — not yet checked "
                "by a fluent speaker. English is the reviewed baseline.</div>")

    banner = f"<div class='warn'>{esc(msg)}</div>" if msg else ""
    cards = "".join(render_card(r, lang, use_llm) for _, r in QUEUE.iterrows())
    rep = json.dumps(store.report(), indent=2, ensure_ascii=False)

    return f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Merchant Anomaly Explainer</title><style>{CSS}</style></head><body>
<div class="wrap">
<h1>Merchant Anomaly Explainer</h1>
<div class="sub">Fraud flags a shopkeeper can act on. Every sentence is grounded
in the model's own attributions — open a card to check.</div>
<div class="bar"><span>Language</span>{langs}
<a class="pill" href="/report">Feedback report</a></div>
{warn}{banner}{cards}
<div class="card"><details><summary>Feedback collected so far</summary>
<pre class="rep">{esc(rep)}</pre></details></div>
</div></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, code=200, ctype="text/html; charset=utf-8"):
        raw = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        lang = q.get("lang", ["en"])[0]
        if lang not in i18n.LANGUAGES:
            lang = "en"
        use_llm = q.get("llm", ["1"])[0] != "0"

        if u.path == "/":
            self._send(render_page(lang, use_llm))

        elif u.path == "/feedback":
            oid = q.get("order", [""])[0]
            match = QUEUE[QUEUE.order_id == oid]
            if match.empty:
                self._send(render_page(lang, use_llm, "Unknown order."))
                return
            row = match.iloc[0]
            res = score_and_explain(MODEL, FEATURES, THRESHOLD, BACKGROUND, row, lang=lang)
            out = explain(res, lang=lang, use_llm=False)
            store.record(
                order_id=oid,
                risk_score=res["risk_score"],
                action_key=out["action_key"],
                explanation=out["explanation"],
                lang=lang,
                outcome=q.get("outcome", ["unknown"])[0],
                clarity=q.get("clarity", [None])[0],
                top_factor=res["factors"][0]["feature"],
            )
            self.send_response(303)
            self.send_header("Location", f"/?lang={lang}")
            self.end_headers()

        elif u.path == "/report":
            payload = {
                "feedback": store.report(),
                "threshold_recommendation": store.threshold_recommendation(
                    current_threshold=THRESHOLD),
            }
            self._send(json.dumps(payload, indent=2, ensure_ascii=False),
                       ctype="application/json; charset=utf-8")
        else:
            self._send("<h1>404</h1>", 404)

    def log_message(self, *a):
        pass  # keep the console clean during a demo


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print()
    _warm_cache()
    print(f"\n  Merchant Anomaly Explainer → http://localhost:{port}")
    print(f"  {len(QUEUE)} orders queued · threshold {THRESHOLD:.3f}")
    print(f"  languages: {', '.join(i18n.LANGUAGES)}")
    print("  ctrl-c to stop\n")
    HTTPServer(("0.0.0.0", port), Handler).serve_forever()
