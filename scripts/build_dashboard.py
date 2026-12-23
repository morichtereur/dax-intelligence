"""Build dashboard.html: six recorded questions and the test on the 2026 reports.

The app is not hosted. It needs the reports, an index of them, and a model key behind
a public text box. So the page shows recorded answers: every answer, citation, verdict
and excerpt came out of the pipeline, and the page says that it is a recording.

Every citation is a button that opens the excerpt it was checked against.

Run:  make dashboard              (calls the configured model, once per question)
      make dashboard-recheck      (no model: new citation check on the recorded answers, needs data/raw/)
      make dashboard-rerender     (no model: renders the recorded answers again)
"""

from __future__ import annotations

import base64
import html
import json
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.llm import (  # noqa: E402
    CITATION_RE, MODEL, ask, check_citations, estimate_cost, exact_pages, references, verify_citations,
)
from app.retriever import (  # noqa: E402
    LOW_CONFIDENCE,
    MIN_RELEVANCE,
    collection,
    retrieve,
)

# Two of these are chosen for what they should fail at. Tesla is not in the reports but
# shares its vocabulary with three carmakers that are. Bread shares nothing.
QUERIES = [
    {
        "q": "How do Siemens and SAP frame their AI investment strategy?",
        "compare": True,
        "note": "This question used to fail, because all eight excerpts came from SAP. Each company named in a "
        "question is now searched on its own, so both get four.",
    },
    {
        "q": "Compare how BMW and Mercedes-Benz frame EV investment costs",
        "compare": True,
        "note": "Read this one with care. It says that BMW gives no amount. That is true for the excerpts, not for "
        "the report, which prints €10,663 million of capital expenditure for 2025.",
    },
    {
        "q": "What does Allianz's CFO say about macroeconomic risk?",
        "compare": False,
        "note": "The reports have a risk chapter, but the excerpts hold no statement by the CFO.",
    },
    {
        "q": "Which companies disclosed structural cost reduction programs?",
        "compare": True,
        "note": "An open question across all reports. The search decides which companies are in the answer, "
        "so the list is not complete.",
    },
    {
        "q": "What does Tesla say about its battery supply chain?",
        "compare": False,
        "note": "Tesla is not among the 15 companies. Carmakers write alike, so excerpts came back, "
        "and the model had to notice.",
    },
    {
        "q": "How do I bake sourdough bread at home?",
        "compare": False,
        "note": "Nothing in the reports comes close, so the model was never asked.",
    },
]

# The index keys each report by a compact company key. These are the names
# those companies publish under, and are presentation only — the key is what
# the retrieval actually matched on.
DISPLAY_NAMES = {
    "Mercedes": "Mercedes-Benz",
    "Merck": "Merck KGaA",
    "MunichRe": "Munich Re",
    "SiemensEnergy": "Siemens Energy",
    "VW": "Volkswagen",
}

BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


def run_one(spec: dict) -> dict:
    """One query, end to end, recording what the app would have shown."""
    query = spec["q"]
    print(f"  {query}")
    chunks = retrieve(query, n_results=8)

    scored = [c["score"] for c in chunks if c["score"] is not None]
    best = max(scored) if scored else None

    record = {
        "run_date": date.today().isoformat(),
        "model": MODEL,
        "query": query,
        "note": spec["note"],
        "compare": spec["compare"],
        "best_score": best,
        "limits": {"min_relevance": MIN_RELEVANCE, "low_confidence": LOW_CONFIDENCE},
        "chunks": [
            {
                "company": c["company"],
                "year": c["year"],
                "section": c["section"],
                "page": c["approx_page"],
                "end_page": c["end_page"],
                "score": c["score"],
                "via": c["via"],
                "text": c["text"][:420].rsplit(" ", 1)[0] + "…",
            }
            for c in chunks
        ],
    }

    if not chunks:
        record["outcome"] = "gated"
        print("    -> gated, no model call")
        return record

    result = ask(query, chunks, compare_mode=spec["compare"])
    citations = verify_citations(result["text"], chunks)
    record["checked"] = check_citations(result["text"], chunks)

    record["answer"] = result["text"]
    record["citations"] = citations
    record["usage"] = result["usage"]
    record["cost"] = estimate_cost(result["usage"], MODEL)
    # A model that was handed excerpts and wrote no citation has refused, and
    # that is a different event from a weak retrieval — the prompt forbids an
    # unsourced answer, so this is the guardrail firing rather than failing.
    record["low_confidence"] = best < LOW_CONFIDENCE
    record["outcome"] = "declined" if not citations else "answered"

    verified = sum(1 for c in citations if c["verified"])
    flag = " (low confidence)" if record["low_confidence"] else ""
    if record["outcome"] == "declined":
        print(f"    -> declined, no source in the excerpts{flag}")
    else:
        print(f"    -> answered, {verified}/{len(citations)} verified{flag}")
    return record


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def link_citations(record: dict) -> None:
    """Resolve every citation to the excerpt it was checked against.

    verify_citations records the verdict but not which excerpt produced it,
    and the verdict is the only interesting thing on the page — so re-run the
    same company/page match here and keep the index. The page turns that into
    a control: click a citation, land on the excerpt that justifies it."""
    for cit in record.get("citations", []):
        target, tightest = None, None
        for i, c in enumerate(record["chunks"]):
            if _norm(c["company"]) != _norm(cit["company"]):
                continue
            if cit.get("year") and c["year"] != cit["year"]:
                continue
            start = c["page"]
            end = c["end_page"] or start
            # The same +/-1 tolerance verify_citations allows, for a claim
            # that sits a line either side of a chunk's page boundary.
            if start - 1 <= cit["page"] <= end + 1:
                span = end - start
                if tightest is None or span < tightest:
                    target, tightest = i, span
        cit["chunk"] = target


def render_answer(text: str, citations: list[dict], checked: list[dict]) -> str:
    """The model writes markdown. Render the subset it actually uses —
    headings, bullets, bold — and turn every citation into a control carrying
    its verdict, which is the treatment app.py gives it, so this page shows
    what the app shows."""
    index: dict[tuple[str, str | None, int], int] = {}
    for i, c in enumerate(citations):
        index[(_norm(c["company"]), c.get("year"), c["page"])] = i
        index.setdefault((_norm(c["company"]), None, c["page"]), i)
    # Verdict per pair of brackets, in the order they appear in the answer.
    verdicts = iter(checked)

    def cite(m: re.Match) -> str:
        refs = references(m.group(0))
        if not refs:
            return html.escape(m.group(0))
        verdict = next(verdicts)
        company, year, page = _norm(refs[0][0]), refs[0][1], refs[0][2]
        i = index.get((company, year, page), index.get((company, None, page)))
        if i is None:  # a company name the resolver normalised differently
            i = next(
                (
                    j
                    for (comp, _, pg), j in index.items()
                    if pg == page and (comp in company or company in comp)
                ),
                None,
            )
        if i is None:
            return f'<span class="cite">{html.escape(m.group(0))}</span>'
        cls = "cite ok" if verdict["verified"] else "cite bad"
        label = (
            "page not among the excerpts" if not verdict["pages_ok"]
            else f"{', '.join(verdict['missing'])} not on the cited page" if verdict["missing"]
            else "page retrieved, figures found on it"
        )
        return (
            f'<button type="button" class="{cls}" data-cite="{i}" '
            f'title="{label}. Click to see the excerpt">{html.escape(m.group(0))}</button>'
        )

    def inline(s: str) -> str:
        s = html.escape(s)
        s = BOLD_RE.sub(r"<strong>\1</strong>", s)
        s = re.sub(r"\*([^*\s][^*]*)\*", r"<em>\1</em>", s)
        return CITATION_RE.sub(cite, s)

    out: list[str] = []
    para: list[str] = []
    items: list[str] = []

    def flush_para() -> None:
        if para:
            out.append("<p>" + "<br>".join(inline(l) for l in para) + "</p>")
            para.clear()

    def flush_list() -> None:
        if items:
            out.append("<ul>" + "".join(f"<li>{inline(i)}</li>" for i in items) + "</ul>")
            items.clear()

    for raw in text.split("\n"):
        line = raw.rstrip()
        stripped = line.strip()

        if not stripped:
            flush_para()
            flush_list()
            continue

        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            flush_para()
            flush_list()
            # The model's own h1 is the answer's title, which sits under the
            # query -- so everything shifts down two levels.
            level = min(len(heading.group(1)) + 2, 6)
            out.append(f"<h{level}>{inline(heading.group(2))}</h{level}>")
            continue

        bullet = re.match(r"^[-*]\s+(.*)$", stripped)
        if bullet:
            flush_para()
            items.append(bullet.group(1))
            continue

        flush_list()
        para.append(stripped)

    flush_para()
    flush_list()
    return "".join(out)


def font_face(name: str, file: str, weight: int) -> str:
    data = base64.b64encode((ROOT / "assets" / "fonts" / file).read_bytes()).decode()
    return (
        f"@font-face{{font-family:'{name}';font-style:normal;font-weight:{weight};"
        f"font-display:swap;src:url(data:font/woff2;base64,{data}) format('woff2')}}"
    )


RUNS = ROOT / "assets" / "dashboard_runs.json"
TEST = ROOT / "eval" / "results" / "answers_2026_databricks-gpt-oss-120b.json"
TEST_GOLD = ROOT / "eval" / "gold_2026.json"


def recheck() -> None:
    """Run today's citation check over the recorded answers, without a model call.

    A record keeps only the start of each excerpt, so the full text is cut again
    from the reports in data/raw/ and matched by its opening words."""
    sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "pipeline")]
    from chunking import chunk_pages
    from eval_pages import pages_of

    records = json.loads(RUNS.read_text(encoding="utf-8"))
    for r in records:
        chunks = []
        for c in r["chunks"]:
            opening = c["text"][:80]
            pages = [p for p in pages_of(c["company"], c["year"]) if p["text"].strip()]
            full = next((x for x in chunk_pages(pages) if x["text"].startswith(opening)), None)
            if full is None:
                print(f"  only the recorded start of {c['company']} {c['year']} p.{c['page']}")
                full = {"text": c["text"]}
            chunks.append({**c, "approx_page": c["page"], "text": full["text"], "page_breaks": full.get("page_breaks")})
        if r["outcome"] != "gated":
            r["answer"] = exact_pages(r["answer"], chunks)
            r["citations"] = verify_citations(r["answer"], chunks)
            r["checked"] = check_citations(r["answer"], chunks)
    RUNS.write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def build(from_cache: bool = False) -> None:
    """Re-rendering the page should not cost money. The runs are recorded once
    into assets/dashboard_runs.json and committed, so anyone can rebuild this
    page from the repository without the index, the filings or an API key."""
    if from_cache:
        records = json.loads(RUNS.read_text(encoding="utf-8"))
        print(f"Re-rendering {len(records)} cached runs — no API calls.")
    else:
        print(f"Recording {len(QUERIES)} runs against {collection.count()} chunks…")
        records = [run_one(spec) for spec in QUERIES]
        RUNS.write_text(
            json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )

    answered = [r for r in records if r["outcome"] == "answered"]
    all_cites = [c for r in records for c in r.get("citations", [])]
    verified = sum(1 for c in all_cites if c["verified"])
    notes = {spec["q"]: spec["note"] for spec in QUERIES}

    for r in records:
        r["note"] = notes.get(r["query"], r["note"])
        link_citations(r)
        r["answer_html"] = (
            render_answer(r["answer"], r["citations"], r["checked"]) if r["outcome"] != "gated" else ""
        )
        for c in r["chunks"]:
            c["name"] = DISPLAY_NAMES.get(c["company"], c["company"])

    unresolved = [c for c in all_cites if c["verified"] and c.get("chunk") is None]
    if unresolved:
        print(f"  warning: {len(unresolved)} verified citations resolved to no excerpt")

    test = json.loads(TEST.read_text(encoding="utf-8"))
    company = {q["id"]: q["company"] for q in json.loads(TEST_GOLD.read_text(encoding="utf-8"))["questions"]}
    rows, last = [], None
    for a in test["answers"]:
        name = DISPLAY_NAMES.get(company[a["id"]], company[a["id"]])
        if name != last:
            rows.append(f'<tr class="co"><th colspan="3" scope="colgroup">{html.escape(name)}</th></tr>')
            last = name
        state = "Declined" if not a["citations"] else "Right" if a["correct"] else "Wrong"
        rows.append(
            f'<tr><th scope="row">{html.escape(a["question"])}</th><td>{html.escape(a["expected"])}</td>'
            f'<td class="{state.lower()}">{state}</td></tr>'
        )
    s = test["summary"]

    day = date.fromisoformat(records[0]["run_date"])
    tokens = {
        "__FONTS__": font_face("Archivo", "archivo-400.woff2", 400) + font_face("Archivo", "archivo-700.woff2", 700),
        "__PAYLOAD__": json.dumps(records, ensure_ascii=False).replace("</", "<\\/"),
        "__MODEL__": records[0]["model"].removeprefix("databricks-"),
        "__RUNDATE__": f"{day.day} {day:%B %Y}",
        "__TESTROWS__": "".join(rows),
        "__TESTRIGHT__": str(s["answered_correct"]),
        "__TESTN__": str(s["questions"]),
        "__TESTDECLINED__": str(s["declined"]),
        "__TESTWRONG__": str(s["answered"] - s["answered_correct"]),
    }

    html_out = TEMPLATE
    for token, value in tokens.items():
        html_out = html_out.replace(token, value)

    out = ROOT / "dashboard.html"
    out.write_text(html_out, encoding="utf-8")
    size = out.stat().st_size / 1024
    print(f"\nWrote {out.name} ({size:.0f} KB)")
    print(f"  {verified}/{len(all_cites)} citations verified across {len(answered)} answers")


# One file with fonts, data and script inside, so it opens from disk and from any host.
# Placeholders are __TOKENS__, so the CSS and JS below keep their own braces.
TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Recorded answers, DAX annual report search</title>
<meta name="description" content="Six recorded questions to the annual reports of 15 DAX companies, with every citation linked to its excerpt, and a test on reports the search had never seen.">
<style>
__FONTS__
:root{color-scheme:light;--text:#13201b;--soft:#4f5c56;--line:#d9dfd9;--surface:#f3f6f3;--accent:#146b54;--stop:#a83a24}
*{box-sizing:border-box;margin:0}
html{scroll-behavior:smooth}
body{font:400 1.0625rem/1.55 Archivo,'Helvetica Neue',Arial,sans-serif;color:var(--text);background:#fff;-webkit-font-smoothing:antialiased}
.wrap{max-width:79rem;margin:auto;padding-inline:clamp(1.25rem,4vw,2.5rem)}
a,.cite{color:var(--accent);text-underline-offset:.2em}
:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
h1,h2,h3{font-weight:700;line-height:1.15;letter-spacing:-.018em;text-wrap:balance}
h1{margin-top:1rem;font-size:clamp(1.75rem,1.3rem + 1.8vw,2.5rem)}
h2{font-size:clamp(1.5rem,1.2rem + 1.1vw,2rem)}
.small,.back{font-size:.9375rem}
.small{color:var(--soft)}
.top{padding-block:3rem 2.5rem}
.lead{max-width:44rem;margin-top:1rem;font-size:1.25rem;line-height:1.5}
.runs{display:grid;grid-template-columns:minmax(0,21rem) minmax(0,1fr);gap:clamp(2rem,5vw,4.5rem);align-items:start;padding-block:0 4.5rem}
#tabs{border-top:1px solid var(--text)}
.tab{display:block;width:100%;padding:.8rem .9rem;border:0;border-bottom:1px solid var(--line);background:none;color:inherit;font:inherit;line-height:1.35;text-align:left;cursor:pointer}
.tab small{display:block;margin-top:.25rem;font-size:.9375rem;color:var(--soft)}
.tab:hover{background:var(--surface)}
.tab[aria-selected=true]{background:var(--text);color:#fff}
.tab[aria-selected=true] small{color:#c9d2cb}
.note{max-width:40rem;margin-top:.75rem;color:var(--soft)}
.state{margin-top:1.25rem;font-weight:700}
.stop{color:var(--stop)}
.answer{max-width:44rem;margin-top:1.25rem;padding-top:1.25rem;border-top:1px solid var(--line)}
.answer p,.answer ul{margin-bottom:.9rem}
.answer ul{padding-left:1.15rem}
.answer li{margin-bottom:.5rem}
.answer h3,.answer h4,.answer h5,.answer h6{margin:1.5rem 0 .5rem;font-size:1.0625rem}
.cite{padding:0;border:0;background:none;font:inherit;text-decoration:underline;text-decoration-thickness:1px;cursor:pointer;text-align:left}
.cite:hover{background:#dcebe4}
.cite.bad{color:var(--stop)}
.sources{margin-top:2.25rem}
.sources h3{font-size:1.1875rem}
.sources>p{max-width:40rem;margin-top:.4rem}
details{border-top:1px solid var(--line);scroll-margin-top:1rem}
.sources details:first-of-type{margin-top:1rem}
.sources details:last-child{border-bottom:1px solid var(--line)}
summary{display:flex;justify-content:space-between;gap:1rem;padding-block:.65rem;cursor:pointer;list-style:none}
summary::-webkit-details-marker{display:none}
summary:before{content:'+';flex:none;width:.8rem;color:var(--accent);font-weight:700}
details[open] summary:before{content:'\\2212'}
summary b{flex:1}
summary span{color:var(--soft)}
details p{max-width:44rem;padding:0 0 1rem 1.8rem;font-size:.9375rem;color:var(--soft)}
details.lit{background:#dcebe4}
.test{background:var(--surface);padding-block:4rem}
.test p{max-width:40rem;margin-top:.9rem}
table{width:100%;max-width:64rem;margin-top:1.75rem;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:.55rem 0;border-top:1px solid #c9d2cb;font-weight:400;text-align:left;vertical-align:baseline}
td{padding-left:1.5rem;font-weight:700}
td:last-child{text-align:right}
.co th{padding-top:1.5rem;border-top:0;font-weight:700}
.declined,.wrong{color:var(--stop)}
footer{padding-block:2.5rem}
footer p{max-width:44rem}
footer p+p{margin-top:.5rem}
@media(max-width:56rem){.runs{grid-template-columns:minmax(0,1fr)}td{padding-left:.75rem}th,td{font-size:.9375rem}summary span{text-align:right}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
</style>
</head>
<body>
<main>
  <div class="wrap top">
    <p class="back"><a href="https://morichtereur.github.io/projects/dax-intelligence/">Back to the project</a></p>
    <h1>Six questions to 30 annual reports</h1>
    <p class="lead">Recorded on __RUNDATE__ with __MODEL__ on Databricks. Nothing runs live here. Choose a
    question, then click a citation to see the excerpt behind it. Some questions are meant to fail.</p>
  </div>
  <div class="wrap runs">
    <div id="tabs" role="tablist" aria-label="Recorded questions" aria-orientation="vertical"></div>
    <div id="panel" role="tabpanel" tabindex="0"></div>
  </div>
  <section class="test">
    <div class="wrap">
      <h2>A test on reports it had never seen</h2>
      <p>The search was finished before I read or indexed these three reports for fiscal 2026. I fixed the
      rules and the 15 questions first and then ran it once. Nine questions come from pages drawn at random.</p>
      <p><b>__TESTRIGHT__ of __TESTN__ right, __TESTDECLINED__ declined, __TESTWRONG__ wrong.</b> Both declined
      questions have their answer on a page that keyword search ranked first. The combined ranking dropped it,
      because it prefers passages that both searches find. In
      three of the right answers the model named the page before the answer. Code now corrects two of them.</p>
      <p>I have since repaired the ranking, and the same questions now give 15 of 15. But I knew them when I
      made the repair, so 13 of 15 stays the result.</p>
      <table>
        <thead><tr><th scope="col">Question</th><td class="small">Printed in the report</td><td class="small">Answer</td></tr></thead>
        <tbody>__TESTROWS__</tbody>
      </table>
    </div>
  </section>
</main>
<footer class="wrap small">
  <p>A citation passes when its page was among the excerpts and prints every figure in the sentence. If
  another page of the same excerpt prints them, code corrects the page number first. The check does not understand meaning: last year's figure on the same page passes.</p>
  <p>Excerpts are quoted from the published reports. <a href="https://github.com/morichtereur/dax-intelligence">Code and results</a></p>
</footer>
<script id="data" type="application/json">__PAYLOAD__</script>
<script>
const DATA = JSON.parse(document.getElementById('data').textContent);
const tabs = document.getElementById('tabs'), panel = document.getElementById('panel');
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const passed = r => r.checked.filter(c => c.verified).length;
const short = r => r.outcome === 'gated' ? 'Model not asked' : r.outcome === 'declined' ? 'Declined' : 'Answered';
const long = r => r.outcome === 'gated' ? 'Stopped before the model'
  : r.outcome === 'declined' ? 'The model declined'
  : passed(r) + ' of ' + r.checked.length + ' citations passed the check'
    + (r.low_confidence ? '. Shown with a warning, because the excerpts are only loosely related' : '');

DATA.forEach((r, i) => {
  const b = document.createElement('button');
  b.type = 'button'; b.className = 'tab'; b.id = 'tab-' + i;
  b.setAttribute('role', 'tab'); b.setAttribute('aria-controls', 'panel');
  b.innerHTML = esc(r.query) + '<small>' + short(r) + '</small>';
  b.onclick = () => { show(i); if (matchMedia('(max-width:56rem)').matches) panel.scrollIntoView(); };
  tabs.append(b);
});
tabs.addEventListener('keydown', e => {
  const step = {ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1}[e.key];
  if (!step) return;
  e.preventDefault();
  const next = (current + step + DATA.length) % DATA.length;
  show(next); tabs.children[next].focus();
});

let current;
function show(i) {
  current = i;
  const r = DATA[i];
  [...tabs.children].forEach((t, j) => { t.setAttribute('aria-selected', j === i); t.tabIndex = j === i ? 0 : -1; });
  panel.setAttribute('aria-labelledby', 'tab-' + i);
  const cited = new Set((r.citations || []).map(c => c.chunk));
  panel.innerHTML = '<h2>' + esc(r.query) + '</h2><p class="note">' + esc(r.note) + '</p>'
    + '<p class="state' + (r.outcome === 'answered' ? '' : ' stop') + '">' + long(r) + '</p>'
    + (r.answer_html ? '<div class="answer">' + r.answer_html + '</div>' : '')
    + (r.chunks.length ? '<div class="sources"><h3>What the model was given</h3><p class="small">'
      + r.chunks.length + ' excerpts, best first. Only the beginning of each is shown.</p>'
      + r.chunks.map((c, n) => '<details id="ex-' + n + '"><summary><b>' + esc(c.name + ' ' + c.year) + ', page '
        + c.page + (c.end_page > c.page ? ' to ' + c.end_page : '') + '</b><span>' + (cited.has(n) ? 'cited' : '')
        + '</span></summary><p>' + esc(c.text) + '</p></details>').join('') + '</div>' : '');
}
panel.addEventListener('click', e => {
  const b = e.target.closest('[data-cite]');
  if (!b) return;
  const target = document.getElementById('ex-' + DATA[current].citations[b.dataset.cite].chunk);
  if (!target) return;
  panel.querySelectorAll('.lit').forEach(x => x.classList.remove('lit'));
  target.open = true; target.classList.add('lit');
  target.scrollIntoView({block: 'center'}); target.firstElementChild.focus({preventScroll: true});
});
show(1);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    if "--recheck" in sys.argv:
        recheck()
        sys.argv.append("--from-cache")
    build(from_cache="--from-cache" in sys.argv)
