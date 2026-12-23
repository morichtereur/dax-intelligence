import html as _html
import os
import re
from dotenv import load_dotenv

from app.branding import COMPANIES
from app.figures import figures, missing_figures
from app.provider import get_provider
from pipeline.chunking import split_by_page

load_dotenv()

# The provider is configuration, not a hardcoded SDK call — see app/provider.py
# for what that claim covers and what it does not.
_provider = None


def provider():
    """Resolved lazily so importing this module needs no SDK and no key —
    the citation checking below is pure text work and is what the tests
    exercise."""
    global _provider
    if _provider is None:
        _provider = get_provider()
    return _provider


MODEL = os.getenv("GENERATION_MODEL", "claude-sonnet-4-5")

# List price, $ per 1M tokens — keyed by model id so both ask()'s generation
# calls and the eval harness's judge calls (a cheaper model) price correctly
# from the same table.
PRICING_PER_MILLION = {
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
}


def estimate_cost(usage: dict | None, model: str = MODEL) -> float:
    """USD estimate for one API call from its usage dict, at the given
    model's list price (defaults to MODEL, the generation model)."""
    if not usage:
        return 0.0
    price = PRICING_PER_MILLION.get(model, {"input": 0.0, "output": 0.0})
    return (usage["input_tokens"] / 1_000_000 * price["input"]
            + usage["output_tokens"] / 1_000_000 * price["output"])


SYSTEM_PROMPT = """You are a senior equity research analyst producing an internal research memo built strictly from excerpts of DAX 40 annual reports.

Ground rules, in order of priority:
1. Use only the information in the excerpts below. Do not draw on outside knowledge of these companies, their industries, or general macroeconomic context, even where you are confident it is correct.
2. Every factual claim carries an inline citation in the exact format (Company, p.N), placed immediately after the sentence it supports, where Company matches one of the company names given in the excerpts and N is a single page number. Some excerpts are labeled with a page range (e.g. pp.141-143) because the underlying chunk spans multiple pages — pick the single page within that range the specific claim actually comes from rather than citing the whole range. If the excerpts include more than one fiscal year for that company, cite the year too, in the format (Company YYYY, p.N) — pull YYYY from the excerpt's own bracket label, never assume it.
3. Never cite a company, year or page number that is not present in the supplied excerpts. If you are not certain an excerpt supports a claim, drop the claim rather than guess the citation.
4. If the excerpts do not cover the question — fully or partially — say so plainly as the first line (e.g. "The retrieved excerpts do not cover this.") and stop. Do not speculate or fill the gap with general knowledge.
5. Where reports disagree or frame the same topic differently, say so explicitly rather than smoothing it into one narrative. When the excerpts span two fiscal years for the same company, call out what changed year-over-year rather than only describing the latest year.
6. Write like a research memo: precise, no hedging filler ("it's worth noting that…", "it's important to remember...").

Format: short paragraphs, one idea each. Use bullet points only for direct side-by-side comparisons."""

# One pair of brackets with at least one page reference in it, and the parts
# inside. "(SAP 2024, p.8)", "(Munich Re, pp.45-47)", "(SAP 2025, p.41, p.43)" and
# "(Infineon 2024, p.81; Infineon 2025, p.54)" all count. The year is captured
# because "p.68" alone is ambiguous once two fiscal years are in the excerpts.
# A model may copy the section from the excerpt label too: "(BASF 2024 outlook, p.58)",
# "(Siemens 2024 | management_report, p.13)".
# Of a range only the first page is checked.
CITATION_RE = re.compile(r"\((?=[A-Z]|e\.g\.)(?=[^()]*\bpp?\.\s*~?\d)[^()]{4,600}\)")
_REFERENCE_RE = re.compile(
    r"(?:([A-Z][\w&.\-]*(?:\s+[A-Z&][\w&.\-]*){0,3}?),?\s+(?:(\d{4})(?:\s+\|?\s*[a-z_]+){0,3}\s*[,|]?\s*)?)?"
    r"\bpp?\.\s*~?(\d+)(?:\s*[-–]\s*\d+)?"
)


def references(citation: str) -> list[tuple[str, str | None, int]]:
    """(company, year, page) for every page named in one pair of brackets. A page
    without a company of its own belongs to the one before it."""
    out: list[tuple[str, str | None, int]] = []
    company, year = None, None
    for m in _REFERENCE_RE.finditer(citation):
        if m.group(1):
            company, year = m.group(1).strip().rstrip(","), m.group(2)
        if company:
            out.append((company, year, int(m.group(3))))
    return out


# Models differ in how they print a citation. gpt-oss-120b wrote 【BASF 2024, p.58】
# with a hyphen that is not on any keyboard in "Mercedes‑Benz". None of that is
# worth a failed check, so it is rewritten before anything reads the answer.
_TIDY = str.maketrans({"【": "(", "】": ")", "\u2010": "-", "\u2011": "-", "\u202f": " ", "\u00a0": " ", "\u200b": None})


def tidy(answer: str) -> str:
    """The answer in plain brackets, hyphens and spaces."""
    return answer.translate(_TIDY)


def page_label(c: dict) -> str:
    start, end = c["approx_page"], c.get("end_page", c["approx_page"])
    return f"p.{start}" if start == end else f"pp.{start}-{end}"


def ask(query: str, chunks: list[dict], compare_mode: bool = False) -> dict:
    """Returns {"text": answer prose, "usage": {input_tokens, output_tokens}}."""
    context = ""
    for c in chunks:
        context += f"\n---\n[{c['company']} {c['year']} | {c['section']} | {page_label(c)}]\n{c['text']}\n"

    if compare_mode:
        user_prompt = f"""Compare across companies based on the following excerpts.

Question: {query}

Excerpts:
{context}

Highlight similarities, differences, and any notable outliers. Every claim still needs its (Company, p.N) citation."""
    else:
        user_prompt = f"""Answer the following question based solely on the excerpts below.

Question: {query}

Excerpts:
{context}"""

    completion = provider().complete(
        system=SYSTEM_PROMPT,
        user=user_prompt,
        model=MODEL,
        max_tokens=1500,
    )
    return {"text": exact_pages(tidy(completion.text), chunks), "usage": completion.usage}


def _pages_by_company(chunks: list[dict]) -> dict[str, dict[str, list[tuple[int, int]]]]:
    """company -> year -> list of (start_page, end_page) ranges actually
    retrieved. Keyed by year (not just company) so a citation naming a year
    can be checked against that exact fiscal year rather than any year the
    company happens to have on file. Ranges come from pipeline/chunking.py's
    real word-level page tracking, not an estimate, so verification checks
    genuine containment rather than a fixed +/-N fudge factor."""
    pages: dict[str, dict[str, list[tuple[int, int]]]] = {}
    for c in chunks:
        try:
            start = int(c["approx_page"])
            end = int(c.get("end_page", start))
        except (TypeError, ValueError):
            continue
        year = str(c.get("year") or "")
        pages.setdefault(c["company"], {}).setdefault(year, []).append((start, end))
    return pages


def _norm(s: str) -> str:
    """Strips everything but letters/digits so "Munich Re", "MunichRe" and
    "Munich-Re" all compare equal — the model tends to write the natural
    company name even when the context literally shows the metadata key."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


# The model sometimes cites a company by its real name ("Volkswagen") rather
# than the metadata key it was literally shown ("VW") — those two share no
# substring, so fuzzy matching alone misses it. This closes the gap using
# the same name/ticker table the UI already maintains.
_ALIAS_TO_KEY = {}
for _c in COMPANIES:
    _ALIAS_TO_KEY[_norm(_c["key"])] = _c["key"]
    _ALIAS_TO_KEY[_norm(_c["name"])] = _c["key"]
    _ALIAS_TO_KEY[_norm(_c["ticker"])] = _c["key"]


def _resolve(raw_company: str, year: str | None, page: int, pages_by_company: dict[str, dict[str, list[tuple[int, int]]]]):
    """Match a citation's company (and, if given, fiscal year) against
    retrieved chunk metadata, confirming the page falls within a real
    retrieved chunk's page range (+/-1, for a citation landing just past a
    chunk boundary) — a genuine containment check now that ranges are exact,
    not the +/-3 point-estimate fudge factor the old linear-interpolation
    pager needed. With no year named, any year retrieved for that company
    counts — the common case where only one year is in scope and naming it
    is optional."""
    raw_norm = _norm(raw_company)
    aliased = _ALIAS_TO_KEY.get(raw_norm)
    if aliased is None:  # "Volkswagen Group", "Volkswagen AG": the longest known name in it
        known = [a for a in _ALIAS_TO_KEY if len(a) >= 5 and a in raw_norm]
        aliased = _ALIAS_TO_KEY[max(known, key=len)] if known else None
    if aliased in pages_by_company:
        resolved = aliased
    else:
        resolved = next(
            (k for k in pages_by_company
             if _norm(k) == raw_norm
             or _norm(k) in raw_norm
             or raw_norm in _norm(k)),
            None
        )
    if resolved is None:
        return None, False

    years_pages = pages_by_company[resolved]
    ranges: list[tuple[int, int]] = years_pages.get(year, []) if year else [r for rs in years_pages.values() for r in rs]
    verified = any(start - 1 <= page <= end + 1 for start, end in ranges)
    return resolved, verified


def _covering(ref: tuple[str | None, str | None, int], chunks: list[dict]) -> list[dict]:
    """The excerpts that reach the page of one resolved reference."""
    company, year, page = ref
    return [
        c for c in chunks
        if c["company"] == company
        and (year is None or str(c.get("year") or "") == year)
        and int(c["approx_page"]) - 1 <= page <= int(c.get("end_page") or c["approx_page"]) + 1
    ]


def _excerpt_text(refs: list[tuple[str | None, str | None, int]], chunks: list[dict]) -> str:
    """What stands on the cited pages, as far as the excerpts show it. An excerpt
    without page breaks (an index built before they were kept) counts as a whole."""
    texts = []
    for ref in refs:
        for c in _covering(ref, chunks):
            texts.append(split_by_page(c["text"], c["page_breaks"]).get(ref[2], "") if c.get("page_breaks") else c["text"])
    return "\n".join(texts)


def exact_pages(answer: str, chunks: list[dict]) -> str:
    """The answer with every citation moved to the page that prints the figure.

    An excerpt spans two or three pages, and the model tends to name the first one.
    Which page prints the figure is a lookup, so code does it: if the cited page
    lacks a figure and another page of the same excerpt prints all of them, the
    nearest such page is cited instead. Statements without a figure keep the
    page the model gave."""
    pages_by_company = _pages_by_company(chunks)
    lines = []
    for line in answer.split("\n"):
        out, done, claim = "", 0, ""
        for m in CITATION_RE.finditer(line):
            between = line[done:m.start()]
            # "(A, p.1)(A, p.7)" backs one claim, so the second keeps the first one's.
            claim = between if re.search(r"\w", between) else claim
            text = m.group(0)
            for raw, year, page in references(text):
                company, page_ok = _resolve(raw, year, page, pages_by_company)
                better = _page_with(claim, (company, year, page), chunks) if page_ok else page
                if better != page:
                    text = re.sub(rf"(\bpp?\.\s*~?){page}\b(\s*[-–]\s*\d+)?", rf"\g<1>{better}", text, count=1)
            out += between + text
            done = m.end()
        lines.append(out + line[done:])
    return "\n".join(lines)


def _page_with(claim: str, ref: tuple[str | None, str | None, int], chunks: list[dict]) -> int:
    """The page nearest to the cited one that prints every figure of the claim."""
    page = ref[2]
    if not figures(claim):
        return page
    pages: dict[int, str] = {}
    for c in _covering(ref, chunks):
        for number, text in split_by_page(c["text"], c.get("page_breaks") or "").items() if c.get("page_breaks") else ():
            pages[number] = pages.get(number, "") + "\n" + text
    fits = [p for p, text in pages.items() if not missing_figures(claim, text)]
    return min(fits, key=lambda p: (abs(p - page), p)) if fits else page


def check_citations(answer: str, chunks: list[dict]) -> list[dict]:
    """One record per pair of brackets, in order, with two verdicts:

    - every cited page was among the excerpts the model was given
    - every figure in the cited text stands on those pages (app/figures.py)

    The cited text runs from the previous citation, or the start of the line, up
    to this one. With several pages in one pair of brackets, or several brackets in
    a row, a figure may stand on any of them."""
    pages_by_company = _pages_by_company(chunks)
    out: list[dict] = []
    row: list[list[dict]] = []
    claimed = ""
    offset = 0
    for line in answer.split("\n"):
        claim_start = 0
        for m in CITATION_RE.finditer(line):
            refs = []
            for raw, year, page in references(m.group(0)):
                company, page_ok = _resolve(raw, year, page, pages_by_company)
                refs.append({"company": company or raw, "year": year, "page": page, "page_ok": page_ok})
            if not refs:
                continue
            claim = line[claim_start:m.start()]
            claim_start = m.end()
            if out and row and not re.search(r"\w", claim):
                row.append(refs)               # "(A, p.1)(A, p.7)" backs one claim
            else:
                row, claimed = [refs], claim
            evidence = _excerpt_text(
                [(r["company"], r["year"], r["page"]) for rs in row for r in rs if r["page_ok"]], chunks
            )
            pages_ok = all(r["page_ok"] for r in refs)
            missing = missing_figures(claimed, evidence)
            out.append({
                "start": offset + m.start(), "end": offset + m.end(), "text": m.group(0),
                "refs": refs, "pages_ok": pages_ok, "missing": missing,
                "verified": pages_ok and not missing,
            })
            for earlier in out[-len(row):]:    # the whole row shares the figures
                earlier["missing"] = missing
                earlier["verified"] = earlier["pages_ok"] and not missing
        offset += len(line) + 1
        row = []
    return out


def verify_citations(answer: str, chunks: list[dict]) -> list[dict]:
    """The checks above, collected per cited page. This is a comparison with the
    pages, not a second model's opinion. A page is "verified" only if it was
    retrieved and no figure cited to it is missing there."""
    by_page: dict[tuple, dict] = {}
    for citation in check_citations(answer, chunks):
        for r in citation["refs"]:
            entry = by_page.setdefault(
                (r["company"], r["year"], r["page"]),
                {"company": r["company"], "year": r["year"], "page": r["page"],
                 "page_ok": r["page_ok"], "missing": []},
            )
            entry["missing"] += [f for f in citation["missing"] if f not in entry["missing"]]
    return [{**c, "verified": c["page_ok"] and not c["missing"]} for c in by_page.values()]


def problems(citations: list[dict]) -> str:
    """The failed checks in words, for the line below a memo."""
    parts = []
    for c in citations:
        where = f"{c['company']} {c['year'] + ' ' if c['year'] else ''}p.{c['page']}"
        if not c["page_ok"]:
            parts.append(f"{where} was not among the excerpts")
        elif c["missing"]:
            parts.append(f"{', '.join(c['missing'])} not found on {where}")
    return "; ".join(parts)


_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


def highlight_citations(answer: str, chunks: list[dict]) -> str:
    """Return the answer as fully-formed HTML — headings, bold and citation
    verification spans all resolved — for inline rendering next to the
    prose that made each claim, not just in a summary line below it.

    Streamlit's st.markdown treats a string starting with a block tag like
    <div> as a raw CommonMark "HTML block": once inside it, no Markdown
    syntax is processed at all, so passing the LLM's raw "## Heading" /
    "**bold**" straight through a <div> wrapper renders the literal hashes
    and asterisks instead of formatting them. Converting Markdown to HTML
    ourselves here sidesteps that rather than fighting the parser."""
    verdicts = iter(check_citations(answer, chunks))

    def _sub(m: re.Match) -> str:
        if not references(m.group(0)):
            return m.group(0)
        verdict = next(verdicts)
        cls = "cite-ok" if verdict["verified"] else "cite-flag"
        why = "page not among the excerpts" if not verdict["pages_ok"] else (
            f"not on the cited page: {', '.join(verdict['missing'])}" if verdict["missing"]
            else "figures found on the cited page")
        return f'<span class="{cls}" title="{_html.escape(why)}">{m.group(0)}</span>'

    blocks = []
    for para in answer.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        escaped = _html.escape(para, quote=False).replace("\n", "<br/>")
        escaped = _BOLD_RE.sub(r"<b>\1</b>", escaped)
        escaped = CITATION_RE.sub(_sub, escaped)
        if para.startswith("#"):
            blocks.append(f"<h4>{escaped.lstrip('#').strip()}</h4>")
        else:
            blocks.append(f"<p>{escaped}</p>")
    return "".join(blocks)
