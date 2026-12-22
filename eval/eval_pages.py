"""Answer-level retrieval eval: does a chunk that prints the answer come back?

eval_retrieval.py asks whether the right *company* is retrieved. That test is
too easy to pass: with two fiscal years per company, one readable report hides
an unreadable one. This eval asks for the answer, from the right report.

A chunk is a hit when it comes from the right company and year and its own text
matches every evidence pattern of the question. Overlapping a gold page is not
enough: scored that way, a report of pure gibberish still "hit" 7 times out of
8, because its first chunks happen to cover the pages with the key figures.

Two metrics over eval/gold_pages.json:
  hit@k  share of questions with at least one hit in the top k chunks
  MRR    mean of 1/rank of the first hit

    python eval/eval_pages.py --verify     # list gold pages, check the evidence
    python eval/eval_pages.py              # BM25 lane only: no index, model or key
    python eval/eval_pages.py --before     # same, on the raw text layer and old tokenizer
    python eval/eval_pages.py --full       # the app's own retriever (needs the index)

Page text is cached under data/page_cache/, so only the first run is slow.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import islice
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "pipeline")]

from app.tokens import tokenize  # noqa: E402
from chunking import chunk_pages  # noqa: E402
from pdf_utils import extract_text_by_page  # noqa: E402
from text_quality import is_readable  # noqa: E402

GOLD = ROOT / "eval" / "gold_pages.json"
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "page_cache"
K = (1, 3, 8)


def pages_of(company: str, year: str, before: bool = False) -> list[dict]:
    stem = f"{company}_Report_{year}"
    cached = CACHE / ("before" if before else "after") / f"{stem}.json"
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    if before:
        from pypdf import PdfReader

        texts = [p.extract_text() or "" for p in PdfReader(str(RAW / f"{stem}.pdf")).pages]
        pages = [{"page": i, "text": t} for i, t in enumerate(texts, 1) if t.strip()]
    else:
        pages = extract_text_by_page(RAW / f"{stem}.pdf", ROOT / "data" / "ocr_cache")
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    return pages


def has_answer(q: dict, text: str) -> bool:
    text = " ".join(text.split())
    return all(re.search(rx, text, re.I) for rx in q["evidence"])


def gold_pages(q: dict) -> set[int]:
    return {p["page"] for p in pages_of(q["company"], q["year"]) if has_answer(q, p["text"])}


def corpus() -> list[tuple[str, str]]:
    """Every (company, year) with a report in data/raw/."""
    return sorted((p.stem.split("_")[0], p.stem.split("_")[-1]) for p in RAW.glob("*_Report_*.pdf"))


class BM25Lane:
    """The keyword half of app/retriever.py, runnable without ChromaDB."""

    def __init__(self, before: bool):
        from rank_bm25 import BM25Okapi

        self.tokenize = (lambda t: t.lower().split()) if before else tokenize
        self.chunks = []
        for company, year in corpus():
            pages = [p for p in pages_of(company, year, before) if p["text"].strip()]
            self.chunks += [{**c, "company": company, "year": year} for c in chunk_pages(pages)]
        self.index = BM25Okapi([self.tokenize(c["text"]) for c in self.chunks])

    def __call__(self, q: dict, k: int, scoped: bool) -> list[dict]:
        scores = self.index.get_scores(self.tokenize(q["question"]))
        order = sorted(range(len(self.chunks)), key=lambda i: -scores[i])
        ranked = (self.chunks[i] for i in order if scores[i] > 0)
        if scoped:
            ranked = (c for c in ranked if (c["company"], c["year"]) == (q["company"], q["year"]))
        return list(islice(ranked, k))


def full_lane(q: dict, k: int, scoped: bool) -> list[dict]:
    from app.retriever import retrieve

    scope = {"company_filter": q["company"], "year_filter": q["year"]} if scoped else {}
    return retrieve(q["question"], n_results=k, **scope)


def first_hit(q: dict, hits: list[dict]) -> int | None:
    for rank, c in enumerate(hits, 1):
        if (c["company"], c["year"]) == (q["company"], q["year"]) and has_answer(q, c["text"]):
            return rank
    return None


def score(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks)
    out = {f"hit@{k}": sum(r is not None and r <= k for r in ranks) / n for k in K}
    out["MRR"] = sum(1 / r for r in ranks if r) / n
    return out


def verify(questions: list[dict]) -> int:
    bad = 0
    for q in questions:
        gold, total = sorted(gold_pages(q)), len(pages_of(q["company"], q["year"]))
        flag = "" if 0 < len(gold) <= max(8, 0.04 * total) else "  <-- check evidence"
        bad += bool(flag)
        print(f"{q['id']:24} {len(gold):3} of {total} pages: {gold[:10]}{flag}")
    print(f"\n{len(questions)} questions, {bad} to check")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--before", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--gold", type=Path, default=GOLD)
    args = ap.parse_args()
    questions = json.loads(args.gold.read_text(encoding="utf-8"))["questions"]
    if args.verify:
        sys.exit(1 if verify(questions) else 0)

    search = full_lane if args.full else BM25Lane(args.before)
    label = "full retriever" if args.full else f"BM25 lane, {'before' if args.before else 'after'}"

    # Reports whose text layer needed OCR, scored separately: an average over
    # 30 reports would dilute the failure this eval exists to show.
    repaired = {(c, y) for c, y in corpus()
                if sum(not is_readable(p["text"]) for p in pages_of(c, y, before=True)) > 50}

    print(f"{label}: {len(questions)} questions, {len(corpus())} reports\n")
    print(f"{'scope':34}{'n':>4}" + "".join(f"{m:>8}" for m in (*(f'hit@{k}' for k in K), "MRR")))
    for scoped in (True, False):
        ranks = {q["id"]: first_hit(q, search(q, max(K), scoped)) for q in questions}
        name = "company and year selected" if scoped else "whole corpus"
        for part, ids in (("", [q["id"] for q in questions]),
                          (", broken PDFs", [q["id"] for q in questions if (q["company"], q["year"]) in repaired])):
            if ids:
                s = score([ranks[i] for i in ids])
                print(f"{name + part:34}{len(ids):4}" + "".join(f"{v:8.2f}" for v in s.values()))
        print("  missed: " + (", ".join(i for i, r in ranks.items() if r is None) or "none"))


if __name__ == "__main__":
    main()
