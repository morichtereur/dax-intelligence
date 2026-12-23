"""End to end on the gold questions: is the answer right, and does it survive the
citation check?

Every question names one company and one year, so both filters are set, as a user
would set them. Code scores everything, there is no judging model:

  answered   the memo cites at least one page
  correct    it contains the answer printed in the report (eval/gold_pages.json)
  passed     every citation in it has a retrieved page and no missing figure

The interesting cells are where the last two disagree. "Wrong but passed" is what
the check cannot see. "Correct but flagged" is a false alarm, or a figure the
model worked out itself.

    python eval/eval_answers.py [--gold eval/gold_2026.json] [id ...]
    python eval/eval_answers.py --recheck eval/results/answers_<model>.json [--gold ...]

The second form calls no model. It runs today's page correction and citation check
over recorded answers and counts how many right answers cite a page that prints the
answer, with the pages the model gave and after the correction. The page comes from
the report itself, not from the excerpt.

Calls the configured model once per question (LLM_PROVIDER, GENERATION_MODEL) and
needs the index. Writes eval/results/answers_<model>.json after every question, so
an interrupted run continues where it stopped.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.figures import figures, missing_figures  # noqa: E402

GOLD = ROOT / "eval" / "gold_pages.json"
_FILLER = {"the", "and", "around", "roughly", "by"}


def is_correct(gold: str, answer: str, wrong: str | None = None) -> bool:
    if wrong and wrong in answer:
        return False
    if figures(gold):
        # "€6.1 billion" is a right answer to a gold figure of €6,103 million.
        return not missing_figures(gold, answer) or any(
            f.kind == "scaled" and not missing_figures(f.text, gold) for f in figures(answer)
        )
    # "two\u2011thirds" with a non-breaking hyphen is still two-thirds.
    answer = answer.replace("\u2011", "-")
    words = [w for w in re.findall(r"[\w-]+", gold.lower()) if w not in _FILLER]
    text = answer.lower()
    return all(w in text for w in words)


def summary(rows: list[dict]) -> dict:
    answered = [r for r in rows if r["citations"]]
    return {
        "questions": len(rows),
        "answered": len(answered),
        "answered_correct": sum(r["correct"] for r in answered),
        "declined": len(rows) - len(answered),
        "declined_answer_was_retrieved": sum(r["answer_retrieved"] for r in rows if not r["citations"]),
        "wrong_but_passed": [r["id"] for r in answered if not r["correct"] and r["passed"]],
        "wrong_and_flagged": [r["id"] for r in answered if not r["correct"] and not r["passed"]],
        "correct_but_flagged": [r["id"] for r in answered if r["correct"] and not r["passed"]],
        "citations": sum(len(r["citations"]) for r in rows),
        "page_not_retrieved": sum(not c["pages_ok"] for r in rows for c in r["citations"]),
        "figure_missing": sum(bool(c["missing"]) for r in rows for c in r["citations"]),
    }


def prints_answer(gold: str, page: str) -> bool:
    if figures(gold):
        return not missing_figures(gold, page)
    words = [w for w in re.findall(r"[\w-]+", gold.lower()) if w not in _FILLER]
    return all(w in page.lower() for w in words)


def recheck(run: dict, gold: dict[str, dict]) -> dict:
    """Page correction and citation check on recorded answers, without a model call. The
    search is repeated, so this needs the index the answers were recorded with."""
    from eval_pages import pages_of

    from app.llm import CITATION_RE, check_citations, exact_pages, references, tidy
    from app.retriever import retrieve

    def cites_the_page(q: dict, answer: str) -> bool:
        text = {p["page"]: p["text"] for p in pages_of(q["company"], q["year"])}
        cited = {page for m in CITATION_RE.finditer(answer) for *_, page in references(m.group(0))}
        return any(prints_answer(q["answer"], text.get(page, "")) for page in cited)

    for r in run["answers"]:
        q = gold[r["id"]]
        chunks = retrieve(q["question"], 8, q["company"], q["year"])
        given = r.setdefault("answer_as_given", tidy(r["answer"]))
        r["answer"] = exact_pages(given, chunks)
        r["page_as_given_right"] = cites_the_page(q, given)
        r["page_right"] = cites_the_page(q, r["answer"])
        checked = check_citations(r["answer"], chunks)
        r["passed"] = all(c["verified"] for c in checked)
        r["citations"] = [{k: c[k] for k in ("text", "pages_ok", "missing")} for c in checked]
    right = [r for r in run["answers"] if r["correct"] and r["citations"]]
    run["summary"] = {
        **summary(run["answers"]),
        "right_answers": len(right),
        "of_these_cite_the_page_as_given": sum(r["page_as_given_right"] for r in right),
        "of_these_cite_the_page_corrected": sum(r["page_right"] for r in right),
        "still_on_another_page": [r["id"] for r in right if not r["page_right"]],
    }
    return run


def main() -> None:
    from app.llm import MODEL, ask, check_citations
    from app.retriever import retrieve

    sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "pipeline")]
    from eval_pages import has_answer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--gold", type=Path, default=GOLD)
    ap.add_argument("--label", default="", help="kept in the file name, so an earlier run is not overwritten")
    ap.add_argument("--recheck", type=Path, metavar="FILE", help="correct and check recorded answers, no model call")
    args = ap.parse_args()
    questions = json.loads(args.gold.read_text(encoding="utf-8"))["questions"]
    if args.recheck:
        run = recheck(json.loads(args.recheck.read_text(encoding="utf-8")), {q["id"]: q for q in questions})
        args.recheck.write_text(json.dumps(run, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(run["summary"], indent=1))
        return
    if args.ids:
        questions = [q for q in questions if q["id"] in args.ids]
    name = "answers" if args.gold.resolve() == GOLD else f"answers_{args.gold.stem.removeprefix('gold_')}"
    name += f"_{args.label}" if args.label else ""
    out = ROOT / "eval" / "results" / f"{name}_{re.sub(r'[^a-z0-9]+', '-', MODEL.lower())}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out.read_text(encoding="utf-8"))["answers"] if out.exists() else []
    done = {r["id"] for r in rows}

    for q in questions:
        if q["id"] in done:
            continue
        chunks = retrieve(q["question"], n_results=8, company_filter=q["company"], year_filter=q["year"])
        started = time.perf_counter()
        result = ask(q["question"], chunks)
        checked = check_citations(result["text"], chunks)
        rows.append({
            "id": q["id"], "question": q["question"], "expected": q["answer"],
            "answer": result["text"], "seconds": round(time.perf_counter() - started, 1),
            "correct": is_correct(q["answer"], result["text"], q.get("wrong")),
            "passed": all(c["verified"] for c in checked),
            "answer_retrieved": any(has_answer(q, c["text"]) for c in chunks),
            "citations": [{k: c[k] for k in ("text", "pages_ok", "missing")} for c in checked],
            "usage": result["usage"],
        })
        r = rows[-1]
        state = "declined" if not checked else "ok" if r["correct"] and r["passed"] else "LOOK"
        print(f"{state:9}{q['id']:24}{r['seconds']:5.1f}s  expected {q['answer']}"
              + "".join(f"\n{'':9}not in the excerpt: {', '.join(c['missing'])} {c['text']}" for c in checked if c["missing"]),
              flush=True)
        out.write_text(json.dumps({
            "model": MODEL, "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "summary": summary(rows), "answers": rows,
        }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    print(json.dumps(summary(rows), indent=1))


if __name__ == "__main__":
    main()
