"""How many wrong figures does the citation check catch?

Takes sentences with a figure straight from the reports, as a stand-in for an
answer that quotes them correctly, and checks each against the page it
came from. Then it changes one digit and checks again. No model, index or key.

    python eval/eval_figures.py

  true figures accepted   a miss here is a false alarm
  changed figures caught  a miss here is a wrong figure shown as verified
"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval"), str(ROOT / "pipeline")]

from eval_pages import corpus, pages_of  # noqa: E402

from app.figures import figures, missing_figures  # noqa: E402

PER_REPORT = 100
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÄÖÜ])")


def change_digit(text: str, rng: random.Random) -> str:
    """The same figure with one digit replaced, never by a leading zero."""
    places = [i for i, ch in enumerate(text) if ch.isdigit()]
    i = rng.choice(places)
    options = [d for d in "0123456789" if d != text[i] and not (d == "0" and i == places[0])]
    return text[:i] + rng.choice(options) + text[i + 1:]


def sample(company: str, year: str, rng: random.Random) -> list[tuple[str, str]]:
    """(figure as quoted, page) pairs from running text, not from tables."""
    pairs = []
    for page in pages_of(company, year):
        for sentence in _SENTENCE.split(page["text"]):
            words = sentence.split()
            found = [f for f in figures(sentence) if f.kind != "plain"]
            if 8 <= len(words) <= 60 and 1 <= len(found) <= 4:
                pairs.append((rng.choice(found).text, page["text"]))
    return rng.sample(pairs, min(PER_REPORT, len(pairs)))


def main() -> None:
    rng = random.Random(40)
    accepted = caught = total = 0
    for company, year in corpus():
        for figure, page in sample(company, year, rng):
            total += 1
            accepted += not missing_figures(figure, page)
            caught += bool(missing_figures(change_digit(figure, rng), page))
    print(f"{total} figures from {len(corpus())} reports")
    print(f"true figures accepted   {accepted}/{total}  {accepted / total:.1%}")
    print(f"changed figures caught  {caught}/{total}  {caught / total:.1%}")
    print("before this check, every one of them passed as long as the page was right")


if __name__ == "__main__":
    main()
