"""Does the figure in a sentence stand on the page the sentence cites?

app/llm.py checks that a cited page was among the excerpts the model was given.
That says nothing about the claim: "€9 billion (SAP 2024, p.8)" passed as long as
page 8 had been retrieved, whatever it says. This module reads every figure out
of a cited sentence and looks for it in the text of the cited excerpts.

A figure counts as found when the excerpt prints the same value, also in another
unit ("€3.1 billion" for "3,144" in a table in € millions) or rounded to the
digits the answer shows. A figure the model worked out itself is not found, and
that is intended: nobody can look it up on the cited page.

What this cannot see: a figure that is in the excerpt but belongs to another line
or year, and a wrong statement without a figure.
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import NamedTuple

_SCALES = {
    "thousand": 3, "tsd": 3, "million": 6, "millions": 6, "mn": 6, "mio": 6, "m": 6,
    "billion": 9, "billions": 9, "bn": 9, "mrd": 9, "b": 9, "trillion": 12, "tn": 12,
}
# Munich Re's PDFs print the thousands separator as an unknown character, U+FFFD.
_NUMBER = r"\d{1,3}(?:[,.\u202f\u00a0\ufffd ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?"
_FIGURE = re.compile(
    rf"(?<![\w.,])(?P<n>{_NUMBER})(?!\d)"
    r"(?:\s?(?P<pct>%|percent\b|per cent\b|Prozent\b|percentage points?\b|pp\b)"
    rf"|[\s-]?(?P<unit>{'|'.join(sorted(_SCALES, key=len, reverse=True))})\b)?",
    re.IGNORECASE,
)
# Dates, years, ranges of years, list numbers and page references are not claims
# about an amount.
_MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
_IGNORE = re.compile(
    rf"\b{_MONTH}\s+\d{{1,2}}(?!\d)(?:,?\s+\d{{4}})?|\b\d{{1,2}}\.?\s+{_MONTH}(?:\s+\d{{4}})?"
    r"|\b(?:19|20)\d{2}(?:\s?[-–/]\s?(?:(?:19|20)\d{2}|\d{2}))?\b(?!\s?(?:%|percent|million|billion|bn|mn))"
    r"|\bpp?\.\s?\d+(?:[-–]\d+)?|\bDAX\s?40\b|^\s*\d+[.)]\s",
    re.MULTILINE,
)


class Figure(NamedTuple):
    text: str                        # as printed
    values: tuple[Decimal, ...]      # more than one when "1.234" can be read two ways
    digits: int                      # decimal places shown
    kind: str                        # "percent", "scaled" or "plain"
    scale: int                       # power of ten named by the unit


def _values(n: str) -> list[tuple[Decimal, int]]:
    """Readings of a printed number, with the decimal places each one shows."""
    n = re.sub(r"[\u202f\u00a0\ufffd ]", "", n)
    marks = re.findall(r"[.,]", n)
    if not marks:
        return [(Decimal(n), 0)]
    last = max(n.rfind("."), n.rfind(","))
    tail = n[last + 1:]
    whole = re.sub(r"[.,]", "", n)
    as_decimal = (Decimal(re.sub(r"[.,]", "", n[:last]) + "." + tail), len(tail))
    if len(set(marks)) == 2:                       # 1,234.5 or 1.234,5
        return [as_decimal]
    if len(marks) > 1:                             # 1,234,567
        return [(Decimal(whole), 0)]
    if len(tail) == 3 and not n.startswith("0"):   # 1.234: thousands or three decimals
        return [(Decimal(whole), 0), as_decimal]
    return [as_decimal]


def figures(text: str) -> list[Figure]:
    # Same length, so nothing glues together where a date was taken out.
    text = _IGNORE.sub(lambda m: " " + "|" * (len(m.group(0)) - 2) + " " if len(m.group(0)) > 2 else m.group(0), text)
    out = []
    for m in _FIGURE.finditer(text):
        unit = (m.group("unit") or "").lower()
        kind = "percent" if m.group("pct") else "scaled" if unit else "plain"
        for value, digits in _values(m.group("n")):
            out.append(Figure(m.group(0).strip(), (value,), digits, kind, _SCALES.get(unit, 0)))
    return out


def _matches(claim: Figure, source: Figure) -> bool:
    step = Decimal(1).scaleb(claim.digits * -1)
    half = step / 2
    want = claim.values[0]
    got = source.values[0]
    if claim.kind == "percent" or source.kind == "percent":
        # A table column headed "%" prints bare numbers, so plain is allowed too.
        return "scaled" not in (claim.kind, source.kind) and abs(got - want) <= half and got >= 0
    absolute = got.scaleb(source.scale - claim.scale)
    if abs(absolute - want) <= half:
        return True
    if claim.kind == "scaled" and source.kind == "plain":
        # Tables in thousands or millions name the unit once, far from the figure.
        return any(got >= 100 and abs(got.scaleb(s - claim.scale) - want) <= half for s in (3, 6))
    if claim.kind == "plain" and source.kind == "scaled":
        return False
    return False


def missing_figures(claim: str, evidence: str) -> list[str]:
    """Figures in ``claim`` that ``evidence`` does not print, in order."""
    printed = figures(evidence)
    found: dict[str, bool] = {}
    for f in figures(claim):
        found[f.text] = found.get(f.text, False) or any(_matches(f, p) for p in printed)
    return [text for text, ok in found.items() if not ok]
