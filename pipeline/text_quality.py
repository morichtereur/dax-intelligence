"""Detects pages whose text layer is unusable, and OCRs them instead.

Some annual reports embed fonts with no usable character map. pypdf then
"succeeds" and returns a page of gibberish ("9ig]bYgg IYj]Yk" where the page
prints words), which chunks, embeds and indexes without a single error. Two
of the 30 reports in this corpus were indexed that way, BASF 2024 and
Mercedes-Benz 2024, and a company-level retrieval eval could not see it
because each company's other year still answered.

So every page is scored: what share of its tokens look like a word or a
number? Readable pages and broken ones separate widely, including pages that
are nothing but financial tables, so one threshold is enough.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

MIN_QUALITY = 0.35   # share of word-like or numeric tokens
MAX_JUMBLED = 8      # tokens mixing letters, digits and symbols, e.g. "g&LMN8LS&"
MIN_TOKENS = 15      # covers and dividers carry too little text to judge

_WORD = re.compile(r"^[(\"'“‘]*[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ’'\-/]{2,}[)\"'”’.,;:!?%*\d]*$")
_NUMBER = re.compile(r"^[(+\-–−$€£]*\d[\d.,’' ]*[)%.,;:*]*$")
_VOWEL = re.compile(r"[aeiouyAEIOUYà-ÿ]")
# Digits returned by name, "/two.tf/zero.tf" where the page prints 20.
_DIGIT_NAME = re.compile(r"/(?:zero|one|two|three|four|five|six|seven|eight|nine)\b")
_JUMBLED = re.compile(r"^(?=.*[A-Za-z])(?=.*\d)(?=.*[&!?;:@#^~\\\[\]])[^\s/.]{5,}$")


def quality(text: str) -> float:
    """Share of tokens that look like a word or a number (0.0 to 1.0)."""
    tokens = text.split()
    if not tokens:
        return 0.0
    readable = sum(
        bool((_WORD.match(t) and _VOWEL.search(t)) or _NUMBER.match(t)) for t in tokens
    )
    return readable / len(tokens)


def is_readable(text: str) -> bool:
    tokens = text.split()
    if len(tokens) < MIN_TOKENS:
        return True
    names = len(_DIGIT_NAME.findall(text))
    if names >= 5 and names > len(re.findall(r"\d+", text)):
        return False
    jumbled = sum(bool(_JUMBLED.match(t.rstrip(".,;:!?)"))) for t in tokens)
    return quality(text) >= MIN_QUALITY and jumbled <= MAX_JUMBLED


def ocr_available() -> bool:
    return bool(shutil.which("tesseract") and shutil.which("pdftoppm"))


def ocr_page(pdf_path: Path, page: int, cache_dir: Path | None = None, dpi: int = 150) -> str:
    """OCR one page (1-indexed). Results are cached per page, so an
    interrupted ingest resumes instead of starting over."""
    cached = cache_dir / pdf_path.stem / f"{page:04d}.txt" if cache_dir else None
    if cached and cached.exists():
        return cached.read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            ["pdftoppm", "-r", str(dpi), "-gray", "-png", "-singlefile",
             "-f", str(page), "-l", str(page), str(pdf_path), f"{tmp}/page"],
            check=True, capture_output=True,
        )
        text = subprocess.run(
            ["tesseract", f"{tmp}/page.png", "-", "--psm", "3", "-l", "eng"],
            check=True, capture_output=True,
        ).stdout.decode("utf-8", "ignore")

    if cached:
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(text, encoding="utf-8")
    return text
