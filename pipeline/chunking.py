"""Text chunking and section tagging. No ChromaDB dependency -- kept
separate from ingest.py (which opens a persistent ChromaDB client as a
module-level side effect) so this logic is importable and unit-testable on
its own, with no external state.
"""

from __future__ import annotations

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

SECTION_MARKERS = [
    "letter to shareholders", "cfo letter", "management report",
    "risk report", "opportunity report", "consolidated statements",
    "notes to consolidated", "supervisory board report",
    "corporate governance", "sustainability", "segment report",
    "outlook", "guidance", "strategy"
]


def detect_section(text: str) -> str:
    lower = text.lower()
    for marker in SECTION_MARKERS:
        if marker in lower:
            return marker.replace(" ", "_")
    return "general"


# The embedding model reads 256 tokens and an 800-word chunk has about 1,040, so
# three quarters of every chunk were invisible to the semantic search. It now works
# on passages of this size, each pointing back to the chunk it was cut from.
PASSAGE_SIZE = 160
PASSAGE_OVERLAP = 30


def passages(text: str, size: int = PASSAGE_SIZE, overlap: int = PASSAGE_OVERLAP) -> list[str]:
    """Overlapping windows over one chunk, short enough to be read in full."""
    words = text.split()
    starts = range(0, max(1, len(words) - overlap), size - overlap)
    return [" ".join(words[i:i + size]) for i in starts]


def page_breaks(page_nums: list[int]) -> str:
    """Where each page starts inside a chunk, as "198:0 199:512": page 199 begins
    with word 512. A string, because index metadata holds no lists."""
    return " ".join(f"{p}:{i}" for i, p in enumerate(page_nums) if i == 0 or page_nums[i - 1] != p)


def split_by_page(text: str, breaks: str) -> dict[int, str]:
    """The text of a chunk, page by page."""
    words = text.split()
    marks = [(int(p), int(i)) for p, i in (b.split(":") for b in breaks.split())]
    ends = [i for _, i in marks[1:]] + [len(words)]
    return {page: " ".join(words[start:end]) for (page, start), end in zip(marks, ends)}


def chunk_pages(pages: list[dict], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Chunk across pages by word count, keeping each chunk's real page
    range instead of estimating it from chunk position.

    A prior version joined every page into one string first, chunked that,
    and guessed a chunk's page from its position alone
    (chunk_index / total_chunks * total_pages) -- a linear-interpolation
    estimate that assumes every page has equal text density, and that drifts
    further from the truth the longer the document is. Tracking (word, page)
    pairs from the start makes start_page/end_page exact, not estimated.
    """
    word_pages = [(w, p["page"]) for p in pages for w in p["text"].split()]

    chunks, i = [], 0
    while i < len(word_pages):
        window = word_pages[i:i + chunk_size]
        page_nums = [pg for _, pg in window]
        chunks.append({
            "text": " ".join(w for w, _ in window),
            "start_page": min(page_nums),
            "end_page": max(page_nums),
            "page_breaks": page_breaks(page_nums),
        })
        i += chunk_size - overlap
    return chunks
