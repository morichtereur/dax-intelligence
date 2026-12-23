import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.figures import figures  # noqa: E402
from app.llm import check_citations, exact_pages  # noqa: E402
from pipeline.chunking import chunk_pages, split_by_page  # noqa: E402

PAGES = [
    {"page": 198, "text": "The HR department acts as a business partner."},
    {"page": 199, "text": "Total number of employees 175,264"},
    {"page": 201, "text": "Women in management 26.4 percent, employees 175,264"},
]


def excerpts(**kwargs):
    return [{**c, "company": "Mercedes", "year": "2024", "section": "x", "approx_page": c["start_page"]}
            for c in chunk_pages(PAGES, **kwargs)]


def test_a_chunk_knows_where_each_page_begins():
    chunk, = excerpts()
    assert chunk["page_breaks"] == "198:0 199:8 201:13"
    assert split_by_page(chunk["text"], chunk["page_breaks"]) == {p["page"]: p["text"] for p in PAGES}


def test_the_citation_moves_to_the_nearest_page_that_prints_the_figure():
    before = "It employed **175,264 people** (Mercedes 2024, p.198)."
    assert not check_citations(before, excerpts())[0]["verified"]
    after = exact_pages(before, excerpts())
    assert after == "It employed **175,264 people** (Mercedes 2024, p.199)."
    assert check_citations(after, excerpts())[0]["verified"]


def test_a_right_page_and_a_figure_that_is_nowhere_stay_as_they_are():
    for answer in ("It employed 175,264 people (Mercedes 2024, p.201).",
                   "It employed 180,000 people (Mercedes 2024, p.198).",
                   "HR is a business partner (Mercedes 2024, p.201)."):
        assert exact_pages(answer, excerpts()) == answer


def test_two_brackets_in_a_row_back_the_same_claim():
    answer = "It employed 175,264 people (Mercedes 2024, p.198)(Mercedes 2024, p.201)."
    assert exact_pages(answer, excerpts()) == "It employed 175,264 people (Mercedes 2024, p.199)(Mercedes 2024, p.201)."


def test_the_page_after_a_chunk_boundary_is_put_together():
    small = excerpts(chunk_size=10, overlap=2)
    assert len(small) > 1
    assert "p.199" in exact_pages("It employed 175,264 people (Mercedes 2024, p.198).", small)


def test_an_index_without_page_breaks_still_works():
    old = [{k: v for k, v in c.items() if k != "page_breaks"} for c in excerpts()]
    answer = "It employed 175,264 people (Mercedes 2024, p.198)."
    assert exact_pages(answer, old) == answer
    assert check_citations(answer, old)[0]["verified"]


def test_a_month_and_year_is_not_read_as_a_figure():
    assert not figures("The programme started in January 2024.")
    assert not figures("On January 20, 2024 it started.")
