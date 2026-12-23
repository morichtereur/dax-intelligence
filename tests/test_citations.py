import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.figures import missing_figures  # noqa: E402
from app.llm import check_citations, highlight_citations, problems, references, tidy, verify_citations  # noqa: E402

CHUNKS = [
    {"company": "Infineon", "year": "2024", "section": "x", "approx_page": 81, "end_page": 83,
     "text": "Restructuring costs of €140 million were incurred. Impairment losses of €74 million."},
    {"company": "Infineon", "year": "2025", "section": "x", "approx_page": 53, "end_page": 55,
     "text": "Expenses of €139 million arose. In € millions: revenue 14,662 14,955. The margin was 17.5%."},
    {"company": "MunichRe", "year": "2025", "section": "x", "approx_page": 10, "end_page": 10,
     "text": "The result was €6.1bn, up 7.2 %."},
]


# ------------------------------------------------------------------ brackets
@pytest.mark.parametrize("text, expected", [
    ("(SAP, p.8)", [("SAP", None, 8)]),
    ("(SAP 2024, p.8)", [("SAP", "2024", 8)]),
    ("(Munich Re 2025, pp.45-47)", [("Munich Re", "2025", 45)]),
    ("(Infineon 2024, p.81; Infineon 2025, p.54)", [("Infineon", "2024", 81), ("Infineon", "2025", 54)]),
    ("(SAP 2025, p.41, p.43)", [("SAP", "2025", 41), ("SAP", "2025", 43)]),
])
def test_every_page_in_the_brackets_is_read(text, expected):
    assert references(text) == expected


def test_a_page_that_was_not_retrieved_is_flagged():
    citation, = verify_citations("Costs rose (Infineon 2024, p.200).", CHUNKS)
    assert not citation["page_ok"] and not citation["verified"]


def test_one_wrong_page_fails_the_whole_pair_of_brackets():
    citation, = check_citations("Costs rose (Infineon 2024, p.81; Infineon 2025, p.300).", CHUNKS)
    assert not citation["verified"]


# ------------------------------------------------------------------- figures
def test_the_published_case_is_caught():
    """140 + 139 + 74, added up by the model and shown as verified until now."""
    answer = "The program totaled roughly €350 million (Infineon 2024, p.81; Infineon 2025, p.54)."
    citation, = check_citations(answer, CHUNKS)
    assert citation["pages_ok"]
    assert citation["missing"] == ["350 million"]
    assert "350 million not found on Infineon 2024 p.81" in problems(verify_citations(answer, CHUNKS))


def test_a_correct_figure_passes():
    citation, = verify_citations("Costs were €140 million (Infineon 2024, p.82).", CHUNKS)
    assert citation["verified"]


def test_each_citation_answers_only_for_the_text_before_it():
    answer = "Costs were €140 million (Infineon 2024, p.81) and then €999 million (Infineon 2025, p.54)."
    first, second = check_citations(answer, CHUNKS)
    assert first["verified"]
    assert second["missing"] == ["999 million"]


@pytest.mark.parametrize("claim", [
    "€14.7 billion",            # table in € millions, rounded
    "€14,662 million",
    "17.5 percent",
    "In fiscal 2025, on August 1, 2025, see p.4",   # years, dates and pages are not amounts
])
def test_other_ways_to_print_the_same_figure_are_found(claim):
    assert missing_figures(claim, CHUNKS[1]["text"]) == []


@pytest.mark.parametrize("claim", ["€14.8 billion", "€139 billion", "18.5%", "€14,663 million"])
def test_wrong_figures_are_not_found(claim):
    assert missing_figures(claim, CHUNKS[1]["text"])


def test_german_number_format():
    assert missing_figures("€324.7 billion", "Umsatzerlöse 324.656 Mio. €") == []
    assert missing_figures("5.9%", "eine operative Rendite von 5,9 %") == []


def test_unknown_character_as_thousands_separator():
    assert missing_figures("€6,121 million", "Net result €m 6\ufffd121 5\ufffd690") == []


def test_the_answer_shows_why_a_citation_was_flagged():
    html = highlight_citations("It cost €9 million (Munich Re 2025, p.10).", CHUNKS)
    assert "cite-flag" in html and "9 million" in html
    assert "cite-ok" in highlight_citations("It made €6.1 billion (Munich Re 2025, p.10).", CHUNKS)


def test_brackets_and_hyphens_of_other_models_are_read():
    answer = tidy("Costs were €140\u202fmillion【Infineon\u202f2024, p.81】.")
    citation, = check_citations(answer, CHUNKS)
    assert citation["verified"]
    assert tidy("Mercedes\u2011Benz") == "Mercedes-Benz"


def test_brackets_in_a_row_back_one_claim():
    answer = "Costs were €140 million, then €139 million (Infineon 2024, p.81)(Infineon 2025, p.54)."
    assert [c["verified"] for c in check_citations(answer, CHUNKS)] == [True, True]
    wrong = answer.replace("139", "555")
    assert [c["missing"] for c in check_citations(wrong, CHUNKS)] == [["555 million"], ["555 million"]]


@pytest.mark.parametrize("name, key", [
    ("Volkswagen Group", "VW"), ("Volkswagen AG 2025", "VW"),
    ("Siemens Energy AG", "SiemensEnergy"), ("Siemens AG", "Siemens"),
])
def test_a_company_is_recognised_with_its_legal_form(name, key):
    chunks = [{"company": key, "year": "2025", "approx_page": 5, "end_page": 6, "text": "2.8"}]
    citation, = verify_citations(f"The margin was 2.8% ({name}, p.5).", chunks)
    assert citation["verified"] and citation["company"] == key


def test_a_section_name_after_the_year_is_ignored():
    from app.llm import references

    assert references("(BASF 2024 outlook, p.58)") == [("BASF", "2024", 58)]
    assert references("(SAP 2025 risk_report, p.41; SAP 2024, p.8)") == [("SAP", "2025", 41), ("SAP", "2024", 8)]


def test_formats_that_hid_two_right_answers():
    from app.llm import CITATION_RE, references, tidy

    def read(answer):
        return [r for m in CITATION_RE.finditer(tidy(answer)) for r in references(m.group(0))]

    assert read("(BMW 2024 | management_report | pp.65-67)") == [("BMW", "2024", 65)]
    assert read("KPS agreed to buy it (\u200bSiemens 2024 | management_report, p.13).") == [("Siemens", "2024", 13)]
    assert read("The iX3 (e.g., \u201cthe first vehicle of our NEUE KLASSE\u201d \u2013 BMW 2025, p.23; "
                "\u201cthe new BMW iX3*\u201d \u2013 BMW 2025, p.45).") == [("BMW", "2025", 23), ("BMW", "2025", 45)]
