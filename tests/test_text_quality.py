import pdf_utils
import pytest
from pdf_utils import extract_text_by_page
from text_quality import is_readable, quality

PROSE = ("In 2024, the Group generated EBITDA before special items of €7.9 billion. "
         "This figure is slightly below the prior year and within the forecast range.")
# The text layer pypdf returns for a real page of BASF's 2024 report.
BROKEN = ("9ig]bYgg IYj]Yk Vm JY[aYbh JY[aYbh cjYfj]Yk 3BCCB*E 8 FM<QC 85 G74 NQR?BQ C@QOUM< UDQYC "
          "8WT@XRP?b BPcTaXP?b KP[aS_UP R]_TW_dR ZT[^TXSS PR_[T^P KYVSPR]_T_c T[aPTWP ZPR@TW")
TABLE = ("Revenues 33,220 30,583 Cost of sales (19,642) (18,501) Gross profit 13,578 12,082 "
         "Research (1,602) (1,469) Income tax (1,414) (1,263) Net income 4,734 3,935 9% 7% 20%")
JUMBLED = "Net revenue increased compared with the prior year in all segments and regions " + \
          "g&LMN8LS c!8J2846 g&LMN?76 g!L8S&& " * 4


def test_prose_and_financial_tables_are_readable():
    assert is_readable(PROSE)
    assert is_readable(TABLE)


def test_page_with_a_broken_character_map_is_rejected():
    assert not is_readable(BROKEN)
    assert quality(BROKEN) < 0.2 < 0.8 < quality(PROSE)


def test_readable_prose_with_garbled_figures_is_rejected():
    assert not is_readable(JUMBLED)


def test_short_pages_are_not_judged():
    assert is_readable("9ig]bYgg 2024")


@pytest.mark.parametrize("available, method, text", [(True, "ocr", PROSE), (False, "unreadable", "")])
def test_broken_pages_are_ocred_or_left_out_never_indexed(make_pdf, monkeypatch, available, method, text):
    monkeypatch.setattr(pdf_utils, "ocr_available", lambda: available)
    monkeypatch.setattr(pdf_utils, "ocr_page", lambda *a: PROSE)
    half = len(BROKEN) // 2
    pdf = make_pdf([PROSE[:90], BROKEN[:half] + "\n" + BROKEN[half:]])

    good, broken = extract_text_by_page(pdf)

    assert good["method"] == "text"
    assert (broken["method"], broken["text"]) == (method, text)


def test_page_with_digits_returned_by_name_is_rejected():
    page = "Total capital expenditure in million euros for the group and all of its segments in the year " \
           "/two.tf/zero.tf/two.tf/five.tf /one.tf/zero.tf"
    assert not is_readable(page)
    assert is_readable(page.replace("/two.tf/zero.tf/two.tf/five.tf /one.tf/zero.tf", "2025 10"))
