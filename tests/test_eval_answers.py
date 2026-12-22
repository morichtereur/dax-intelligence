import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

from eval_answers import is_correct, summary  # noqa: E402


def test_every_gold_answer_is_recognised_in_itself_and_not_in_another():
    questions = json.loads((ROOT / "eval" / "gold_pages.json").read_text(encoding="utf-8"))["questions"]
    for q in questions:
        assert is_correct(q["answer"], f"The report states {q['answer']}."), q["id"]
        assert not is_correct(q["answer"], "The retrieved excerpts do not cover this."), q["id"]


def test_the_summary_separates_wrong_answers_the_check_missed():
    row = {"id": "a", "correct": False, "passed": True, "answer_retrieved": True,
           "citations": [{"pages_ok": True, "missing": []}]}
    s = summary([row, {**row, "id": "b", "passed": False}, {**row, "id": "c", "citations": []}])
    assert (s["wrong_but_passed"], s["wrong_and_flagged"], s["declined"]) == (["a"], ["b"], 1)
