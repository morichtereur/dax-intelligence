"""The answer table in the README must match the recorded run."""

import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_answer_table_matches_the_recorded_run():
    run = json.loads((ROOT / "eval/results/answers_databricks-gpt-oss-120b.json").read_text(encoding="utf-8"))
    s = run["summary"]
    assert f"| Right answers | **{s['answered_correct']} of {s['questions']}** |" in README
    assert f"| Wrong, and flagged by the citation check | {len(s['wrong_and_flagged'])} |" in README
    assert f"| Wrong, and not flagged | {len(s['wrong_but_passed'])} |" in README
    assert f"| Right, but flagged | {len(s['correct_but_flagged'])} |" in README


def test_unseen_reports_table_matches_the_recorded_run():
    run = json.loads((ROOT / "eval/results/answers_2026_databricks-gpt-oss-120b.json").read_text(encoding="utf-8"))
    s = run["summary"]
    assert f"| Right answers on unseen reports | **{s['answered_correct']} of {s['questions']}** |" in README
    assert f"| Declined | {s['declined']} |" in README
    assert f"| Wrong | {s['answered'] - s['answered_correct']} |" in README


def test_the_repaired_run_is_quoted_correctly():
    run = json.loads((ROOT / "eval/results/answers_2026_repaired_databricks-gpt-oss-120b.json").read_text(encoding="utf-8"))
    s = run["summary"]
    assert f"[{s['answered_correct']} of {s['questions']}](eval/results/answers_2026_repaired" in README
