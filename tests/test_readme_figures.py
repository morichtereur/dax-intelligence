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
