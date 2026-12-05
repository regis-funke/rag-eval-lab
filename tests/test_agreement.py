"""Tests for src/agreement.py: the fixed score-to-grade rule and the counting.

The parse test doubles as a regression check on docs/10: read back from the
committed judged report, the in-house judges must still agree with the hand
grades 18/20 and 17/20, the figures docs/10 published. With Nova's Q5 hand
grade corrected (docs/15) they become 19/20 and 18/20, and 19/20 and 17/20 in
the second report.
"""

import math

import pytest

from agreement import (
    NO_SCORE,
    agreement,
    confusion,
    corrected,
    grade_from_score,
    parse_judged,
    sensitivity,
)
from evaluate import RESULTS_DIR

JUDGED = RESULTS_DIR / "judged_eval_2026-08-12_1203.md"


@pytest.mark.parametrize(
    ("score", "grade"),
    [
        (1.0, "pass"),
        (0.99, "partial"),
        (0.5, "partial"),
        (0.0, "fail"),
        (math.nan, NO_SCORE),
        (None, NO_SCORE),
    ],
)
def test_score_maps_to_grade_by_the_fixed_rule(score, grade):
    # Same rule as judge.grade_from: all claims supported, none, or some.
    assert grade_from_score(score) == grade


def test_a_lower_pass_line_is_possible_but_explicit():
    assert grade_from_score(0.85, pass_at=0.8) == "pass"
    assert grade_from_score(0.85) == "partial"


def rows(*pairs):
    return [
        {"question_id": f"Q{i}", "config": "c", "hand": hand, "g": got}
        for i, (hand, got) in enumerate(pairs, 1)
    ]


def test_agreement_counts_and_lists_every_miss():
    a = agreement(rows(("pass", "pass"), ("partial", "pass"), ("fail", "fail")), "g")
    assert (a["agree"], a["total"]) == (2, 3)
    assert a["misses"] == [{"question_id": "Q2", "config": "c", "hand": "partial", "g": "pass"}]


def test_no_score_is_a_disagreement_and_missing_reference_is_skipped():
    a = agreement(rows(("pass", NO_SCORE), (None, "pass")), "g")
    assert (a["agree"], a["total"]) == (0, 1)


def test_confusion_counts_pairs():
    c = confusion(rows(("pass", "pass"), ("pass", "partial"), ("pass", "pass")), "g")
    assert c == {("pass", "pass"): 2, ("pass", "partial"): 1}


def test_sensitivity_reports_each_line():
    data = [
        {"question_id": "Q1", "config": "c", "hand": "pass", "s": 0.85},
        {"question_id": "Q2", "config": "c", "hand": "partial", "s": 0.6},
    ]
    assert sensitivity(data, "s", pass_ats=(1.0, 0.8)) == [(1.0, 1, 2), (0.8, 2, 2)]


def test_judged_report_parses_and_still_gives_the_docs10_figures():
    judged = parse_judged(JUDGED)
    assert len(judged) == 20
    q5 = next(r for r in judged if (r["question_id"], r["config"]) == ("Q5", "gen-bedrock"))
    assert (q5["hand"], q5["judge_groundedness"]) == ("partial", "pass")

    g = agreement(judged, "judge_groundedness")
    c = agreement(judged, "judge_correctness")
    assert (g["agree"], g["total"]) == (18, 20)
    assert (c["agree"], c["total"]) == (17, 20)


def test_parse_judged_refuses_a_file_without_verdicts(tmp_path):
    empty = tmp_path / "judged_x.md"
    empty.write_text("# nothing here\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        parse_judged(empty)


@pytest.mark.parametrize(
    "name, published, fixed",
    [
        ("judged_eval_2026-08-12_1203.md", (18, 17), (19, 18)),
        ("judged_eval_2026-08-12_1251.md", (18, 16), (19, 17)),
    ],
)
def test_correcting_nova_q5_moves_both_judges_up_by_one(name, published, fixed):
    judged = parse_judged(RESULTS_DIR / name)

    def counts(rows):
        return tuple(agreement(rows, k)["agree"] for k in ("judge_groundedness",
                                                             "judge_correctness"))

    assert counts(judged) == published
    assert counts(corrected(judged, name)) == fixed
    # The one groundedness disagreement left is Nova's Q3, in both reports.
    left = agreement(corrected(judged, name), "judge_groundedness")["misses"]
    assert [(m["question_id"], m["config"]) for m in left] == [("Q3", "gen-bedrock")]


def test_corrected_leaves_other_reports_alone():
    data = [{"question_id": "Q5", "config": "gen-bedrock", "hand": "partial"}]
    assert corrected(data, "judged_eval_2099-01-01_0000.md") == data
