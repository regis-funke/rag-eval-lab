"""Tests for src/agreement.py: the fixed score-to-grade rule and the counting.

The parse test doubles as a regression check on docs/10: read back from the
committed judged report, the in-house judges must still agree with the hand
grades 18/20 and 17/20, the figures docs/10 published. With the hand grades
corrected (Nova's Q5 up to pass, Q8 down to partial; docs/15) they become 17/20
and 16/20, and 17/20 and 15/20 in the second report.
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
        ("judged_eval_2026-08-12_1203.md", (18, 17), (17, 16)),
        ("judged_eval_2026-08-12_1251.md", (18, 16), (17, 15)),
    ],
)
def test_corrections_q5_up_and_q8_down_give_the_quoted_figures(name, published, fixed):
    judged = parse_judged(RESULTS_DIR / name)

    def counts(rows):
        return tuple(agreement(rows, k)["agree"] for k in ("judge_groundedness",
                                                             "judge_correctness"))

    assert counts(judged) == published
    assert counts(corrected(judged, name)) == fixed
    # Groundedness disagreements left: Nova's Q3, and Q8 for both generators,
    # where the answers are grounded but incomplete and the one hand grade
    # mixes the two (docs/10).
    left = agreement(corrected(judged, name), "judge_groundedness")["misses"]
    assert sorted((m["question_id"], m["config"]) for m in left) == [
        ("Q3", "gen-bedrock"),
        ("Q8", "gen-bedrock"),
        ("Q8", "gen-openai"),
    ]


def test_corrected_leaves_other_reports_alone():
    data = [{"question_id": "Q5", "config": "gen-bedrock", "hand": "partial"}]
    assert corrected(data, "judged_eval_2099-01-01_0000.md") == data


def test_pass_or_below_keeps_no_score_and_no_reference_apart():
    from agreement import NO_SCORE, pass_or_below

    assert [pass_or_below(g) for g in ("pass", "partial", "fail")] == [
        "pass", "below pass", "below pass"]
    # Neither may turn into an agreement with something else.
    assert pass_or_below(None) is None
    assert pass_or_below(NO_SCORE) == NO_SCORE
