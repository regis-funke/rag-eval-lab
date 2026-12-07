"""How far an automated grader agrees with the hand grades, and where it does not.

Shared by every comparison of graders in this repo: the two in-house judges
(docs/10), Ragas (docs/15), and the Databricks/MLflow judges (docs/13). One
place, so that "agreement" means the same thing in each document.

**One hand grade per answer.** The saved reports carry a single hand grade per
answer, on the rubric in `evals/eval_questions.md`. That rubric mixes content
and support: Nova's Q6 is *partial* because it adds a claim the retrieved
context does not carry. docs/10 compares both judges against that one grade,
and so does everything here.

**Hand grades can be wrong, and two were.** Nova's Q5 was graded *partial* in
both August reports for a claim that was in the context all along: the BERT PDF
restarts its page labels in the appendix, and `p.3` was page 14 (docs/15). Q8
was graded *pass* for every answer, although every answer drops the caveat the
rubric names ("adapting Wq alone needs a larger r"); by the rubric that is
*partial* (docs/15, decided 7 Dec 2026). The
reports keep the grade as recorded; `HAND_CORRECTIONS` holds the correction and
`corrected()` applies it, so both the published and the corrected figures can be
read back from the same files. Where a grader measures something the hand
grade does not (relevance, retrieval precision), there is nothing to agree with,
and the report says so instead of inventing a reference.

**Scores become grades by a rule fixed before looking.** Ragas returns a number
between 0 and 1; the hand grades are pass, partial, fail. Any threshold chosen
after seeing the scores can manufacture whatever agreement one wants. The
mapping below is fixed in advance and is the same rule `judge.grade_from` uses
on the in-house judge's claim list: every claim supported is a pass, none is a
fail, anything between is partial. Applied to a fraction of supported claims
that is exactly score == 1, score == 0, and the rest. The difference between
Ragas and the in-house judge is then a difference in how claims are extracted
and checked, not in where a line was drawn.

`sensitivity()` shows how much the agreement moves with the line. It is a
secondary result, labelled as one, and never the headline.
"""

import math
import re
from collections import Counter
from pathlib import Path

GRADES = ("pass", "partial", "fail")

# Fixed before any Ragas score was seen (5 Dec 2026). See the module docstring.
PASS_AT = 1.0
FAIL_AT = 0.0
NO_SCORE = "no score"

# Corrections to hand grades found after a report was written, per judged report.
# Nova's Q5: the [SEP]/[CLS] sentence was in the retrieved context, on the BERT
# appendix page labelled "3" (physical page 14), in both reports (docs/15).
# Q8, both generators: the answers omit "adapting Wq alone needs a larger r",
# which the rubric names as the part being tested. The sentence was in the
# retrieved context (LoRA p.10). Partial by the rubric (docs/15, 7 Dec 2026).
_Q8_PARTIAL = {("Q8", "gen-openai"): "partial", ("Q8", "gen-bedrock"): "partial"}
HAND_CORRECTIONS = {
    "judged_eval_2026-08-12_1203.md": {("Q5", "gen-bedrock"): "pass", **_Q8_PARTIAL},
    "judged_eval_2026-08-12_1251.md": {("Q5", "gen-bedrock"): "pass", **_Q8_PARTIAL},
}


def grade_from_score(score, pass_at=PASS_AT, fail_at=FAIL_AT):
    """Map a 0..1 score to the hand-grade scale. NaN and None have no grade."""
    if score is None or (isinstance(score, float) and math.isnan(score)):
        return NO_SCORE
    if score >= pass_at:
        return "pass"
    if score <= fail_at:
        return "fail"
    return "partial"


def pass_or_below(grade):
    """A grade on the two-level scale a yes / no judge works on (docs/13).

    Partial and fail are both below pass. None stays None (no reference grade),
    and no score stays no score, so neither turns into an agreement.
    """
    if grade is None or grade == NO_SCORE:
        return grade
    return "pass" if grade == "pass" else "below pass"


def agreement(rows, key, against="hand"):
    """Count agreement of rows[key] with rows[against], and list every miss.

    Rows without a reference grade are skipped. A grader that returns no score
    counts as a disagreement, because it did not give the answer the reference
    gave; the misses list says which ones those were.
    """
    agree, total, misses = 0, 0, []
    for r in rows:
        ref = r.get(against)
        if ref is None:
            continue
        total += 1
        got = r.get(key)
        if got == ref:
            agree += 1
        else:
            misses.append(
                {"question_id": r["question_id"], "config": r["config"],
                 against: ref, key: got}
            )
    return {"agree": agree, "total": total, "misses": misses}


def confusion(rows, key, against="hand"):
    """Counter of (reference, grader) pairs, for the full picture behind a rate."""
    return Counter(
        (r[against], r.get(key)) for r in rows if r.get(against) is not None
    )


def sensitivity(rows, score_key, against="hand", pass_ats=(1.0, 0.9, 0.8, 0.7, 0.5)):
    """Agreement at other pass lines. Secondary: shows the cost of the fixed rule."""
    out = []
    for pass_at in pass_ats:
        graded = [
            {**r, "_g": grade_from_score(r.get(score_key), pass_at=pass_at)} for r in rows
        ]
        a = agreement(graded, "_g", against)
        out.append((pass_at, a["agree"], a["total"]))
    return out


def rate(a):
    """'18 / 20' - the count, not a percentage, at n = 20."""
    return f"{a['agree']} / {a['total']}"


def parse_judged(path):
    """Hand grade and both in-house judges' grades per answer, from judged_*.md.

    Reading the saved verdicts rather than re-running the judges keeps the
    comparison on exactly the grades docs/10 reported.
    """
    text = Path(path).read_text(encoding="utf-8")
    rows = []
    pattern = (
        r"^\|\s*(Q\d+)\s*\|\s*([\w-]+)\s*\|\s*(\w+|-)\s*\|\s*(\w+)\s*\|\s*(\w+)\s*\|\s*\d+\s*\|$"
    )
    for qid, config, hand, grounded, correct in re.findall(pattern, text, re.MULTILINE):
        rows.append(
            {
                "question_id": qid,
                "config": config,
                "hand": None if hand == "-" else hand,
                "judge_groundedness": grounded,
                "judge_correctness": correct,
            }
        )
    if not rows:
        raise SystemExit(f"No verdict rows found in {path}.")
    return rows


def corrected(rows, report_name, corrections=HAND_CORRECTIONS):
    """The rows with the hand grades corrected for this report, if any were."""
    fixes = corrections.get(Path(report_name).name, {})
    return [{**r, "hand": fixes.get((r["question_id"], r["config"]), r["hand"])} for r in rows]
