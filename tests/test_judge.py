"""Tests for src/judge.py: the computed verdict, the judges' blindness, parsing.

No model is called. The judges are handed a fake that records the prompt, which
is enough to pin down the design rule docs/10 rests on: the groundedness judge
never sees the expected answer, and the correctness judge never sees the
retrieved context.
"""

import pytest
from pydantic import ValidationError

import judge
from judge import (
    ClaimVerdict,
    CorrectnessVerdict,
    GroundednessVerdict,
    grade_from,
    judge_correctness,
    judge_groundedness,
    parse_expected,
    parse_report,
)

REPORT = judge.RESULTS_DIR / "eval_2026-08-12_1203.md"


def claims(*supported):
    return [ClaimVerdict(claim=f"c{i}", supported=s, evidence="") for i, s in enumerate(supported)]


# --- grade_from: computed, never generated ---------------------------------------


@pytest.mark.parametrize(
    ("verdict", "grade"),
    [
        (GroundednessVerdict(is_refusal=True, claims=[]), "pass"),
        (GroundednessVerdict(is_refusal=False, claims=[]), "fail"),
        (GroundednessVerdict(is_refusal=False, claims=claims(True, True)), "pass"),
        (GroundednessVerdict(is_refusal=False, claims=claims(True, True, False)), "partial"),
        (GroundednessVerdict(is_refusal=False, claims=claims(False, False)), "fail"),
    ],
)
def test_grade_is_derived_from_the_claims(verdict, grade):
    assert grade_from(verdict) == grade


def test_correctness_verdict_only_accepts_the_rubric_grades():
    assert CorrectnessVerdict(grade="partial", reason="x").grade == "partial"
    with pytest.raises(ValidationError):
        CorrectnessVerdict(grade="mostly", reason="x")


# --- blindness: each judge sees only its own evidence ----------------------------


class RecordingJudge:
    def __init__(self, result):
        self.result = result
        self.prompts = []

    def invoke(self, prompt, config=None):
        self.prompts.append(prompt)
        return self.result


def test_groundedness_judge_sees_context_not_the_expected_answer():
    fake = RecordingJudge(GroundednessVerdict(is_refusal=True, claims=[]))
    judge_groundedness("Q?", "ANSWER-TEXT", "CONTEXT-TEXT", "Q1", judge=fake)

    prompt = fake.prompts[0]
    assert "CONTEXT-TEXT" in prompt and "ANSWER-TEXT" in prompt
    assert "REFERENCE" not in prompt


def test_correctness_judge_sees_the_reference_not_the_context():
    fake = RecordingJudge(CorrectnessVerdict(grade="pass", reason="x"))
    judge_correctness("Q?", "ANSWER-TEXT", "EXPECTED-TEXT", "Q1", judge=fake)

    prompt = fake.prompts[0]
    assert "EXPECTED-TEXT" in prompt and "ANSWER-TEXT" in prompt
    assert "CONTEXT" not in prompt


@pytest.mark.parametrize(
    ("provider", "kwargs"),
    [
        ("openai", {"method": "json_schema", "strict": True}),
        # Converse has tool use but no JSON-schema response format.
        ("bedrock", {"method": "function_calling"}),
    ],
)
def test_schema_is_enforced_by_the_provider(monkeypatch, provider, kwargs):
    seen = {}

    class FakeModel:
        def with_structured_output(self, schema, **kw):
            seen.update(schema=schema, **kw)
            return "bound"

    monkeypatch.setattr(judge, "get_chat_model", lambda *a, **kw: FakeModel())
    assert judge._structured(CorrectnessVerdict, provider=provider) == "bound"
    assert seen == {"schema": CorrectnessVerdict, **kwargs}


# --- parsing the committed artefacts --------------------------------------------


def test_expected_answers_parse_for_all_ten_questions():
    expected = parse_expected()
    assert list(expected) == [f"Q{i}" for i in range(1, 11)]
    assert expected["Q1"].startswith("O(1)")
    assert "refusal" in expected["Q10"].lower()


def test_saved_report_parses_into_configs_answers_and_grades():
    configs, items, grades = parse_report(REPORT)

    assert configs, "configuration table"
    for cfg in configs.values():
        assert set(cfg) == {"chunk_size", "chunk_overlap", "embedding", "k", "retrieval"}
        # Reports before docs/14 have no retrieval column: they were vector-only.
        assert cfg["retrieval"] == "vector"
    assert {i["question_id"] for i in items} == {f"Q{i}" for i in range(1, 11)}
    assert all(i["answer"] and i["sources"] for i in items)
    assert set(grades) >= {f"Q{i}" for i in range(1, 11)}
