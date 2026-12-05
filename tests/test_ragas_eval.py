"""Tests for src/ragas_eval.py, without Ragas, a model or a key.

Ragas is an optional install (requirements-ragas.txt) and CI does not have it,
so the module must import without it, and everything up to the metric call is
tested with fakes: which inputs each metric gets, what happens when one raises,
how usage is priced, and how the report is assembled from saved scores.
"""

import asyncio
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import ragas_eval
from agreement import parse_judged
from evaluate import RESULTS_DIR
from ragas_eval import (
    METRICS,
    UsageCounter,
    chunk_texts,
    merge,
    render,
    score_answer,
)

SRC = Path(__file__).resolve().parent.parent / "src"
JUDGED = RESULTS_DIR / "judged_eval_2026-08-12_1203.md"


def test_module_imports_without_ragas():
    code = (
        f"import sys; sys.path.insert(0, {str(SRC)!r}); import ragas_eval; "
        "print('ragas' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"


# --- each metric sees only its own inputs ----------------------------------------


class FakeMetric:
    def __init__(self, value=0.5, error=None):
        self.value, self.error, self.calls = value, error, []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(value=self.value)


@pytest.mark.anyio
async def test_each_metric_gets_its_own_inputs():
    metrics = {name: FakeMetric() for name in METRICS}
    await score_answer(metrics, "Q?", "ANSWER", ["CTX"], "REFERENCE")

    assert metrics["faithfulness"].calls == [
        {"user_input": "Q?", "response": "ANSWER", "retrieved_contexts": ["CTX"]}
    ]
    # Correctness is judged against the reference, never the context: the same
    # blindness rule as judge_correctness (docs/10).
    for name in ("factual_recall", "factual_f1"):
        assert metrics[name].calls == [{"response": "ANSWER", "reference": "REFERENCE"}]
    assert metrics["answer_relevancy"].calls == [{"user_input": "Q?", "response": "ANSWER"}]
    assert metrics["context_precision"].calls == [
        {"user_input": "Q?", "reference": "REFERENCE", "retrieved_contexts": ["CTX"]}
    ]


@pytest.mark.anyio
async def test_a_failing_metric_scores_nan_and_keeps_the_error():
    metrics = {
        "faithfulness": FakeMetric(error=ValueError("no statements")),
        "factual_recall": FakeMetric(value=1.0),
    }
    scores, errors = await score_answer(metrics, "Q?", "A", ["C"], "R")
    assert math.isnan(scores["faithfulness"])
    assert errors == {"faithfulness": "ValueError: no statements"}
    assert scores["factual_recall"] == 1.0


@pytest.mark.anyio
async def test_a_stuck_metric_times_out_instead_of_holding_the_run():
    class Stuck:
        async def ascore(self, **kwargs):
            await asyncio.sleep(10)

    scores, errors = await score_answer({"faithfulness": Stuck()}, "Q?", "A", ["C"], "R",
                                        timeout=0.01)
    assert math.isnan(scores["faithfulness"])
    assert errors["faithfulness"].startswith("TimeoutError")


def test_chunks_carry_source_and_page_like_the_generator_saw_them():
    doc = SimpleNamespace(
        metadata={"source": "LORA.pdf", "page_label": "10"}, page_content="rank r = 1"
    )
    assert chunk_texts([doc]) == ["[LORA.pdf p.10]\nrank r = 1"]


# --- usage and cost ----------------------------------------------------------------


def test_usage_counter_prices_chat_and_embedding_tokens():
    u = UsageCounter()
    u.add({"object": "chat.completion", "model": "gpt-4o-2024-08-06",
           "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 100_000,
                     "prompt_tokens_details": {"cached_tokens": 0}}})
    u.add({"object": "list", "model": "text-embedding-3-large",
           "usage": {"prompt_tokens": 1_000_000}})
    u.add({"object": "chat.completion", "model": "gpt-4o"})  # no usage: ignored

    assert u.chat["gpt-4o-2024-08-06"]["input_tokens"] == 1_000_000
    assert u.embedding_tokens == 1_000_000
    # $2.50 input + $1.00 output + $0.13 embedding
    assert u.usd() == pytest.approx(3.63)


# --- the report, from saved scores -------------------------------------------------


def fake_scored():
    judged = parse_judged(JUDGED)
    scored = []
    for r in judged:
        perfect = r["hand"] == "pass"
        scores = {name: 1.0 if perfect else 0.5 for name in METRICS}
        scored.append({"question_id": r["question_id"], "config": r["config"],
                       "scores": scores, "errors": {}, "seconds": 1.0})
    scored[-1]["scores"]["faithfulness"] = float("nan")
    scored[-1]["errors"] = {"faithfulness": "ValueError: x"}
    return scored


def test_merge_grades_every_score_and_keeps_the_judges_verdicts():
    rows = merge(fake_scored(), parse_judged(JUDGED))
    assert len(rows) == 20
    q5 = next(r for r in rows if (r["question_id"], r["config"]) == ("Q5", "gen-bedrock"))
    assert q5["faithfulness_grade"] == "partial"
    assert q5["judge_groundedness"] == "pass"
    assert rows[-1]["faithfulness_grade"] == "no score"


def test_merge_stops_on_an_answer_the_judges_never_saw():
    scored = [{"question_id": "Q99", "config": "gen-openai", "scores": {}, "errors": {}}]
    with pytest.raises(SystemExit):
        merge(scored, parse_judged(JUDGED))


def test_render_reports_counts_misses_and_cost():
    data = {
        "meta": {"report": "eval_2026-08-12_1203.md", "model": "gpt-4o",
                 "ragas_version": "0.4.4", "seconds": 60.0, "concurrency": 4,
                 "usd": 1.0, "chat_tokens": {"input": 10, "output": 5},
                 "embedding_tokens": 3},
        "rows": fake_scored(),
    }
    text = render(data, merge(data["rows"], parse_judged(JUDGED)))

    # The fake scores mirror the hand grades except the one NaN, which counts
    # against Ragas: 19 / 20.
    assert "| Ragas `faithfulness` | claims supported by context | 19 / 20 |" in text
    assert "| in-house groundedness judge | claims supported by context | 18 / 20 |" in text
    assert "Q10 gen-bedrock `faithfulness`: ValueError: x" in text
    assert "$0.0500 per answer" in text


def test_judged_path_follows_the_report_name():
    path = ragas_eval.judged_path_for("evals/results/eval_2026-08-12_1251.md")
    assert path.name == "judged_eval_2026-08-12_1251.md"


# --- explain: the claim lists behind a disagreement -------------------------------


def nli(*pairs):
    return SimpleNamespace(statements=[
        SimpleNamespace(statement=s, verdict=v, reason=f"because {s}") for s, v in pairs
    ])


class FakeFaithfulness:
    def __init__(self):
        self.seen = {}

    async def _create_statements(self, question, answer):
        self.seen["statements"] = (question, answer)
        return ["s1", "s2"]

    async def _create_verdicts(self, statements, context):
        self.seen["context"] = context
        return nli(("s1", 1), ("s2", 0))


class FakeRecall:
    def __init__(self):
        self.seen = {}

    async def _decompose_claims(self, text):
        self.seen["decomposed"] = text
        return ["r1"]

    async def _verify_claims(self, claims, against):
        self.seen["against"] = against
        return nli(("r1", 1))


@pytest.mark.anyio
async def test_explain_checks_answer_against_context_and_reference_against_answer():
    faith, recall = FakeFaithfulness(), FakeRecall()
    out = await ragas_eval.explain_answer(
        {"faithfulness": faith, "factual_recall": recall}, "Q?", "ANSWER", ["C1", "C2"], "REF"
    )
    assert faith.seen == {"statements": ("Q?", "ANSWER"), "context": "C1\nC2"}
    # Recall decomposes the reference and looks for it in the answer, not the context.
    assert recall.seen == {"decomposed": "REF", "against": "ANSWER"}
    assert [v["verdict"] for v in out["faithfulness"]] == [True, False]
    assert ragas_eval._share(out["faithfulness"]) == 0.5
    assert math.isnan(ragas_eval._share([]))


def test_only_answers_that_disagree_are_explained():
    rows = merge(fake_scored(), parse_judged(JUDGED))
    picked = ragas_eval.disagreements(rows)
    # fake_scored mirrors the hand grade except the last row's NaN faithfulness.
    assert [(r["question_id"], r["config"]) for r in picked] == [("Q10", "gen-bedrock")]


def test_render_explain_shows_stored_and_recomputed_side_by_side():
    rows = merge(fake_scored(), parse_judged(JUDGED))
    explained = [{
        "row": rows[0], "answer": "A | with pipe", "reference": "REF",
        "faithfulness": [{"statement": "s1", "verdict": True, "reason": "ok"}],
        "factual_recall": [],
    }]
    text = ragas_eval.render_explain({"meta": {"report": "r.md"}}, explained)
    assert "stored 1.00 (pass), recomputed 1.00" in text
    assert "| ✓ | s1 | ok |" in text
    assert "no statements extracted" in text
    assert "max_tokens=4096" in text
