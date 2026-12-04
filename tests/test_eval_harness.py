"""Tests for the evaluation harness logic: question parsing, scoring rules,
provider and tracing configuration.

The harness produces the numbers every docs page quotes, so its rules are code
worth pinning. One test is a regression test for a measurement error that
docs/11 records: the first M3 check passed an answer that named the wrong paper.
"""

import pytest

import evaluate
import providers
import tracing
from evaluate_mcp import (
    choice_ok,
    load_tool_choice,
    question_type,
    regex_grade,
    summarise,
    unnecessary,
)

# --- question files -------------------------------------------------------------


def test_ten_questions_parse_with_ids_and_categories():
    questions = evaluate.load_questions()
    assert [q["id"] for q in questions] == [f"Q{i}" for i in range(1, 11)]
    assert all(q["category"] and q["text"].endswith("?") for q in questions)


def test_tool_choice_set_parses_twelve_entries():
    entries = {e["id"]: e for e in load_tool_choice()}
    assert sorted(entries) == sorted([f"O{i}" for i in range(1, 6)] + [f"M{i}" for i in range(1, 6)] + ["S1", "S2"])
    assert all(entries[f"M{i}"]["checks"] for i in range(1, 6))
    assert all(entries[f"O{i}"]["expected"] for i in range(1, 6))


@pytest.mark.parametrize(
    ("qid", "qtype"),
    [("Q1", "content"), ("Q8", "content"), ("Q9", "refusal"), ("Q10", "refusal"),
     ("O3", "refusal"), ("M2", "meta"), ("S1", "smalltalk")],
)
def test_question_types(qid, qtype):
    assert question_type(qid) == qtype


# --- scoring rules --------------------------------------------------------------


def test_m3_check_rejects_an_answer_that_names_the_wrong_paper():
    checks = {e["id"]: e for e in load_tool_choice()}["M3"]["checks"]
    wrong = (
        'The paper "LoRA" appears to be the longest. Pages seen: "Attention Is All You '
        'Need" (page 1), "Language Models are Few-Shot Learners" (GPT-3) (page 20).'
    )
    right = "The longest is Language Models are Few-Shot Learners, with 75 pages."
    assert regex_grade(wrong, checks) == "fail"
    assert regex_grade(right, checks) == "pass"


@pytest.mark.parametrize(
    ("qtype", "tools", "config", "ok", "extra"),
    [
        ("content", ["ask_papers"], "mcp-all", True, 0),
        ("content", [], "mcp-all", False, 0),  # a content question must retrieve
        ("content", ["list_papers", "search_papers"], "mcp-all", False, 1),
        ("refusal", [], "direct", True, 0),  # refusing without a search is allowed
        ("refusal", ["search_ml_papers"], "direct", True, 0),
        ("meta", ["list_papers"], "mcp-all", True, 0),
        ("meta", ["search_papers"], "mcp-all", False, 1),
        ("meta", ["search_ml_papers"], "direct", None, None),  # tool not available
        ("smalltalk", [], "mcp-all", True, 0),
        ("smalltalk", ["search_papers"], "mcp-all", False, 1),
    ],
)
def test_tool_choice_rules(qtype, tools, config, ok, extra):
    assert choice_ok(qtype, tools, config) is ok
    assert unnecessary(qtype, tools, config) == extra


def test_summary_counts_partial_as_half_and_skips_missing_configs():
    def rec(qid, grade, tools=()):
        return {
            "question": qid, "type": question_type(qid), "config": "mcp-all", "grade": grade,
            "tool_calls": [{"tool": t, "args": {}} for t in tools], "choice_ok": True,
            "unnecessary": 0, "seconds": 1.0, "input_tokens": 10, "output_tokens": 5,
        }

    records = [rec("Q1", "pass", ["ask_papers"]), rec("Q2", "partial", ["ask_papers"]), rec("M1", "pass", ["list_papers"])]
    row = summarise(records, ("mcp-all",))["mcp-all"]

    assert row["score_10"] == 0.75
    assert row["grades_10"] == "1 / 1 / 0"
    assert row["meta_correct"] == "100% (1/1)"
    assert row["tools"] == {"ask_papers": 2, "list_papers": 1}


def test_select_configs_skips_unset_models_and_stops_below_two(capsys):
    configs = [{"name": "a", "llm": "m"}, {"name": "b", "llm": None}, {"name": "c", "llm": "m"}]
    assert [c["name"] for c in evaluate.select_configs(configs)] == ["a", "c"]
    assert "skipping b" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="Fewer than two"):
        evaluate.select_configs([{"name": "a", "llm": "m"}, {"name": "b", "llm": ""}])


# --- providers and tracing ------------------------------------------------------


def test_missing_key_raises_before_any_call(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        providers.get_chat_model("openai", "gpt-4o-mini")


def test_azure_names_every_missing_variable(monkeypatch):
    for name in ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "OPENAI_API_VERSION"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError) as exc:
        providers.get_chat_model("azure", "deployment")
    assert all(n in str(exc.value) for n in ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "OPENAI_API_VERSION"))


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="Unknown provider"):
        providers.get_chat_model("cohere", "x")


def test_openai_model_is_built_at_temperature_zero(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-used")
    model = providers.get_chat_model("openai", "gpt-4o-mini")
    assert (model.model_name, model.temperature) == ("gpt-4o-mini", 0)


def test_tracing_is_off_without_both_keys(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    assert tracing.enabled() is False
    assert tracing.callbacks() == []


# --- cost per answer (evaluate_multi) ------------------------------------------


def test_price_lookup_prefers_the_longest_prefix():
    from evaluate_multi import price_of

    assert price_of("gpt-4o-mini-2024-07-18") == (0.15, 0.60)
    assert price_of("gpt-4o-2024-08-06") == (2.50, 10.00)
    with pytest.raises(KeyError, match="add it to PRICES"):
        price_of("claude-x")


def test_cost_counts_every_model_and_discounts_cached_input():
    from evaluate_multi import cost_of

    usage = {
        "gpt-4o-2024-08-06": {"input_tokens": 2000, "output_tokens": 100, "input_token_details": {"cache_read": 1000}},
        "gpt-4o-mini-2024-07-18": {"input_tokens": 1053, "output_tokens": 69},
    }
    total, per_model = cost_of(usage)

    # 1000 uncached + 1000 cached at half price, 100 out, on gpt-4o
    assert per_model["gpt-4o-2024-08-06"]["usd"] == pytest.approx((1000 * 2.5 + 1000 * 1.25 + 100 * 10) / 1e6)
    # docs/09's measured gpt-4o-mini answer: $0.000200
    assert per_model["gpt-4o-mini-2024-07-18"]["usd"] == pytest.approx(0.000200, abs=1e-6)
    assert total == pytest.approx(sum(m["usd"] for m in per_model.values()))
