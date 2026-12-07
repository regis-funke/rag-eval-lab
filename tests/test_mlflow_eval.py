"""Tests for src/mlflow_eval.py, without MLflow, a model or a key.

MLflow is an optional install (requirements-mlflow.txt) and CI does not have
it, so the module must import without it. What is tested: the rule that turns
verdicts into grades, the rubric handed to `make_judge`, the chunks the
replayed trace carries, how verdicts are read back off evaluated traces, the
report, the stability comparison, and the figures docs/13 quotes, recomputed
from the saved runs.
"""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import mlflow_eval
from agreement import NO_SCORE, agreement, corrected, parse_judged
from evaluate import RESULTS_DIR
from judge import CORRECTNESS_PROMPT
from mlflow_eval import (
    JUDGES,
    RUBRIC_INSTRUCTIONS,
    collect,
    flips,
    grade_from_value,
    merge,
    render,
    retriever_output,
)
from ragas_eval import chunk_texts

SRC = Path(__file__).resolve().parent.parent / "src"
JUDGED = RESULTS_DIR / "judged_eval_2026-08-12_1203.md"


def test_module_imports_without_mlflow():
    code = (
        f"import sys; sys.path.insert(0, {str(SRC)!r}); import mlflow_eval; "
        "print('mlflow' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"


# --- verdicts to grades, fixed before running ------------------------------------


@pytest.mark.parametrize(
    "judge, value, grade",
    [
        ("retrieval_groundedness", "yes", "pass"),
        ("retrieval_groundedness", "no", "fail"),
        ("correctness", "yes", "pass"),
        ("correctness", None, NO_SCORE),
        ("correctness", "maybe", NO_SCORE),
        ("rubric", "partial", "partial"),
        ("rubric", "yes", NO_SCORE),
        # Descriptive judges have no hand grade to agree with.
        ("relevance_to_query", "yes", NO_SCORE),
    ],
)
def test_grade_from_value(judge, value, grade):
    assert grade_from_value(judge, value) == grade


def test_a_binary_no_is_never_read_as_partial():
    assert {grade_from_value("correctness", v) for v in ("yes", "no")} == {"pass", "fail"}


def test_rubric_is_the_in_house_prompt_with_mlflow_variables():
    assert "{{ inputs }}" in RUBRIC_INSTRUCTIONS
    assert "{{ expectations }}" in RUBRIC_INSTRUCTIONS
    assert "{{ outputs }}" in RUBRIC_INSTRUCTIONS
    assert "{question}" not in RUBRIC_INSTRUCTIONS
    # Every line of the rubric itself, unchanged.
    rubric = CORRECTNESS_PROMPT.split("QUESTION:")[0]
    assert RUBRIC_INSTRUCTIONS.startswith(rubric)


def test_model_uri_refuses_another_provider():
    assert mlflow_eval.model_uri("openai", "gpt-4o") == "openai:/gpt-4o"
    with pytest.raises(SystemExit):
        mlflow_eval.model_uri("bedrock", "x")


# --- the replayed trace ----------------------------------------------------------


def doc(source, page, text):
    return SimpleNamespace(page_content=text, metadata={"source": source, "page_label": page})


def test_retriever_output_carries_the_text_the_generator_saw():
    docs = [doc("BERT.pdf", "4", "masked LM"), doc("LoRA.pdf", "10", "r = 1")]
    out = retriever_output(docs)
    assert [c["page_content"] for c in out] == chunk_texts(docs)
    assert out[0]["page_content"].startswith("[BERT.pdf p.4]\n")
    assert out[1]["metadata"] == {"doc_uri": "LoRA.pdf", "page": "10"}


class FakeTracking:
    def __init__(self):
        self.uri = self.experiment = None

    def set_tracking_uri(self, uri):
        self.uri = uri

    def set_experiment(self, name):
        self.experiment = name


def test_local_tracking_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(mlflow_eval, "ROOT", tmp_path)
    fake = FakeTracking()
    mlflow_eval.setup_tracking(fake, "rag-demo-judges")
    assert fake.uri == mlflow_eval.LOCAL_TRACKING_URI
    assert fake.experiment == "rag-demo-judges"


def test_databricks_needs_a_workspace_path(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "databricks")
    # A token already in the env keeps the test away from the CLI and keyring.
    monkeypatch.setenv("DATABRICKS_TOKEN", "test-token")
    with pytest.raises(SystemExit, match="workspace path"):
        mlflow_eval.setup_tracking(FakeTracking(), "rag-demo-judges")
    fake = FakeTracking()
    mlflow_eval.setup_tracking(fake, "/Users/someone/rag-demo-judges")
    assert fake.experiment == "/Users/someone/rag-demo-judges"


# --- reading verdicts back off the traces -----------------------------------------


def feedback(name, value, rationale="why", tokens=(100, 10), error=None):
    meta = {mlflow_eval.INPUT_TOKENS: tokens[0], mlflow_eval.OUTPUT_TOKENS: tokens[1],
            mlflow_eval.MLFLOW_COST: 0.001}
    return SimpleNamespace(name=name, rationale=rationale, metadata=meta,
                           feedback=SimpleNamespace(value=value, error=error))


def fake_trace(qid, config, assessments):
    return SimpleNamespace(info=SimpleNamespace(
        tags={"question_id": qid, "config": config}, assessments=assessments))


def test_collect_reads_verdicts_tokens_and_errors_and_skips_the_rest():
    expectation = SimpleNamespace(name="expected_response", rationale=None, metadata={})
    err = SimpleNamespace(error_message="timed out", error_code="TIMEOUT")
    trace = fake_trace("Q1", "gen-openai", [
        feedback("correctness", "yes"),
        feedback("rubric", None, rationale="", error=err),
        feedback("someone_elses_judge", "yes"),
        expectation,
    ])
    (row,) = collect([trace])
    assert row["values"] == {"correctness": "yes", "rubric": None}
    assert row["errors"] == {"rubric": "timed out"}
    # The unknown judge's tokens are not counted either.
    assert row["tokens"] == {"input": 200, "output": 20}
    assert row["mlflow_usd"] == pytest.approx(0.002)


# --- the report ------------------------------------------------------------------


def fake_scored():
    """Verdicts that mirror the recorded hand grades: yes where pass, no otherwise."""
    rows = []
    for r in parse_judged(JUDGED):
        yes = "yes" if r["hand"] == "pass" else "no"
        rows.append({
            "question_id": r["question_id"], "config": r["config"],
            "values": {"retrieval_groundedness": yes, "correctness": yes,
                       "rubric": r["hand"], "relevance_to_query": "yes",
                       "retrieval_sufficiency": "yes"},
            "rationales": {name: f"{name} reason" for name in JUDGES},
            "errors": {}, "tokens": {"input": 10, "output": 1}, "mlflow_usd": 0.0,
        })
    return rows


def fake_data(rows):
    return {"meta": {"report": "eval_2026-08-12_1203.md", "model_uri": "openai:/gpt-4o",
                     "mlflow_version": "3.18.0", "experiment": "x", "run_id": "r1",
                     "seconds": 10.0, "usd": 1.0, "mlflow_usd": 1.0,
                     "tokens": {"input": 10, "output": 5}},
            "rows": rows}


def test_merge_follows_the_report_order_and_stops_on_an_unknown_answer():
    rows = merge(list(reversed(fake_scored())), parse_judged(JUDGED))
    assert [(r["question_id"], r["config"]) for r in rows][:2] == [
        ("Q1", "gen-openai"), ("Q1", "gen-bedrock")]
    with pytest.raises(SystemExit):
        merge([{"question_id": "Q99", "config": "gen-openai", "values": {}}],
              parse_judged(JUDGED))


def test_render_counts_partials_as_misses_for_binary_judges():
    data = fake_data(fake_scored())
    text = render(data, merge(data["rows"], parse_judged(JUDGED)))
    # Against the recorded grades the rubric mirror agrees 20 / 20. The binary
    # mirror reads every partial as no, which is fail: the two recorded partials
    # (Nova's Q5 and Q6) are misses, by construction.
    assert "| MLflow `rubric` (`make_judge`) | same rubric, MLflow harness | 20 / 20 |" in text
    assert "| MLflow `correctness` | all of the reference supported by answer, yes / no " \
           "| 18 / 20 |" in text
    assert "- `correctness`: " in text and "of" in text
    assert "$0.0500 per answer" in text
    assert "Every judge returned a verdict for every answer." in text


def test_render_lists_a_missing_verdict():
    rows = fake_scored()
    rows[-1]["values"]["correctness"] = None
    rows[-1]["errors"] = {"correctness": "boom"}
    data = fake_data(rows)
    text = render(data, merge(rows, parse_judged(JUDGED)))
    assert "`correctness`: boom" in text


def test_out_stem_takes_the_suffix():
    assert mlflow_eval.out_stem({"report": "eval_x.md"}) == "mlflow_eval_x"
    assert mlflow_eval.out_stem({"report": "eval_x.md", "suffix": "rerun"}) == \
        "mlflow_eval_x_rerun"


# --- stability -------------------------------------------------------------------


def test_flips_lists_every_changed_verdict():
    first = {"rows": fake_scored()}
    second = {"rows": json.loads(json.dumps(fake_scored()))}
    second["rows"][0]["values"]["correctness"] = "no"
    (f,) = flips(first, second)
    assert f == {"question_id": "Q1", "config": "gen-openai", "judge": "correctness",
                 "first": "yes", "second": "no"}
    second["rows"][0]["question_id"] = "Q99"
    with pytest.raises(SystemExit):
        flips(first, second)


# --- the figures docs/13 quotes, from the saved runs ------------------------------


@pytest.mark.parametrize(
    "stem, expected",
    [
        # corrected hand grade: groundedness, correctness, rubric; rubric vs in-house
        ("eval_2026-08-12_1203", (13, 14, 16, 20)),
        ("eval_2026-08-12_1251", (14, 14, 16, 19)),
        ("eval_2026-08-12_1203_rerun", (15, 16, 16, 20)),
        ("eval_2026-08-12_1251_rerun", (14, 17, 17, 18)),
        ("eval_2026-08-12_1203_databricks", (14, 14, 16, 20)),
        ("eval_2026-08-12_1251_databricks", (14, 13, 17, 18)),
    ],
)
def test_saved_runs_give_the_quoted_figures(stem, expected):
    path = RESULTS_DIR / f"mlflow_{stem}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = merge(data["rows"], parse_judged(mlflow_eval.judged_path_for(data["meta"]["report"])))
    fixed = corrected(rows, f"judged_{Path(data['meta']['report']).stem}.md")
    got = tuple(agreement(fixed, f"{n}_grade")["agree"] for n in mlflow_eval.COMPARED)
    same = agreement(rows, "rubric_grade", against="judge_correctness")["agree"]
    assert (*got, same) == expected


@pytest.mark.parametrize("stem, changed", [("eval_2026-08-12_1203", 5),
                                           ("eval_2026-08-12_1251", 6)])
def test_saved_reruns_give_the_quoted_number_of_changed_verdicts(stem, changed):
    first, second = (json.loads((RESULTS_DIR / f"mlflow_{s}.json").read_text(encoding="utf-8"))
                     for s in (stem, f"{stem}_rerun"))
    assert len(flips(first, second)) == changed


# --- Databricks: one token per run -----------------------------------------------


class FakeConfig:
    host = "https://dbc-example.cloud.databricks.com"
    auth_type = "databricks-cli"

    def __init__(self, header="Bearer tok-123"):
        self.header, self.calls = header, 0

    def authenticate(self):
        self.calls += 1
        return {"Authorization": self.header}


def test_pin_databricks_token_puts_host_and_token_in_the_env_and_drops_the_profile():
    env = {"DATABRICKS_CONFIG_PROFILE": "someone"}
    cfg = FakeConfig()
    assert mlflow_eval.pin_databricks_token(env, cfg) is True
    assert env == {"DATABRICKS_HOST": FakeConfig.host, "DATABRICKS_TOKEN": "tok-123"}
    assert cfg.calls == 1


def test_pin_databricks_token_leaves_an_existing_token_alone():
    env = {"DATABRICKS_TOKEN": "mine"}
    cfg = FakeConfig()
    assert mlflow_eval.pin_databricks_token(env, cfg) is False
    assert env == {"DATABRICKS_TOKEN": "mine"} and cfg.calls == 0


def test_pin_databricks_token_refuses_a_non_bearer_auth():
    with pytest.raises(SystemExit, match="no bearer token"):
        mlflow_eval.pin_databricks_token({}, FakeConfig(header="Basic xyz"))


def test_missing_verdicts_ignores_errors_but_lists_silent_gaps():
    rows = fake_scored()[:1]
    rows[0]["values"]["rubric"] = None
    rows[0]["values"]["correctness"] = None
    rows[0]["errors"] = {"correctness": "timed out"}
    assert mlflow_eval.missing_verdicts(rows) == [("Q1", "gen-openai", "rubric")]


@pytest.mark.parametrize("report", ["1203", "1251"])
def test_the_committed_databricks_runs_are_complete(report):
    path = RESULTS_DIR / f"mlflow_eval_2026-08-12_{report}_databricks.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["meta"]["tracking"] == "databricks"
    assert data["meta"]["missing_verdicts"] == 0
    assert mlflow_eval.missing_verdicts(data["rows"]) == []
    # The workspace path keeps the account's e-mail out of committed files.
    assert data["meta"]["experiment"].startswith("/Shared/")
