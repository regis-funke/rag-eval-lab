"""MLflow's LLM judges on the saved, hand-graded answers, next to the in-house judges.

    python src/mlflow_eval.py evals/results/eval_2026-08-12_1203.md
    python src/mlflow_eval.py --render evals/results/mlflow_eval_2026-08-12_1203.json

The first form logs one trace per answer to an MLflow experiment, runs
`mlflow.genai.evaluate` over those traces (needs OPENAI_API_KEY and the cached
store in eval_stores/), writes `mlflow_<name>.json` with every verdict and its
rationale, then `mlflow_<name>.md`, and logs the agreement figures and the
report to the evaluation run. The second re-renders the markdown from the JSON
without calling anything.

**Where the runs go.** `MLFLOW_TRACKING_URI` decides. Unset, it is a local
SQLite file under `mlruns/` (gitignored; `mlflow ui --backend-store-uri
sqlite:///mlruns/mlflow.db` to browse it). Set to `databricks`, with a profile
from `databricks auth login`, the traces, verdicts and run land in that
workspace. The experiment name comes from `--experiment` or
`MLFLOW_EXPERIMENT_NAME`; on Databricks it has to be a workspace path such as
`/Users/<you>/rag-demo-judges`. The judge model is named explicitly, so where
the runs are stored never changes who grades them.

**One token per run on Databricks.** With a CLI profile, MLflow asks the CLI
for a token on every write, and the CLI reads it from the OS keyring. On the
first Databricks runs that read failed now and then; MLflow logged a warning
and dropped every verdict of that answer still to be written, so 6 and 3
verdicts were missing from runs that otherwise completed. `pin_databricks_token`
resolves the token once, before the run, and hands it to MLflow through this
process's environment only: nothing is written to disk, and the OAuth token
expires within the hour. A verdict missing after the run is still reported,
loudly, rather than counted as a disagreement in silence.

**Same answers, replayed as traces.** MLflow's retrieval judges read the
context from a RETRIEVER span in a trace. Each answer gets a trace built from
the report: the question as input, the chunks `judge.rebuild_docs` recovers
(which stops if retrieval no longer reproduces the recorded sources) as the
retriever's output, the saved answer as output. Nothing is regenerated, so the
hand grades still describe what is being scored. The chunk text carries the
same `[source p.N]` prefix the generator, the in-house judges and Ragas saw.

**Same model.** Every judge runs on the in-house judges' model (`JUDGE_MODEL`,
default gpt-4o) at temperature 0, named explicitly. Left to itself MLflow picks
`openai:/gpt-4.1-mini` locally and a Databricks-hosted model on Databricks,
which would make the comparison one of models.

**Which judge is compared with what, decided before running (7 Dec 2026):**

| judge | compared with | why |
|---|---|---|
| `retrieval_groundedness` | hand grade, in-house groundedness judge | built-in: is every statement in the answer supported by the retrieved context |
| `correctness` | hand grade, in-house correctness judge | built-in, `expected_response` = the reference: is every statement of the reference supported by the answer. The question Ragas' `factual_recall` asks, answered yes or no |
| `rubric` | hand grade, in-house correctness judge | `make_judge` with the in-house correctness prompt verbatim and pass / partial / fail enforced. Same rubric, same model, MLflow's harness: what is left of any difference is the harness |
| `relevance_to_query` | nothing | no hand grade measures it; reported, not compared |
| `retrieval_sufficiency` | nothing | grades retrieval against the reference, not the answer; reported, not compared |

**Yes and no become grades by a rule fixed before running:** yes is pass, no
is fail. The two built-in judges cannot say *partial*, so every answer the hand
graded partial is a disagreement for them by construction; the report counts
how many of their misses are those. Reading *no* as partial instead would be a
line drawn after the fact. A second view, labelled secondary, collapses every
grader and the hand grade to pass versus below pass, the one question a binary
judge can answer, and puts the in-house judges on that footing too.

Q9 and Q10 expect a refusal. No judge is told so except `rubric`, whose prompt
(the in-house one) says so; the built-ins see the reference as written, as
Ragas did.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from agreement import (  # noqa: E402
    GRADES,
    NO_SCORE,
    agreement,
    confusion,
    corrected,
    parse_judged,
    pass_or_below,
    rate,
)
from evaluate import RESULTS_DIR, STORE_CACHE  # noqa: E402
from evaluate_multi import cost_of  # noqa: E402
from judge import (  # noqa: E402
    CORRECTNESS_PROMPT,
    JUDGE_MODEL,
    JUDGE_PROVIDER,
    _question_text,
    parse_expected,
    parse_report,
    rebuild_docs,
)
from ragas_eval import chunk_texts  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LOCAL_TRACKING_URI = f"sqlite:///{ROOT / 'mlruns' / 'mlflow.db'}"
DEFAULT_EXPERIMENT = "rag-demo-judges"
INFERENCE = {"temperature": 0}

BINARY = ("retrieval_groundedness", "correctness")  # yes / no judges
COMPARED = {  # judge -> in-house judge it is set beside
    "retrieval_groundedness": "judge_groundedness",
    "correctness": "judge_correctness",
    "rubric": "judge_correctness",
}
DESCRIPTIVE = ("relevance_to_query", "retrieval_sufficiency")
JUDGES = (*COMPARED, *DESCRIPTIVE)

# The in-house correctness prompt with MLflow's template variables in place of
# its own. The rubric text is not copied, so the two cannot drift apart.
RUBRIC_INSTRUCTIONS = CORRECTNESS_PROMPT.format(
    question="{{ inputs }}", expected="{{ expectations }}", answer="{{ outputs }}"
)

# Feedback metadata keys MLflow's judges write (mlflow 3.18).
INPUT_TOKENS = "mlflow.assessment.judgeInputTokens"
OUTPUT_TOKENS = "mlflow.assessment.judgeOutputTokens"
MLFLOW_COST = "mlflow.assessment.judgeCost"


def grade_from_value(judge, value):
    """A judge's verdict on the hand-grade scale, by the rule fixed before running."""
    if judge in BINARY:
        return {"yes": "pass", "no": "fail"}.get(value, NO_SCORE)
    if judge == "rubric":
        return value if value in GRADES else NO_SCORE
    return NO_SCORE  # descriptive judges have nothing to agree with


# --------------------------------------------------------------------------- scoring


def model_uri(provider=JUDGE_PROVIDER, model=JUDGE_MODEL):
    if provider != "openai":
        raise SystemExit(
            f"JUDGE_PROVIDER={provider}: this comparison runs on OpenAI, like docs/10 and "
            "docs/15. MLflow can call other providers, but then it compares models."
        )
    return f"openai:/{model}"


def build_judges(uri):
    from typing import Literal

    from mlflow.genai.judges import make_judge
    from mlflow.genai.scorers import (
        Correctness,
        RelevanceToQuery,
        RetrievalGroundedness,
        RetrievalSufficiency,
    )

    return [
        RetrievalGroundedness(model=uri, inference_params=INFERENCE),
        Correctness(model=uri, inference_params=INFERENCE),
        make_judge(
            name="rubric",
            instructions=RUBRIC_INSTRUCTIONS,
            model=uri,
            feedback_value_type=Literal["pass", "partial", "fail"],
            inference_params=INFERENCE,
        ),
        RelevanceToQuery(model=uri, inference_params=INFERENCE),
        RetrievalSufficiency(model=uri, inference_params=INFERENCE),
    ]


def retriever_output(docs):
    """The chunks as a RETRIEVER span returns them: text MLflow reads, plus where from."""
    return [
        {"page_content": text,
         "metadata": {"doc_uri": d.metadata["source"], "page": d.metadata["page_label"]}}
        for d, text in zip(docs, chunk_texts(docs), strict=True)
    ]


def replay_trace(mlflow, question, answer, docs, tags):
    """One trace that records what the original run did, without running it again."""
    from mlflow.entities import SpanType

    with mlflow.start_span(name="rag", span_type=SpanType.CHAIN) as root:
        root.set_inputs({"question": question})
        mlflow.update_current_trace(tags=tags)
        with mlflow.start_span(name="retrieve", span_type=SpanType.RETRIEVER) as span:
            span.set_inputs({"query": question})
            span.set_outputs(retriever_output(docs))
        root.set_outputs(answer)
    return root.trace_id


def build_dataset(mlflow, report, limit=0):
    """One evaluation row per answer: its replayed trace and the reference."""
    configs, items, _ = parse_report(report)
    expected = parse_expected()
    if limit:
        items = items[:limit]
    ids = []
    for item in items:
        qid, name = item["question_id"], item["config"]
        question = _question_text(report, qid)
        docs = rebuild_docs(question, configs[name], item["sources"])
        tags = {"question_id": qid, "config": name, "report": Path(report).name}
        ids.append((replay_trace(mlflow, question, item["answer"], docs, tags), qid))
    mlflow.flush_trace_async_logging()
    return [
        {"trace": mlflow.get_trace(trace_id),
         "expectations": {"expected_response": expected[qid]}}
        for trace_id, qid in ids
    ]


def collect(traces):
    """One row per answer from the evaluated traces: verdict, rationale, error, tokens.

    Reads only what the judges wrote; the expectation logged with each trace and
    any feedback from another judge are skipped.
    """
    rows = []
    for t in traces:
        tags = t.info.tags
        row = {"question_id": tags["question_id"], "config": tags["config"],
               "values": {}, "rationales": {}, "errors": {},
               "tokens": {"input": 0, "output": 0}, "mlflow_usd": 0.0}
        for a in t.info.assessments:
            if a.name not in JUDGES or not hasattr(a, "feedback") or a.feedback is None:
                continue
            fb = a.feedback
            row["values"][a.name] = fb.value
            row["rationales"][a.name] = a.rationale or ""
            if fb.error is not None:
                row["errors"][a.name] = fb.error.error_message or fb.error.error_code
            meta = a.metadata or {}
            row["tokens"]["input"] += int(meta.get(INPUT_TOKENS, 0) or 0)
            row["tokens"]["output"] += int(meta.get(OUTPUT_TOKENS, 0) or 0)
            row["mlflow_usd"] += float(meta.get(MLFLOW_COST, 0) or 0)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- report


def merge(scored, judged):
    """One row per answer: hand grade, in-house verdicts, MLflow verdicts and grades."""
    by_key = {(r["question_id"], r["config"]): r for r in judged}
    order = {key: i for i, key in enumerate(by_key)}  # the report's own order
    rows = []
    for s in sorted(scored, key=lambda s: order.get((s["question_id"], s["config"]), -1)):
        base = by_key.get((s["question_id"], s["config"]))
        if base is None:
            raise SystemExit(f"No judged verdict for {s['question_id']} {s['config']}.")
        row = {**base, "errors": s.get("errors", {}), "rationales": s.get("rationales", {})}
        for name in JUDGES:
            value = s["values"].get(name)
            row[name] = value
            row[f"{name}_grade"] = grade_from_value(name, value)
        rows.append(row)
    return rows


def binary_rows(rows, keys):
    """The rows with the hand grade and every listed grader on pass / below pass."""
    return [{**r, **{k: pass_or_below(r.get(k)) for k in ("hand", *keys)}} for r in rows]


GRADERS = [  # label, row key, what it measures
    ("in-house groundedness judge", "judge_groundedness", "claims supported by context"),
    ("MLflow `retrieval_groundedness`", "retrieval_groundedness_grade",
     "all of the answer supported by context, yes / no"),
    ("in-house correctness judge", "judge_correctness", "rubric, answer vs reference"),
    ("MLflow `correctness`", "correctness_grade",
     "all of the reference supported by answer, yes / no"),
    ("MLflow `rubric` (`make_judge`)", "rubric_grade", "same rubric, MLflow harness"),
]


def _one_line(text, limit=400):
    text = " ".join(str(text).split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def render(data, rows):
    m = data["meta"]
    judged_name = f"judged_{Path(m['report']).stem}.md"
    fixed = corrected(rows, judged_name)
    lines = [
        f"# MLflow judges: {m['report']}",
        "",
        f"MLflow {m['mlflow_version']} `mlflow.genai.evaluate` on `{m['model_uri']}`, "
        "temperature 0 - the in-house judges' model. One replayed trace per answer, "
        "context rebuilt from the cached store and checked against the sources the "
        "report recorded. Yes is pass and no is fail, fixed before running; no score "
        "counts as a disagreement. Hand grades are shown as recorded and as corrected "
        "(`agreement.HAND_CORRECTIONS`, docs/15).",
        "",
        f"Experiment `{m['experiment']}`, evaluation run `{m['run_id']}`.",
        "",
        "## Agreement with the hand grades",
        "",
        "| grader | measures | as recorded | corrected |",
        "|---|---|---|---|",
    ]
    for label, key, what in GRADERS:
        lines.append(f"| {label} | {what} | {rate(agreement(rows, key))} "
                     f"| {rate(agreement(fixed, key))} |")

    lines += ["", "Of the binary judges' misses against the corrected grades, those on "
              "answers graded *partial*, which a yes / no judge cannot match:", ""]
    for name in BINARY:
        misses = agreement(fixed, f"{name}_grade")["misses"]
        on_partial = sum(1 for x in misses if x["hand"] == "partial")
        lines.append(f"- `{name}`: {on_partial} of {len(misses)}")

    keys = [key for _, key, _ in GRADERS]
    flat = binary_rows(fixed, keys)
    lines += ["", "## Pass or below pass (secondary)", "",
              "Every grader and the corrected hand grade collapsed to pass versus "
              "below pass: the one question a binary judge can answer.", "",
              "| grader | agrees with hand |", "|---|---|"]
    for label, key, _ in GRADERS:
        lines.append(f"| {label} | {rate(agreement(flat, key))} |")

    lines += ["", "## MLflow against the in-house judges", "", "| pair | agree |",
              "|---|---|"]
    for name, judge_key in COMPARED.items():
        lines.append(f"| `{name}` vs {judge_key} "
                     f"| {rate(agreement(rows, f'{name}_grade', against=judge_key))} |")
    flat_pairs = binary_rows(rows, [*(f"{n}_grade" for n in COMPARED), *COMPARED.values()])
    for name in BINARY:
        judge_key = COMPARED[name]
        lines.append(f"| `{name}` vs {judge_key}, pass or below "
                     f"| {rate(agreement(flat_pairs, f'{name}_grade', against=judge_key))} |")

    lines += ["", "## Every answer", "",
              "Hand grade corrected; * marks a correction.", "",
              "| Q | config | hand | judge G | retrieval groundedness | judge C | correctness "
              "| rubric | relevance | sufficiency |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r, f in zip(rows, fixed, strict=True):
        hand = f["hand"] or "-"
        if f["hand"] != r["hand"]:
            hand += "*"
        lines.append(
            f"| {r['question_id']} | {r['config']} | {hand} | {r['judge_groundedness']} "
            f"| {r['retrieval_groundedness'] or '–'} | {r['judge_correctness']} "
            f"| {r['correctness'] or '–'} | {r['rubric'] or '–'} "
            f"| {r['relevance_to_query'] or '–'} | {r['retrieval_sufficiency'] or '–'} |"
        )

    lines += ["", "## Disagreements with the corrected hand grade", "",
              "With the judge's own rationale, as MLflow recorded it.", ""]
    for label, key, _ in GRADERS:
        name = key.removesuffix("_grade")
        if name not in COMPARED:
            continue  # the in-house judges' reasons are in docs/10
        a = agreement(fixed, key)
        lines.append(f"**{label}** - {a['total'] - a['agree']}")
        if a["misses"]:
            lines.append("")
        by_key = {(r["question_id"], r["config"]): r for r in fixed}
        for miss in a["misses"]:
            r = by_key[(miss["question_id"], miss["config"])]
            why = r["rationales"].get(name) or r["errors"].get(name) or ""
            lines.append(f"- {miss['question_id']} {miss['config']}: hand {miss['hand']}, "
                         f"judge {r[name] or NO_SCORE}. {_one_line(why)}")
        lines.append("")

    lines += ["## Confusion (corrected hand → grader)", ""]
    for name in COMPARED:
        c = confusion(fixed, f"{name}_grade")
        cells = ", ".join(f"{h} → {g}: {n}" for (h, g), n in sorted(c.items()))
        lines.append(f"- `{name}`: {cells}")
    lines.append("")

    lines += ["## Not compared: no hand grade measures these", "",
              "| config | relevance to query, yes | retrieval sufficiency, yes |",
              "|---|---|---|"]
    for config in dict.fromkeys(r["config"] for r in rows):
        sub = [r for r in rows if r["config"] == config]
        rel = sum(r["relevance_to_query"] == "yes" for r in sub)
        suf = sum(r["retrieval_sufficiency"] == "yes" for r in sub)
        lines.append(f"| {config} | {rel} / {len(sub)} | {suf} / {len(sub)} |")

    errors = [(r["question_id"], r["config"], k, v)
              for r in rows for k, v in r["errors"].items()]
    no_value = [(r["question_id"], r["config"], k) for r in rows for k in JUDGES
                if r[k] is None and k not in r["errors"]]
    lines += ["", "## No score", ""]
    if not errors and not no_value:
        lines.append("Every judge returned a verdict for every answer.")
    for qid, config, judge, err in errors:
        lines.append(f"- {qid} {config} `{judge}`: {_one_line(err, 200)}")
    for qid, config, judge in no_value:
        lines.append(f"- {qid} {config} `{judge}`: no verdict, no error recorded")

    n = len(rows)
    lines += ["", "## Cost", "",
              f"{n} answers × {len(JUDGES)} judges, {m['seconds']:.0f} s wall clock. "
              f"${m['usd']:.2f} in all, ${m['usd'] / n:.4f} per answer "
              f"({m['tokens']['input']:,} input, {m['tokens']['output']:,} output tokens), "
              "priced with `evaluate_multi.PRICES`. MLflow's own estimate from its price "
              f"table: ${m['mlflow_usd']:.2f}.",
              ""]
    return "\n".join(lines)


def judged_path_for(report):
    return Path(RESULTS_DIR) / f"judged_{Path(report).stem}.md"


def out_stem(meta):
    """mlflow_<report>, or mlflow_<report>_<suffix> for a repeat run."""
    stem = f"mlflow_{Path(meta['report']).stem}"
    return f"{stem}_{meta['suffix']}" if meta.get("suffix") else stem


def write(data, out_dir=RESULTS_DIR):
    rows = merge(data["rows"], parse_judged(judged_path_for(data["meta"]["report"])))
    out = Path(out_dir) / f"{out_stem(data['meta'])}.md"
    out.write_text(render(data, rows), encoding="utf-8")
    return out, rows


# --------------------------------------------------------------------------- stability
#
# Temperature 0 does not make gpt-4o deterministic. Two runs of the same judges
# on the same traces show how much of a disagreement is the judge's view of the
# answer and how much is noise.


def flips(first, second):
    """Every verdict that differs between two runs over the same answers."""
    before = {(r["question_id"], r["config"]): r["values"] for r in first["rows"]}
    out = []
    for r in second["rows"]:
        key = (r["question_id"], r["config"])
        if key not in before:
            raise SystemExit(f"{key} is in one run and not the other.")
        for judge in JUDGES:
            a, b = before[key].get(judge), r["values"].get(judge)
            if a != b:
                out.append({"question_id": key[0], "config": key[1], "judge": judge,
                            "first": a, "second": b})
    return out


def render_stability(first, second):
    changed = flips(first, second)
    n = len(second["rows"])
    lines = [
        f"# MLflow judges, run twice: {first['meta']['report']}",
        "",
        f"Runs `{first['meta']['run_id']}` and `{second['meta']['run_id']}`: same traces, "
        f"same judges, `{first['meta']['model_uri']}` at temperature 0.",
        "",
        "| judge | verdicts | changed |",
        "|---|---|---|",
    ]
    for judge in JUDGES:
        k = sum(1 for f in changed if f["judge"] == judge)
        lines.append(f"| `{judge}` | {n} | {k} |")
    lines += ["", "| Q | config | judge | first | second |", "|---|---|---|---|---|"]
    for f in changed:
        lines.append(f"| {f['question_id']} | {f['config']} | `{f['judge']}` "
                     f"| {f['first']} | {f['second']} |")
    if not changed:
        lines.append("| – | – | – | – | – |")
    return "\n".join(lines) + "\n"


def summary_metrics(rows, report_name):
    """The agreement counts as run metrics, so the experiment can be compared in the UI."""
    fixed = corrected(rows, f"judged_{Path(report_name).stem}.md")
    out = {}
    for name in COMPARED:
        out[f"agree_hand_{name}"] = agreement(fixed, f"{name}_grade")["agree"]
        out[f"agree_inhouse_{name}"] = agreement(
            rows, f"{name}_grade", against=COMPARED[name])["agree"]
    out["answers"] = len(rows)
    return out


# --------------------------------------------------------------------------- main


def pin_databricks_token(environ=None, config=None):
    """Resolve the workspace token once and hand it to MLflow via this process's env.

    See "One token per run" above. A token already in the environment is left
    alone. The profile variable is dropped because the SDK refuses a profile and
    a token together.
    """
    environ = os.environ if environ is None else environ
    if environ.get("DATABRICKS_TOKEN"):
        return False
    if config is None:
        from databricks.sdk.core import Config

        config = Config()
    auth = config.authenticate().get("Authorization", "")
    if not auth.startswith("Bearer "):
        raise SystemExit(f"Databricks auth type {config.auth_type!r} gave no bearer token.")
    environ["DATABRICKS_HOST"] = config.host
    environ["DATABRICKS_TOKEN"] = auth.removeprefix("Bearer ")
    environ.pop("DATABRICKS_CONFIG_PROFILE", None)
    return True


def setup_tracking(mlflow, experiment):
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        (ROOT / "mlruns").mkdir(exist_ok=True)
        uri = LOCAL_TRACKING_URI
    if uri.startswith("databricks"):
        if not experiment.startswith("/"):
            raise SystemExit(
                f"Experiment {experiment!r}: on Databricks the name is a workspace path, "
                "e.g. --experiment /Users/<you>/rag-demo-judges."
            )
        pin_databricks_token()
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    return uri


def missing_verdicts(scored):
    """(question, config, judge) for every verdict the store does not hold."""
    return [(r["question_id"], r["config"], j) for r in scored for j in JUDGES
            if r["values"].get(j) is None and j not in r["errors"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", help="eval report (.md) to judge, or mlflow JSON with --render")
    parser.add_argument("--render", action="store_true", help="re-render from saved JSON")
    parser.add_argument("--limit", type=int, default=0, help="judge only the first N answers")
    parser.add_argument("--suffix", default="",
                        help="write mlflow_<report>_<suffix>.*, for a repeat run")
    parser.add_argument("--stability", metavar="SECOND_JSON",
                        help="with a first-run JSON as report: which verdicts changed")
    parser.add_argument("--experiment",
                        default=os.environ.get("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT))
    args = parser.parse_args()

    if args.stability:
        first, second = (json.loads(Path(p).read_text(encoding="utf-8"))
                         for p in (args.report, args.stability))
        out = Path(RESULTS_DIR) / f"mlflow_stability_{Path(first['meta']['report']).stem}.md"
        out.write_text(render_stability(first, second), encoding="utf-8")
        print(f"{len(flips(first, second))} verdicts changed · {out}")
        return

    if args.render:
        data = json.loads(Path(args.report).read_text(encoding="utf-8"))
        out, _ = write(data)
        print(f"Report: {out}")
        return

    if not STORE_CACHE.exists():
        raise SystemExit(f"No cached stores at {STORE_CACHE}; the context cannot be rebuilt.")
    judged = judged_path_for(args.report)
    if not judged.exists():
        raise SystemExit(f"{judged} missing: run src/judge.py on the report first.")

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import logging

    import mlflow

    # One INFO line per embedding request would bury MLflow's own progress.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    uri = model_uri()
    tracking = setup_tracking(mlflow, args.experiment)
    started = time.perf_counter()
    dataset = build_dataset(mlflow, args.report, args.limit)
    result = mlflow.genai.evaluate(data=dataset, scorers=build_judges(uri))
    traces = mlflow.search_traces(run_id=result.run_id, return_type="list")
    scored = collect(traces)
    seconds = time.perf_counter() - started
    missing = missing_verdicts(scored)
    if missing:
        print(f"WARNING: {len(missing)} verdicts missing from the store, with no error "
              f"recorded: {missing}. MLflow drops what it fails to write; check its "
              "warnings above before using this run.", file=sys.stderr)

    tokens = {k: sum(r["tokens"][k] for r in scored) for k in ("input", "output")}
    usd, _ = cost_of({JUDGE_MODEL: {"input_tokens": tokens["input"],
                                    "output_tokens": tokens["output"]}})
    data = {
        "meta": {
            "report": Path(args.report).name,
            "model_uri": uri,
            "mlflow_version": mlflow.__version__,
            "tracking": "databricks" if tracking.startswith("databricks") else "local",
            "experiment": args.experiment,
            "run_id": result.run_id,
            "suffix": args.suffix,
            "run_at": datetime.now().isoformat(timespec="seconds"),
            "seconds": seconds,
            "tokens": tokens,
            "usd": usd,
            "mlflow_usd": sum(r["mlflow_usd"] for r in scored),
            "missing_verdicts": len(missing),
        },
        "rows": scored,
    }
    raw = Path(RESULTS_DIR) / f"{out_stem(data['meta'])}.json"
    raw.write_text(json.dumps(data, indent=2), encoding="utf-8")
    out, rows = write(data)

    with mlflow.start_run(run_id=result.run_id):
        mlflow.log_metrics(summary_metrics(rows, args.report))
        mlflow.log_artifact(str(out))
        mlflow.log_artifact(str(raw))

    fixed = corrected(rows, judged.name)
    for name in COMPARED:
        print(f"{name}: agrees with corrected hand {rate(agreement(fixed, f'{name}_grade'))}")
    print(f"${usd:.2f} · {seconds:.0f} s · {raw} · {out}")


if __name__ == "__main__":
    main()
