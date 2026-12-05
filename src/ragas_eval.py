"""Ragas on the saved, hand-graded answers, next to the two in-house judges.

    python src/ragas_eval.py evals/results/eval_2026-08-12_1203.md
    python src/ragas_eval.py --render evals/results/ragas_eval_2026-08-12_1203.json

The first form scores every answer in the report (needs OPENAI_API_KEY and the
cached store in eval_stores/) and writes `ragas_<name>.json` with the raw
scores, then `ragas_<name>.md`. The second re-renders the markdown from the
JSON without calling anything, so the analysis can change without paying for
the scores again.

**Same answers, different grader.** The report is the artefact that was graded
by hand and by the judges in docs/10. Ragas scores exactly those answers, with
the context rebuilt by `judge.rebuild_docs`, which stops if retrieval no longer
reproduces the sources the report recorded. Nothing is regenerated, so the hand
grades still describe what is being scored.

**Same model.** Ragas runs on the in-house judges' model (`JUDGE_MODEL`, default
gpt-4o) at temperature 0. Comparing Ragas on one model against the judges on
another would compare models, not methods.

**Which metric is compared with what, decided before running (5 Dec 2026):**

| metric | compared with | why |
|---|---|---|
| `faithfulness` | hand grade, in-house groundedness judge | both: share of the answer's claims the context supports |
| `factual_recall` | hand grade, in-house correctness judge | `FactualCorrectness(mode="recall")`: share of the reference's claims the answer carries. The rubric's *partial* is "omits part of the expected answer", and it does not reward extra material, which is what precision would punish |
| `factual_f1` | hand grade, secondary | Ragas' default mode, scored to show what the default does on this rubric |
| `answer_relevancy` | nothing | no hand grade measures it; reported, not compared |
| `context_precision` | nothing | grades retrieval, not the answer; reported, not compared |

Scores become grades by the rule in `agreement.grade_from_score`, fixed before
any score was seen.
"""

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from agreement import (  # noqa: E402
    NO_SCORE,
    PASS_AT,
    agreement,
    confusion,
    grade_from_score,
    parse_judged,
    rate,
    sensitivity,
)
from evaluate import RESULTS_DIR, STORE_CACHE  # noqa: E402
from evaluate_multi import cost_of  # noqa: E402
from judge import (  # noqa: E402
    JUDGE_MODEL,
    _question_text,
    parse_expected,
    parse_report,
    rebuild_docs,
)

EMBEDDING_MODEL = "text-embedding-3-large"  # the corpus store's own embedding
EMBEDDING_PRICE = 0.13  # USD per million tokens, OpenAI list price
COMPARED = {  # metric -> in-house judge it is set beside
    "faithfulness": "judge_groundedness",
    "factual_recall": "judge_correctness",
    "factual_f1": None,
}
DESCRIPTIVE = ("answer_relevancy", "context_precision")
METRICS = (*COMPARED, *DESCRIPTIVE)
REQUEST_TIMEOUT = 60  # seconds per OpenAI request
METRIC_TIMEOUT = 300  # seconds per metric on one answer, retries included
# Ragas caps judge output at 1024 tokens by default. The scored runs kept that
# default, as decided before running; it cut off the NLI verdicts on Nova's Q5,
# the one answer docs/10 says both in-house judges miss. --explain reruns with
# the limit Ragas' own docstring recommends, and says so in its output.
EXPLAIN_MAX_TOKENS = 4096


# --------------------------------------------------------------------------- scoring


def build_metrics(model=JUDGE_MODEL, max_tokens=None):
    """The five Ragas metrics on one OpenAI client whose usage is counted.

    `max_tokens=None` keeps Ragas' own default (1024), which is what the scored
    runs used. `--explain` raises it: see EXPLAIN_MAX_TOKENS.
    """
    import httpx
    from openai import AsyncOpenAI
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecisionWithReference,
        FactualCorrectness,
        Faithfulness,
    )

    usage = UsageCounter()
    # The SDK's default is 600 s per request: one stalled connection held a
    # twenty-answer run for forty minutes. 60 s with retries fails fast instead.
    client = AsyncOpenAI(
        timeout=REQUEST_TIMEOUT,
        max_retries=3,
        http_client=httpx.AsyncClient(event_hooks={"response": [usage.hook]}),
    )
    extra = {"max_tokens": max_tokens} if max_tokens else {}
    llm = llm_factory(model, client=client, temperature=0, **extra)
    embeddings = OpenAIEmbeddings(client=client, model=EMBEDDING_MODEL)
    metrics = {
        "faithfulness": Faithfulness(llm=llm),
        "factual_recall": FactualCorrectness(llm=llm, mode="recall"),
        "factual_f1": FactualCorrectness(llm=llm, mode="f1"),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecisionWithReference(llm=llm),
    }
    return metrics, usage


class UsageCounter:
    """Token counts per model, read off every OpenAI response.

    Counted at the HTTP layer because Ragas drives the client through Instructor,
    which does not hand usage back. Same shape as LangChain's usage metadata, so
    `evaluate_multi.cost_of` prices it.
    """

    def __init__(self):
        self.chat = {}
        self.embedding_tokens = 0

    async def hook(self, response):
        if response.status_code != 200 or "json" not in response.headers.get(
            "content-type", ""
        ):
            return
        await response.aread()
        self.add(response.json())

    def add(self, body):
        u = body.get("usage") or {}
        if body.get("object") == "list":  # embeddings
            self.embedding_tokens += u.get("prompt_tokens", 0)
            return
        model = body.get("model")
        if not model or not u:
            return
        m = self.chat.setdefault(
            model, {"input_tokens": 0, "output_tokens": 0,
                    "input_token_details": {"cache_read": 0}}
        )
        m["input_tokens"] += u.get("prompt_tokens", 0)
        m["output_tokens"] += u.get("completion_tokens", 0)
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        m["input_token_details"]["cache_read"] += cached or 0

    def usd(self):
        chat, _ = cost_of(self.chat) if self.chat else (0.0, {})
        return chat + self.embedding_tokens * EMBEDDING_PRICE / 1e6


async def score_answer(metrics, question, answer, contexts, reference, timeout=METRIC_TIMEOUT):
    """Every metric on one answer. A metric that raises or times out scores NaN,
    with the error kept, so one stuck call cannot hold up the run."""
    calls = {
        "faithfulness": lambda m: m.ascore(
            user_input=question, response=answer, retrieved_contexts=contexts),
        "factual_recall": lambda m: m.ascore(response=answer, reference=reference),
        "factual_f1": lambda m: m.ascore(response=answer, reference=reference),
        "answer_relevancy": lambda m: m.ascore(user_input=question, response=answer),
        "context_precision": lambda m: m.ascore(
            user_input=question, reference=reference, retrieved_contexts=contexts),
    }
    names = [n for n in calls if n in metrics]
    results = await asyncio.gather(
        *(asyncio.wait_for(calls[n](metrics[n]), timeout) for n in names),
        return_exceptions=True,
    )
    scores, errors = {}, {}
    for name, res in zip(names, results, strict=True):
        if isinstance(res, Exception):
            scores[name], errors[name] = float("nan"), f"{type(res).__name__}: {res}"
        else:
            scores[name] = float(res.value) if res.value is not None else float("nan")
    return scores, errors


def chunk_texts(docs):
    """Each chunk as the generator saw it: prefixed with its source and page."""
    return [
        f"[{d.metadata['source']} p.{d.metadata['page_label']}]\n{d.page_content}"
        for d in docs
    ]


async def score_report(report, metrics, concurrency=4, limit=0):
    configs, items, _ = parse_report(report)
    expected = parse_expected()
    if limit:
        items = items[:limit]
    gate = asyncio.Semaphore(concurrency)

    async def one(item):
        qid, name = item["question_id"], item["config"]
        question = _question_text(report, qid)
        docs = rebuild_docs(question, configs[name], item["sources"])
        async with gate:
            started = time.perf_counter()
            scores, errors = await score_answer(
                metrics, question, item["answer"], chunk_texts(docs), expected[qid]
            )
        print(f"  {qid} {name}: " + " ".join(f"{k}={v:.2f}" for k, v in scores.items()))
        return {"question_id": qid, "config": name, "scores": scores,
                "errors": errors, "seconds": time.perf_counter() - started}

    return await asyncio.gather(*(one(i) for i in items))


# --------------------------------------------------------------------------- explain
#
# A score says that Ragas disagrees; the claim lists say why. These call the two
# compared metrics' own steps (pinned Ragas 0.4.4), so the statements shown are
# the ones the metric scores. The model is re-run, so a recomputed score can
# differ from the stored one; both are printed side by side.


def _verdicts(nli):
    return [
        {"statement": s.statement, "verdict": bool(s.verdict), "reason": s.reason}
        for s in (nli.statements if nli else [])
    ]


async def explain_answer(metrics, question, answer, contexts, reference):
    """Faithfulness: answer statements vs context. Recall: reference claims vs answer."""
    faith, recall = metrics["faithfulness"], metrics["factual_recall"]
    statements = await faith._create_statements(question, answer)
    faith_v = await faith._create_verdicts(statements, "\n".join(contexts)) if statements else None
    claims = await recall._decompose_claims(reference)
    recall_v = await recall._verify_claims(claims, answer) if claims else None
    return {"faithfulness": _verdicts(faith_v), "factual_recall": _verdicts(recall_v)}


def _share(verdicts):
    return sum(v["verdict"] for v in verdicts) / len(verdicts) if verdicts else float("nan")


def disagreements(rows):
    keys = ("faithfulness_grade", "factual_recall_grade")
    return [r for r in rows if r["hand"] and any(r[k] != r["hand"] for k in keys)]


async def explain_report(data, rows, metrics, concurrency=4):
    report = RESULTS_DIR / data["meta"]["report"]
    configs, items, _ = parse_report(report)
    expected = parse_expected()
    by_key = {(i["question_id"], i["config"]): i for i in items}
    gate = asyncio.Semaphore(concurrency)

    async def one(row):
        item = by_key[(row["question_id"], row["config"])]
        question = _question_text(report, row["question_id"])
        docs = rebuild_docs(question, configs[row["config"]], item["sources"])
        async with gate:
            out = await asyncio.wait_for(
                explain_answer(metrics, question, item["answer"], chunk_texts(docs),
                               expected[row["question_id"]]),
                METRIC_TIMEOUT,
            )
        return {"row": row, "answer": item["answer"], "reference": expected[row["question_id"]],
                **out}

    return await asyncio.gather(*(one(r) for r in disagreements(rows)))


def render_explain(data, explained):
    lines = [
        f"# Why Ragas disagrees: {data['meta']['report']}",
        "",
        "Every answer where Ragas `faithfulness` or `factual_recall` grades differently "
        "from the hand grade, with the statements Ragas extracted and its verdict on "
        f"each. Re-run with `max_tokens={EXPLAIN_MAX_TOKENS}` (the scored run used Ragas' "
        "default of 1024, which truncated one answer). The model is called again, so "
        "the recomputed share can differ from the stored score; both are shown.",
        "",
    ]
    for e in explained:
        r = e["row"]
        lines += [
            f"## {r['question_id']} · {r['config']} · hand {r['hand']}",
            "",
            f"**Answer:** {' '.join(e['answer'].split())}",
            "",
            f"**Reference:** {e['reference']}",
            "",
        ]
        for metric, against in (("faithfulness", "context"), ("factual_recall", "answer")):
            stored = r[metric]
            lines += [
                f"**`{metric}`** - stored {_fmt(stored)} ({r[f'{metric}_grade']}), "
                f"recomputed {_fmt(_share(e[metric]))}. "
                f"{'Answer statements' if metric == 'faithfulness' else 'Reference claims'} "
                f"checked against the {against}:",
                "",
                "| | statement | reason |",
                "|---|---|---|",
            ]
            for v in e[metric]:
                mark = "✓" if v["verdict"] else "✗"
                cell = lambda s: " ".join(str(s).split()).replace("|", "\\|")  # noqa: E731
                lines.append(f"| {mark} | {cell(v['statement'])} | {cell(v['reason'])} |")
            if not e[metric]:
                lines.append("| – | no statements extracted | |")
            lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- report


def merge(scored, judged):
    """One row per answer: hand grade, in-house verdicts, Ragas scores and grades."""
    by_key = {(r["question_id"], r["config"]): r for r in judged}
    rows = []
    for s in scored:
        base = by_key.get((s["question_id"], s["config"]))
        if base is None:
            raise SystemExit(f"No judged verdict for {s['question_id']} {s['config']}.")
        row = {**base, "errors": s.get("errors", {})}
        for name in METRICS:
            score = s["scores"].get(name)
            row[name] = score
            row[f"{name}_grade"] = grade_from_score(score)
        rows.append(row)
    return rows


def _fmt(score):
    if score is None or (isinstance(score, float) and math.isnan(score)):
        return "–"
    return f"{score:.2f}"


def _mean(values):
    vals = [v for v in values if v is not None and not math.isnan(v)]
    return (statistics.mean(vals), len(vals)) if vals else (float("nan"), 0)


def render(data, rows):
    m = data["meta"]
    lines = [
        f"# Ragas: {m['report']}",
        "",
        f"Ragas {m['ragas_version']} on `openai:{m['model']}`, temperature 0 - the "
        "in-house judges' model. Context rebuilt from the cached store and checked "
        "against the sources the report recorded. Scores become grades by the rule "
        f"fixed before scoring: score ≥ {PASS_AT:g} pass, 0 fail, between partial, "
        "no score counts as a disagreement.",
        "",
        "## Agreement with the hand grades",
        "",
        "| grader | measures | agrees with hand |",
        "|---|---|---|",
    ]
    graders = [
        ("in-house groundedness judge", "judge_groundedness", "claims supported by context"),
        ("Ragas `faithfulness`", "faithfulness_grade", "claims supported by context"),
        ("in-house correctness judge", "judge_correctness", "answer vs reference"),
        ("Ragas `factual_recall`", "factual_recall_grade", "reference claims in answer"),
        ("Ragas `factual_f1` (default, secondary)", "factual_f1_grade",
         "both directions"),
    ]
    for label, key, what in graders:
        lines.append(f"| {label} | {what} | {rate(agreement(rows, key))} |")

    lines += ["", "## Ragas against the in-house judges", "",
              "| pair | agree |", "|---|---|"]
    for metric, judge_key in COMPARED.items():
        if judge_key:
            a = agreement(rows, f"{metric}_grade", against=judge_key)
            lines.append(f"| `{metric}` vs {judge_key} | {rate(a)} |")

    lines += ["", "## Every answer", "",
              "| Q | config | hand | judge G | faithfulness | judge C | factual recall "
              "| factual f1 | answer relevancy | context precision |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['question_id']} | {r['config']} | {r['hand'] or '-'} "
            f"| {r['judge_groundedness']} "
            f"| {_fmt(r['faithfulness'])} ({r['faithfulness_grade']}) "
            f"| {r['judge_correctness']} "
            f"| {_fmt(r['factual_recall'])} ({r['factual_recall_grade']}) "
            f"| {_fmt(r['factual_f1'])} | {_fmt(r['answer_relevancy'])} "
            f"| {_fmt(r['context_precision'])} |"
        )

    lines += ["", "## Disagreements with the hand grade", ""]
    for label, key, _ in graders[:4]:
        a = agreement(rows, key)
        lines.append(f"**{label}** - {a['total'] - a['agree']}")
        lines.append("")
        for miss in a["misses"]:
            lines.append(f"- {miss['question_id']} {miss['config']}: hand "
                         f"{miss['hand']}, grader {miss[key]}")
        lines.append("")

    lines += ["## Confusion (hand → grader)", ""]
    for label, key in (("faithfulness", "faithfulness_grade"),
                       ("factual_recall", "factual_recall_grade")):
        c = confusion(rows, key)
        cells = ", ".join(f"{h} → {g}: {n}" for (h, g), n in sorted(c.items()))
        lines.append(f"- `{label}`: {cells}")
    lines.append("")

    lines += ["## How much the line matters (secondary)", "",
              "Agreement with the hand grade if the pass line had been drawn lower. "
              "Not used for any conclusion; shown so the fixed rule's cost is visible.",
              "", "| pass at | faithfulness | factual recall |", "|---|---|---|"]
    fs = sensitivity(rows, "faithfulness")
    rs = sensitivity(rows, "factual_recall")
    for (p, a1, t1), (_, a2, t2) in zip(fs, rs, strict=True):
        lines.append(f"| ≥ {p:g} | {a1} / {t1} | {a2} / {t2} |")

    lines += ["", "## Not compared: no hand grade measures these", "",
              "| config | answer relevancy, mean | context precision, mean |",
              "|---|---|---|"]
    for config in dict.fromkeys(r["config"] for r in rows):
        sub = [r for r in rows if r["config"] == config]
        ar, n1 = _mean(r["answer_relevancy"] for r in sub)
        cp, n2 = _mean(r["context_precision"] for r in sub)
        lines.append(f"| {config} | {_fmt(ar)} (n={n1}) | {_fmt(cp)} (n={n2}) |")

    errors = [(r["question_id"], r["config"], k, v)
              for r in rows for k, v in r["errors"].items()]
    no_score = [(r["question_id"], r["config"], k) for r in rows for k in METRICS
                if r[f"{k}_grade"] == NO_SCORE and k not in r["errors"]]
    lines += ["", "## No score", ""]
    if not errors and not no_score:
        lines.append("Every metric returned a score for every answer.")
    for qid, config, metric, err in errors:
        lines.append(f"- {qid} {config} `{metric}`: {err}")
    for qid, config, metric in no_score:
        lines.append(f"- {qid} {config} `{metric}`: NaN, no error raised")

    n = len(rows)
    lines += ["", "## Cost", "",
              f"{n} answers × {len(METRICS)} metrics, {m['seconds']:.0f} s wall clock "
              f"at concurrency {m['concurrency']}. "
              f"${m['usd']:.2f} in all, ${m['usd'] / n:.4f} per answer "
              f"({m['chat_tokens']['input']:,} input, {m['chat_tokens']['output']:,} "
              f"output, {m['embedding_tokens']:,} embedding tokens).",
              ""]
    return "\n".join(lines)


def write(data, judged_path, out_dir=RESULTS_DIR):
    rows = merge(data["rows"], parse_judged(judged_path))
    stem = Path(data["meta"]["report"]).stem
    out = Path(out_dir) / f"ragas_{stem}.md"
    out.write_text(render(data, rows), encoding="utf-8")
    return out, rows


def _quiet():
    # Ragas turns on per-request INFO logging for httpx; one line per call
    # buries the per-answer scores.
    import logging

    logging.getLogger("httpx").setLevel(logging.WARNING)


def explain(json_path, concurrency=4):
    data = json.loads(json_path.read_text(encoding="utf-8"))
    rows = merge(data["rows"], parse_judged(judged_path_for(data["meta"]["report"])))
    _quiet()
    metrics, usage = build_metrics(max_tokens=EXPLAIN_MAX_TOKENS)
    explained = asyncio.run(explain_report(data, rows, metrics, concurrency))
    stem = Path(data["meta"]["report"]).stem
    out = Path(RESULTS_DIR) / f"ragas_explain_{stem}.md"
    out.write_text(render_explain(data, explained), encoding="utf-8")
    print(f"{len(explained)} answers explained · ${usage.usd():.2f} · {out}")


def judged_path_for(report):
    return Path(RESULTS_DIR) / f"judged_{Path(report).stem}.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", help="eval report (.md) to score, or ragas JSON with --render")
    parser.add_argument("--render", action="store_true", help="re-render from saved JSON")
    parser.add_argument("--explain", action="store_true",
                        help="from saved JSON: claim lists for every disagreement")
    parser.add_argument("--limit", type=int, default=0, help="score only the first N answers")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    if args.render:
        data = json.loads(Path(args.report).read_text(encoding="utf-8"))
        out, _ = write(data, judged_path_for(data["meta"]["report"]))
        print(f"Report: {out}")
        return

    if args.explain:
        explain(Path(args.report), args.concurrency)
        return

    if not STORE_CACHE.exists():
        raise SystemExit(f"No cached stores at {STORE_CACHE}; the context cannot be rebuilt.")
    judged = judged_path_for(args.report)
    if not judged.exists():
        raise SystemExit(f"{judged} missing: run src/judge.py on the report first.")

    import ragas

    _quiet()
    metrics, usage = build_metrics()
    started = time.perf_counter()
    scored = asyncio.run(score_report(args.report, metrics, args.concurrency, args.limit))
    seconds = time.perf_counter() - started

    data = {
        "meta": {
            "report": str(Path(args.report).name),
            "model": JUDGE_MODEL,
            "ragas_version": ragas.__version__,
            "run_at": datetime.now().isoformat(timespec="seconds"),
            "concurrency": args.concurrency,
            "seconds": seconds,
            "usd": usage.usd(),
            "chat_tokens": {
                "input": sum(u["input_tokens"] for u in usage.chat.values()),
                "output": sum(u["output_tokens"] for u in usage.chat.values()),
            },
            "embedding_tokens": usage.embedding_tokens,
            "pass_at": PASS_AT,
        },
        "rows": scored,
    }
    stem = Path(args.report).stem
    raw = Path(RESULTS_DIR) / f"ragas_{stem}.json"
    raw.write_text(json.dumps(data, indent=2), encoding="utf-8")
    out, rows = write(data, judged)
    for key in ("faithfulness_grade", "factual_recall_grade"):
        print(f"{key}: agrees with hand {rate(agreement(rows, key))}")
    print(f"${data['meta']['usd']:.2f} · {seconds:.0f} s · {raw} · {out}")


if __name__ == "__main__":
    main()
