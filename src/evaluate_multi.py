"""Phase 12 evaluation: supervisor and specialists vs. one agent with the same tools.

    python src/evaluate_multi.py --runs 4      # ~25 min; no API needed

Two configurations, same MCP tools (`search_papers`, `list_papers`), same agent
model, same 22 questions as docs/11:

- `single`  agent.py's prompt and model, the two tools over MCP
- `multi`   src/multi_agent.py: supervisor, researcher, writer, verifier

Measured per answer:

- correctness  judge.py's correctness judge for Q and O, regex checks for M
- groundedness judge.py's groundedness judge against the evidence that system
               actually retrieved - the tool output, not a reconstruction.
               The verifier inside `multi` uses a different prompt and model
               than this judge (see multi_agent.py), so the judge is not
               grading its own work.
- latency      wall clock per question, sequential
- cost         every model call, counted by a usage callback, so the
               supervisor's and verifier's calls are in the bill. Priced with
               PRICES below; cached input at half price.

Writes evals/results/multi_eval_<timestamp>.json and .md.
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import Counter
from contextlib import AsyncExitStack
from datetime import datetime
from pathlib import Path

from langchain_core.callbacks import UsageMetadataCallbackHandler

sys.path.insert(0, str(Path(__file__).parent))

from agent import AGENT_MODEL, AGENT_PROVIDER  # noqa: E402
from agent_mcp import mcp_agent  # noqa: E402
from evaluate_mcp import RESULTS_DIR, _git, all_questions, regex_grade  # noqa: E402
from judge import (  # noqa: E402
    JUDGE_MODEL,
    CorrectnessVerdict,
    GroundednessVerdict,
    _structured,
    grade_from,
    judge_correctness,
    judge_groundedness,
)
from multi_agent import (  # noqa: E402
    RESEARCH_TOOLS,
    VERIFIER_MODEL,
    evidence_from,
    format_evidence,
    multi_agent,
    run_multi,
)
from tracing import callbacks, flush  # noqa: E402

CONFIGS = ("single", "multi")
WARM_UP = "What is LoRA?"

# USD per million tokens (input, output), OpenAI list prices. gpt-4o-mini's are
# the ones docs/09 measured against Langfuse's cost ($0.000200 per answer).
# Check gpt-4o's against the current price sheet before quoting a dollar figure;
# the token counts in the report do not depend on it.
PRICES = {"gpt-4o-mini": (0.15, 0.60), "gpt-4o": (2.50, 10.00)}
CACHED_INPUT_DISCOUNT = 0.5


def price_of(model_name: str):
    """Longest matching prefix: 'gpt-4o-mini-2024-07-18' is mini, not 4o."""
    for prefix in sorted(PRICES, key=len, reverse=True):
        if model_name.startswith(prefix):
            return PRICES[prefix]
    raise KeyError(f"No price for model {model_name!r}; add it to PRICES.")


def cost_of(usage: dict) -> tuple[float, dict]:
    """Dollars for one answer, from UsageMetadataCallbackHandler.usage_metadata."""
    total, per_model = 0.0, {}
    for model, u in usage.items():
        p_in, p_out = price_of(model)
        cached = (u.get("input_token_details") or {}).get("cache_read", 0)
        dollars = (
            (u["input_tokens"] - cached) * p_in
            + cached * p_in * CACHED_INPUT_DISCOUNT
            + u["output_tokens"] * p_out
        ) / 1e6
        per_model[model] = {
            "input": u["input_tokens"],
            "cached": cached,
            "output": u["output_tokens"],
            "usd": dollars,
        }
        total += dollars
    return total, per_model


# --------------------------------------------------------------------------- running


async def run_single(agent, question):
    usage = UsageMetadataCallbackHandler()
    start = time.perf_counter()
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"callbacks": callbacks() + [usage], "run_name": "eval:single", "tags": ["eval-multi", "single"]},
    )
    seconds = time.perf_counter() - start
    evidence, calls = evidence_from(result["messages"])
    return {
        "answer": result["messages"][-1].content,
        "tool_calls": calls,
        "evidence": evidence,
        "route": [],
        "overrides": [],
        "revisions": 0,
        "unsupported_left": None,
        "seconds": seconds,
        "usage": usage.usage_metadata,
    }


async def run_multi_measured(graph, question):
    usage = UsageMetadataCallbackHandler()
    result = await run_multi(graph, question, extra_callbacks=[usage])
    return {**result, "usage": usage.usage_metadata}


async def run(runs, only_ids=None, configs=CONFIGS):
    questions = all_questions()
    if only_ids:
        questions = [q for q in questions if q["id"] in only_ids]
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RESULTS_DIR / f"multi_eval_{stamp}.json"
    records = []

    async with AsyncExitStack() as stack:
        runners = {}
        if "single" in configs:
            single = await stack.enter_async_context(mcp_agent(only=RESEARCH_TOOLS))
            runners["single"] = lambda q: run_single(single, q)
        if "multi" in configs:
            multi = await stack.enter_async_context(multi_agent())
            runners["multi"] = lambda q: run_multi_measured(multi, q)
        for config in configs:
            await runners[config](WARM_UP)
        print(f"Warmed up. {len(questions)} questions x {len(configs)} configs x {runs} runs.")

        for r in range(1, runs + 1):
            for q in questions:
                for config in configs:
                    result = await runners[config](q["text"])
                    usd, per_model = cost_of(result["usage"])
                    records.append(
                        {"run": r, "question": q["id"], "type": q["type"], "config": config,
                         **{k: v for k, v in result.items() if k != "usage"},
                         "usd": usd, "tokens": per_model}
                    )
                    print(
                        f"run {r} {q['id']:>3} {config:<6} {result['seconds']:5.1f}s ${usd:.4f} "
                        f"{'>'.join(result['route']) or ','.join(c['tool'] for c in result['tool_calls']) or '-'}",
                        flush=True,
                    )
                raw_path.write_text(json.dumps({"records": records}, indent=1, ensure_ascii=False))

    print("Judging ...")
    await judge_all(records, questions)
    meta = {
        "date": stamp,
        "commit": _git("rev-parse", "--short", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
        "agent": f"{AGENT_PROVIDER}:{AGENT_MODEL}",
        "verifier": VERIFIER_MODEL,
        "judge": JUDGE_MODEL,
        "runs": runs,
        "configs": list(configs),
        "prices_per_million": PRICES,
    }
    raw_path.write_text(
        json.dumps({"meta": meta, "questions": questions, "records": records}, indent=1, ensure_ascii=False)
    )
    report = write_report(meta, questions, records, raw_path.with_suffix(".md"))
    flush()
    print(f"Wrote {raw_path.name} and {report.name}")


async def judge_all(records, questions, concurrency=8):
    """Correctness (Q, O by judge; M by regex) and groundedness (Q, O, M)."""
    by_id = {q["id"]: q for q in questions}
    correctness = _structured(CorrectnessVerdict)
    groundedness = _structured(GroundednessVerdict)
    limit = asyncio.Semaphore(concurrency)

    async def one(rec):
        q = by_id[rec["question"]]
        rec["grade"] = rec["grounded"] = None
        if q["type"] == "smalltalk":
            return
        async with limit:
            try:
                if q["type"] == "meta":
                    rec["grade"] = regex_grade(rec["answer"], q["checks"])
                else:
                    v = await asyncio.to_thread(judge_correctness, q["text"], rec["answer"], q["expected"], q["id"], correctness)
                    rec["grade"], rec["reason"] = v.grade, v.reason
                g = await asyncio.to_thread(
                    judge_groundedness, q["text"], rec["answer"], format_evidence(rec["evidence"]), q["id"], groundedness
                )
                rec["grounded"] = grade_from(g)
                rec["unsupported_claims"] = [c.claim for c in g.claims if not c.supported]
            except Exception as exc:  # recorded, not fatal
                rec["error"] = f"{type(exc).__name__}: {exc}"

    await asyncio.gather(*(one(r) for r in records))


# --------------------------------------------------------------------------- report


def _score(grades):
    points = {"pass": 1, "partial": 0.5, "fail": 0}
    graded = [points[g] for g in grades if g in points]
    return (sum(graded) / len(graded), len(graded)) if graded else (float("nan"), 0)


def _counts(grades):
    c = Counter(grades)
    return f"{c['pass']} / {c['partial']} / {c['fail']}"


def summarise(records, config):
    recs = [r for r in records if r["config"] == config]
    content = [r for r in recs if r["type"] != "smalltalk"]
    by_type = {t: [r for r in recs if r["type"] == t] for t in ("content", "refusal", "meta", "smalltalk")}
    usd = [r["usd"] for r in recs]
    return {
        "correct": _score([r["grade"] for r in content]),
        "correct_counts": _counts([r["grade"] for r in content]),
        "grounded": _score([r["grounded"] for r in content]),
        "grounded_counts": _counts([r["grounded"] for r in content]),
        "by_type": {t: _score([r["grade"] for r in rs])[0] for t, rs in by_type.items() if t != "smalltalk"},
        "median_s": statistics.median(r["seconds"] for r in recs),
        "p90_s": statistics.quantiles([r["seconds"] for r in recs], n=10)[-1] if len(recs) > 1 else recs[0]["seconds"],
        "usd_mean": statistics.mean(usd),
        "usd_total": sum(usd),
        "tool_calls": statistics.mean(len(r["tool_calls"]) for r in recs),
        "errors": sum(1 for r in recs if r.get("error")),
    }


def write_report(meta, questions, records, path):
    CONFIGS = tuple(meta.get("configs", ("single", "multi")))  # noqa: N806
    s = {c: summarise(records, c) for c in CONFIGS}
    multi = [r for r in records if r["config"] == "multi"]
    L = [
        f"# Multi-agent evaluation — {meta['date']}",
        "",
        f"Agent `{meta['agent']}` · verifier `{meta['verifier']}` · judge `{meta['judge']}` · "
        f"{meta['runs']} runs · commit `{meta['commit']}`{' (uncommitted changes)' if meta['dirty'] else ''}",
        "",
        "Generated by `src/evaluate_multi.py`. Raw records: the `.json` beside this file.",
        "",
        "## Summary",
        "",
        "| | " + " | ".join(CONFIGS) + " |",
        "|---|" + "---|" * len(CONFIGS),
        "| Correctness (pass 1, partial ½), Q+O+M | " + " | ".join(f"{s[c]['correct'][0]:.2f}" for c in CONFIGS) + " |",
        "| Correctness pass / partial / fail | " + " | ".join(s[c]["correct_counts"] for c in CONFIGS) + " |",
        "| Groundedness (pass 1, partial ½), Q+O+M | " + " | ".join(f"{s[c]['grounded'][0]:.2f}" for c in CONFIGS) + " |",
        "| Groundedness pass / partial / fail | " + " | ".join(s[c]["grounded_counts"] for c in CONFIGS) + " |",
    ]
    for t in ("content", "refusal", "meta"):
        L.append(f"| Correctness: {t} | " + " | ".join(f"{s[c]['by_type'][t]:.2f}" for c in CONFIGS) + " |")
    L += [
        "| Median seconds | " + " | ".join(f"{s[c]['median_s']:.1f}" for c in CONFIGS) + " |",
        "| p90 seconds | " + " | ".join(f"{s[c]['p90_s']:.1f}" for c in CONFIGS) + " |",
        "| Cost per answer (mean, USD) | " + " | ".join(f"{s[c]['usd_mean']:.4f}" for c in CONFIGS) + " |",
        "| Cost, all answers (USD) | " + " | ".join(f"{s[c]['usd_total']:.2f}" for c in CONFIGS) + " |",
        "| Tool calls per answer | " + " | ".join(f"{s[c]['tool_calls']:.2f}" for c in CONFIGS) + " |",
        "| Judge errors | " + " | ".join(str(s[c]["errors"]) for c in CONFIGS) + " |",
        "",
        f"Prices per million tokens (input, output): {meta['prices_per_million']}; cached input at half price.",
        "",
        "## The supervisor's routing (multi)",
        "",
        "| | |",
        "|---|---|",
        f"| Routes | {', '.join(f'`{k}` ×{n}' for k, n in Counter(' > '.join(r['route']) for r in multi).most_common())} |",
        f"| Guard overrides | {', '.join(f'`{k}` ×{n}' for k, n in Counter(o for r in multi for o in r['overrides']).most_common()) or 'none'} |",
        f"| Answers revised after the verifier | {sum(r['revisions'] for r in multi)} of {len(multi)} |",
        f"| Shipped with claims the verifier still flagged | {sum(1 for r in multi if r['unsupported_left'])} |",
        "",
        "## Per question",
        "",
    ]
    for q in questions:
        L += [f"### {q['id']} — {q['category']}", "", f"**Q:** {q['text']}", ""]
        L += ["| Config | Correct by run | Grounded by run | Path by run | Seconds |", "|---|---|---|---|---|"]
        for c in CONFIGS:
            recs = sorted((r for r in records if r["question"] == q["id"] and r["config"] == c), key=lambda r: r["run"])
            path_of = (lambda r: ">".join(x[0] for x in r["route"])) if c == "multi" else (
                lambda r: "+".join(x["tool"].split("_")[0] for x in r["tool_calls"]) or "none"
            )
            L.append(
                f"| {c} | {' · '.join(r['grade'] or '–' for r in recs)} | "
                f"{' · '.join(r['grounded'] or '–' for r in recs)} | {' · '.join(path_of(r) for r in recs)} | "
                f"{' · '.join(f'{r['seconds']:.1f}' for r in recs)} |"
            )
        L.append("")
        for c in CONFIGS:
            first = next((r for r in records if r["question"] == q["id"] and r["config"] == c and r["run"] == 1), None)
            if first:
                L += [f"**{c}, run 1:** {' '.join(first['answer'].split())}", ""]
                if first.get("unsupported_claims"):
                    L += [f"*Judge: unsupported — {'; '.join(first['unsupported_claims'])}*", ""]
    L += ["Route letters: r researcher, w writer, v verifier, f finish."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=4)
    parser.add_argument("--only", nargs="*", help="Question ids, e.g. Q5 M3 S1 (smoke test).")
    parser.add_argument("--configs", nargs="*", choices=CONFIGS, default=list(CONFIGS))
    args = parser.parse_args()
    asyncio.run(run(args.runs, set(args.only) if args.only else None, tuple(args.configs)))


if __name__ == "__main__":
    main()
