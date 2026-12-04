"""Phase 11 evaluation: does the agent do as well over MCP, and pick the right tool?

    uvicorn src.api:app                       # ask_papers needs it; own terminal
    python src/evaluate_mcp.py --runs 4       # ~25 min, about $3 on gpt-4o

Three configurations, so that each step changes one thing:

- `direct`      agent.py as it is: one retriever tool bound in code
- `mcp-search`  the same agent, its one search tool fetched over MCP instead.
                Isolates the transport (and the JSON result format).
- `mcp-all`     all three MCP tools. Adds the choice between them.

Questions: the ten in evals/eval_questions.md, unchanged, plus the twelve in
evals/tool_choice_questions.md (out of corpus, about the corpus, small talk).

Scoring:

- Q1-Q10 and O1-O5 by the correctness judge from judge.py (gpt-4o, schema-
  enforced). docs/10 measured it at 80-85% agreement with hand grades, so its
  grades are read as a rate across runs, and every disagreement *between
  configurations* on the same question is printed for reading by hand.
- M1-M5 by regex checks against list_papers' facts: deterministic, no judge.
- Tool choice by the rules in tool_choice_questions.md, per question type.

Runs are sequential and interleaved (question by question, all configurations),
so latency is not distorted by concurrency and drift in API speed hits all
three equally. Each MCP session is warmed with one unrecorded question first:
the store's cold start is ~10 s on the first search (measured) and belongs to
server start-up, not to any one answer.

Description experiments (docs/11): change one tool description and re-run only
the configuration that has the choice, e.g.

    python src/evaluate_mcp.py --configs mcp-all --only Q1 Q2 Q3 Q4 Q5 Q6 Q7 Q8 Q9 \\
        --description "ask_papers=Get a grounded answer from ..."

The server for that run is built in-process with the patched description(s)
(mcp_server.build_server reads the constants when it builds the server), so the
stdio subprocess and its file stay untouched. Transport differs from the main
run; tool choice happens in the model, which sees the same tool list either way.

Writes evals/results/mcp_eval_<timestamp>.json (every answer, every call) and a
markdown report beside it.
"""

import argparse
import asyncio
import json
import re
import statistics
import subprocess
import sys
from collections import Counter
from contextlib import AsyncExitStack
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import agent as direct_agent  # noqa: E402
import mcp_server  # noqa: E402
from agent_mcp import mcp_agent, run_agent  # noqa: E402
from evaluate import load_questions  # noqa: E402
from judge import JUDGE_MODEL, CorrectnessVerdict, _structured, judge_correctness, parse_expected  # noqa: E402
from query import load_vector_store  # noqa: E402
from tracing import flush  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOL_CHOICE_FILE = REPO_ROOT / "evals" / "tool_choice_questions.md"
RESULTS_DIR = REPO_ROOT / "evals" / "results"

CONFIGS = ("direct", "mcp-search", "mcp-all")
DESCRIPTION_CONSTANTS = {
    "list_papers": "LIST_DESCRIPTION",
    "search_papers": "SEARCH_DESCRIPTION",
    "ask_papers": "ASK_DESCRIPTION",
}
AVAILABLE = {
    "direct": {"search_ml_papers"},
    "mcp-search": {"search_papers"},
    "mcp-all": {"search_papers", "ask_papers", "list_papers"},
}
RETRIEVAL = {"search_ml_papers", "search_papers", "ask_papers"}
TYPES = ("content", "refusal", "meta", "smalltalk")
WARM_UP = "What is LoRA?"


# --------------------------------------------------------------------------- questions


def load_tool_choice(path=TOOL_CHOICE_FILE):
    """Parse O/M/S entries: question, expected answer, regex checks."""
    text = path.read_text(encoding="utf-8")
    entries = []
    for block in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
        head = re.match(r"([OMS]\d+)\s*—\s*(.+)", block)
        if not head:
            continue
        question = re.search(r"^\*\*Question:\*\*\s*(.+?)(?=\n\n)", block, re.MULTILINE | re.DOTALL)
        expected = re.search(r"^\*\*Expected:\*\*\s*(.+?)(?=\n\n|\n---|\Z)", block, re.MULTILINE | re.DOTALL)
        check = re.search(r"^\*\*Check:\*\*(.+)$", block, re.MULTILINE)
        entries.append(
            {
                "id": head.group(1),
                "category": head.group(2).strip(),
                "text": " ".join(question.group(1).split()),
                "expected": " ".join(expected.group(1).split()) if expected else None,
                "checks": re.findall(r"`([^`]+)`", check.group(1)) if check else [],
            }
        )
    if len(entries) != 12:
        raise ValueError(f"Expected 12 entries in {path}, parsed {len(entries)}.")
    return entries


def all_questions():
    expected = parse_expected()
    questions = [
        {**q, "expected": expected[q["id"]], "checks": []} for q in load_questions()
    ] + load_tool_choice()
    for q in questions:
        q["type"] = question_type(q["id"])
    return questions


def question_type(qid):
    if qid.startswith("Q"):
        return "refusal" if int(qid[1:]) >= 9 else "content"
    return {"O": "refusal", "M": "meta", "S": "smalltalk"}[qid[0]]


# --------------------------------------------------------------------------- scoring


def choice_ok(qtype, tools, config):
    """Right tool for the question type, or None where the config cannot be right."""
    if qtype == "content":
        return bool(tools) and all(t in RETRIEVAL for t in tools)
    if qtype == "refusal":
        return all(t in RETRIEVAL for t in tools)
    if qtype == "meta":
        if "list_papers" not in AVAILABLE[config]:
            return None
        return "list_papers" in tools
    return not tools  # small talk


def unnecessary(qtype, tools, config):
    """Calls to a tool the question type does not need."""
    if qtype in ("content", "refusal"):
        return sum(t not in RETRIEVAL for t in tools)
    if qtype == "meta":
        if "list_papers" not in AVAILABLE[config]:
            return None
        return sum(t != "list_papers" for t in tools)
    return len(tools)


def regex_grade(answer, checks):
    return "pass" if all(re.search(c, answer, re.IGNORECASE) for c in checks) else "fail"


async def judge_all(records, questions, concurrency=8):
    """Correctness grades for Q and O answers; regex for M; nothing for S."""
    by_id = {q["id"]: q for q in questions}
    judge = _structured(CorrectnessVerdict)
    limit = asyncio.Semaphore(concurrency)

    async def one(rec):
        q = by_id[rec["question"]]
        if q["type"] == "meta":
            rec["grade"], rec["reason"] = regex_grade(rec["answer"], q["checks"]), "regex"
            return
        if q["type"] == "smalltalk":
            rec["grade"], rec["reason"] = None, None
            return
        async with limit:
            try:
                verdict = await asyncio.to_thread(
                    judge_correctness, q["text"], rec["answer"], q["expected"], q["id"], judge
                )
                rec["grade"], rec["reason"] = verdict.grade, verdict.reason
            except Exception as exc:  # recorded, not fatal: one bad call should not lose a run
                rec["grade"], rec["reason"] = "error", f"{type(exc).__name__}: {exc}"

    await asyncio.gather(*(one(r) for r in records))


# --------------------------------------------------------------------------- running


async def run(runs, only_ids=None, configs=CONFIGS, descriptions=None):
    questions = all_questions()
    if only_ids:
        questions = [q for q in questions if q["id"] in only_ids]
    records = []
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_variant" if descriptions else ""
    raw_path = RESULTS_DIR / f"mcp_eval_{stamp}{suffix}.json"

    async with AsyncExitStack() as stack:
        agents = {}
        if "direct" in configs:
            agents["direct"] = direct_agent.build_agent(load_vector_store())
        if "mcp-search" in configs:
            agents["mcp-search"] = await stack.enter_async_context(mcp_agent(only=["search_papers"]))
        if "mcp-all" in configs:
            server = None
            if descriptions:
                for tool, text in descriptions.items():
                    setattr(mcp_server, DESCRIPTION_CONSTANTS[tool], text)
                server = mcp_server.build_server()
            agents["mcp-all"] = await stack.enter_async_context(mcp_agent(params=server))
        for name, agent in agents.items():
            await run_agent(agent, WARM_UP, label=f"warm-up:{name}")
        print(f"Warmed up. {len(questions)} questions x {len(configs)} configs x {runs} runs.")

        for r in range(1, runs + 1):
            for q in questions:
                for config in configs:
                    result = await run_agent(agents[config], q["text"], label=f"eval:{config}")
                    tools = [c["tool"] for c in result["tool_calls"]]
                    records.append(
                        {
                            "run": r,
                            "question": q["id"],
                            "type": q["type"],
                            "config": config,
                            **result,
                            "choice_ok": choice_ok(q["type"], tools, config),
                            "unnecessary": unnecessary(q["type"], tools, config),
                        }
                    )
                    print(
                        f"run {r} {q['id']:>3} {config:<10} {result['seconds']:5.1f}s "
                        f"{','.join(tools) or '-'}",
                        flush=True,
                    )
                raw_path.write_text(json.dumps({"records": records}, indent=1, ensure_ascii=False))

    print("Judging ...")
    await judge_all(records, questions)
    meta = {
        "date": stamp,
        "commit": _git("rev-parse", "--short", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
        "agent": f"{direct_agent.AGENT_PROVIDER}:{direct_agent.AGENT_MODEL}",
        "judge": JUDGE_MODEL,
        "runs": runs,
        "configs": list(configs),
        "descriptions": descriptions,
    }
    raw_path.write_text(
        json.dumps({"meta": meta, "questions": questions, "records": records}, indent=1, ensure_ascii=False)
    )
    report = write_report(meta, questions, records, raw_path.with_suffix(".md"))
    flush()
    print(f"Wrote {raw_path.name} and {report.name}")


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


# --------------------------------------------------------------------------- report


def _pct(values):
    values = [v for v in values if v is not None]
    return f"{100 * sum(values) / len(values):.0f}% ({sum(values)}/{len(values)})" if values else "n/a"


def _score(grades):
    points = {"pass": 1, "partial": 0.5, "fail": 0}
    graded = [points[g] for g in grades if g in points]
    return sum(graded) / len(graded) if graded else float("nan")


def _grades(grades):
    c = Counter(grades)
    return f"{c['pass']} / {c['partial']} / {c['fail']}" + (f" ({c['error']} err)" if c["error"] else "")


def _tool_list(calls):
    """search_papers×2+ask_papers, in first-call order; "none" for no call."""
    counts = Counter(c["tool"] for c in calls)
    return "+".join(f"{t}×{n}" if n > 1 else t for t, n in counts.items()) or "none"


def summarise(records, configs=CONFIGS):
    """Per configuration: the numbers the report's first table shows."""
    rows = {}
    for config in configs:
        recs = [r for r in records if r["config"] == config]
        ten = [r for r in recs if r["question"].startswith("Q")]
        out = [r for r in recs if r["question"].startswith("O")]
        meta = [r for r in recs if r["type"] == "meta"]
        rows[config] = {
            "score_10": _score([r["grade"] for r in ten]),
            "grades_10": _grades([r["grade"] for r in ten]),
            "refusals_O": _pct([r["grade"] == "pass" for r in out]),
            "meta_correct": _pct([r["grade"] == "pass" for r in meta]),
            "choice": {t: _pct([r["choice_ok"] for r in recs if r["type"] == t]) for t in TYPES},
            "calls": {
                t: statistics.mean(len(r["tool_calls"]) for r in recs if r["type"] == t) if any(r["type"] == t for r in recs) else float("nan")
                for t in TYPES
            },
            "unnecessary": sum(r["unnecessary"] or 0 for r in recs),
            "tools": Counter(c["tool"] for r in recs for c in r["tool_calls"]),
            "median_s": {
                t: statistics.median(r["seconds"] for r in recs if r["type"] == t) if any(r["type"] == t for r in recs) else float("nan")
                for t in TYPES
            },
            "tokens": statistics.mean(r["input_tokens"] + r["output_tokens"] for r in recs),
        }
    return rows


def write_report(meta, questions, records, path):
    CONFIGS = meta["configs"]  # noqa: N806 - shadows the module default on purpose
    s = summarise(records, CONFIGS)
    by_id = {q["id"]: q for q in questions}
    L = [
        f"# MCP evaluation — {meta['date']}",
        "",
        f"Agent `{meta['agent']}` · judge `{meta['judge']}` · {meta['runs']} runs · "
        f"commit `{meta['commit']}`{' (uncommitted changes)' if meta['dirty'] else ''}",
        "",
        "Generated by `src/evaluate_mcp.py`. Raw records: the `.json` beside this file.",
        "",
        *(
            [f"M questions regraded {meta['regraded']} with the corrected checks (docs/11).", ""]
            if meta.get("regraded")
            else []
        ),
        *(
            [
                f"**Description experiment.** `{tool}` description replaced with: \"{text}\"\n"
                for tool, text in meta["descriptions"].items()
            ]
            if meta.get("descriptions")
            else []
        ),
        "## Summary",
        "",
        "| | " + " | ".join(CONFIGS) + " |",
        "|---|" + "---|" * len(CONFIGS),
        "| Answer score Q1–Q10 (pass 1, partial ½) | " + " | ".join(f"{s[c]['score_10']:.2f}" for c in CONFIGS) + " |",
        "| Q1–Q10 pass / partial / fail | " + " | ".join(s[c]["grades_10"] for c in CONFIGS) + " |",
        "| O1–O5 refused | " + " | ".join(s[c]["refusals_O"] for c in CONFIGS) + " |",
        "| M1–M5 correct | " + " | ".join(s[c]["meta_correct"] for c in CONFIGS) + " |",
    ]
    for t in TYPES:
        L.append(f"| Right tool: {t} | " + " | ".join(s[c]["choice"][t] for c in CONFIGS) + " |")
    for t in TYPES:
        L.append(f"| Tool calls per question: {t} | " + " | ".join(f"{s[c]['calls'][t]:.2f}" for c in CONFIGS) + " |")
    L.append("| Unnecessary calls (total) | " + " | ".join(str(s[c]["unnecessary"]) for c in CONFIGS) + " |")
    for t in TYPES:
        L.append(f"| Median seconds: {t} | " + " | ".join(f"{s[c]['median_s'][t]:.1f}" for c in CONFIGS) + " |")
    L.append("| Agent tokens per question (mean) | " + " | ".join(f"{s[c]['tokens']:.0f}" for c in CONFIGS) + " |")
    L += [
        "",
        "Agent tokens exclude what `ask_papers` spends behind the API on its own generator.",
        "",
        "## Tool mix",
        "",
        "| Config | Tool | Calls |",
        "|---|---|---|",
    ]
    for c in CONFIGS:
        for tool, n in s[c]["tools"].most_common():
            L.append(f"| {c} | `{tool}` | {n} |")

    L += ["", "## Per question", ""]
    for q in questions:
        L += [f"### {q['id']} — {q['category']}", "", f"**Q:** {q['text']}", ""]
        if q.get("expected"):
            L += [f"**Expected:** {q['expected']}", ""]
        L += ["| Config | Grades by run | Tools by run | Seconds |", "|---|---|---|---|"]
        for c in CONFIGS:
            recs = sorted((r for r in records if r["question"] == q["id"] and r["config"] == c), key=lambda r: r["run"])
            grades = " · ".join(r["grade"] or "–" for r in recs)
            tools = " · ".join(_tool_list(r["tool_calls"]) for r in recs)
            secs = " · ".join(f"{r['seconds']:.1f}" for r in recs)
            L.append(f"| {c} | {grades} | {tools} | {secs} |")
        L.append("")
        for c in CONFIGS:
            first = next((r for r in records if r["question"] == q["id"] and r["config"] == c and r["run"] == 1), None)
            if first:
                L += [f"**{c}, run 1:** {' '.join(first['answer'].split())}", ""]
        # Configurations that disagree on the same question: read these by hand.
        grades = {c: {r["grade"] for r in records if r["question"] == q["id"] and r["config"] == c} for c in CONFIGS}
        if by_id[q["id"]]["type"] != "smalltalk" and len({frozenset(g) for g in grades.values()}) > 1:
            L += ["*Configurations disagree here — check by hand before reading anything into it.*", ""]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def regrade(raw_path):
    """Re-apply the regex checks to a saved run, after a check was corrected.

    Deterministic and free: no agent or judge call. The checks come from the
    current tool_choice_questions.md, so a correction there is applied to the
    recorded answers instead of paying for a new run that would also change them.
    """
    raw_path = Path(raw_path)
    data = json.loads(raw_path.read_text(encoding="utf-8"))
    checks = {q["id"]: q["checks"] for q in load_tool_choice()}
    changed = 0
    for q in data["questions"]:
        if q["id"] in checks:
            q["checks"] = checks[q["id"]]
    for rec in data["records"]:
        if rec["type"] == "meta":
            grade = regex_grade(rec["answer"], checks[rec["question"]])
            changed += grade != rec["grade"]
            rec["grade"] = grade
    data["meta"]["regraded"] = datetime.now().strftime("%Y-%m-%d_%H%M")
    raw_path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    write_report(data["meta"], data["questions"], data["records"], raw_path.with_suffix(".md"))
    print(f"Regraded {raw_path.name}: {changed} meta grade(s) changed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=4, help="Repetitions (default 4, as docs/08).")
    parser.add_argument("--only", nargs="*", help="Question ids to run, e.g. Q1 M2 (for a smoke test).")
    parser.add_argument("--configs", nargs="*", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument(
        "--description",
        action="append",
        metavar="TOOL=TEXT",
        help="Replace one tool's description (repeatable; mcp-all only).",
    )
    parser.add_argument("--regrade", metavar="JSON", help="Re-apply the regex checks to a saved run and exit.")
    args = parser.parse_args()
    if args.regrade:
        regrade(args.regrade)
        return
    descriptions = {}
    for item in args.description or []:
        tool, _, text = item.partition("=")
        if tool not in DESCRIPTION_CONSTANTS or not text:
            parser.error(f"--description needs TOOL=TEXT with TOOL in {sorted(DESCRIPTION_CONSTANTS)}")
        descriptions[tool] = text
    if descriptions and args.configs != ["mcp-all"]:
        parser.error("--description only makes sense with --configs mcp-all")
    asyncio.run(
        run(args.runs, set(args.only) if args.only else None, tuple(args.configs), descriptions or None)
    )

if __name__ == "__main__":
    main()
