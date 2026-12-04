"""Phase 12: a supervisor and three specialists, against one agent with the same tools.

    python src/multi_agent.py          # four demo questions; no API needed

docs/05 found that an agent's groundedness is a request, which a confident model
overrides. docs/11 found the same failure in a new form: without list_papers,
the agent turned "the highest page I retrieved" into "the length of the paper".
Both times nothing in the loop checked the answer against the evidence before
it went out. This graph adds that check as a separate role.

    supervisor --> researcher --> supervisor --> writer --> supervisor
         ^                                                     |
         +----------- verifier (claims vs. evidence) <---------+

- **researcher**  an agent with the MCP tools `search_papers` and `list_papers`.
                  Collects evidence; does not answer.
- **writer**      no tools. Answers from the collected evidence only, and
                  revises when the verifier lists unsupported claims.
- **verifier**    no tools. Splits the draft into claims and marks each as
                  supported by the evidence or not.
- **supervisor**  decides who goes next, as a schema-enforced choice.

**Why by hand, not langgraph-supervisor.** The package is at 0.0.x. Written
out, every routing decision is a node in the trace and a field in the result,
which is what the benchmark needs to count. It is also about sixty lines.

**Why the verifier is not the judge.** The groundedness judge in judge.py
grades the final answers in the benchmark. A verifier with the same prompt and
model would make that measurement agree with itself by construction. So it gets
its own prompt and, by default, a different model (gpt-4o-mini). Same schema,
because the per-claim breakdown is the right shape for the job (docs/10).

**Guards that are code, not prompt.** The supervisor's choice is checked after
it is made: no verifier without a draft, no finish without one, at most two
research runs, at most one revision, and a hard cap on steps. A router that is
only instructed can loop; one with a budget cannot.
"""

import asyncio
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import ToolMessage
from langgraph.graph import END, START, StateGraph
from mcp import Client
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent))

from agent import AGENT_MODEL, AGENT_PROVIDER  # noqa: E402
from agent_mcp import load_tools, server_params  # noqa: E402
from judge import GroundednessVerdict  # noqa: E402
from providers import get_chat_model  # noqa: E402
from tracing import callbacks, flush  # noqa: E402

VERIFIER_PROVIDER = os.environ.get("VERIFIER_PROVIDER", "openai")
VERIFIER_MODEL = os.environ.get("VERIFIER_MODEL", "gpt-4o-mini")

RESEARCH_TOOLS = ("search_papers", "list_papers")
MAX_STEPS = 8  # supervisor decisions per question
MAX_RESEARCH = 2
MAX_REVISIONS = 1


# --------------------------------------------------------------------------- state


def _merge_evidence(old: list[dict], new: list[dict]) -> list[dict]:
    """Append, dropping chunks already held (same document, page and text)."""
    seen = {(e["document"], e["page"], e["text"]) for e in old}
    return old + [e for e in new if (e["document"], e["page"], e["text"]) not in seen]


class State(TypedDict, total=False):
    question: str
    evidence: Annotated[list[dict], _merge_evidence]
    tool_calls: Annotated[list[dict], lambda a, b: a + b]
    research_notes: str
    draft: str
    unsupported: list[str]
    verified: bool
    revisions: int
    route: Annotated[list[str], lambda a, b: a + b]
    overrides: Annotated[list[str], lambda a, b: a + b]
    next: str


class Route(BaseModel):
    next: Literal["researcher", "writer", "verifier", "finish"]
    reason: str = Field(description="One short sentence.")


# --------------------------------------------------------------------------- prompts

SUPERVISOR_PROMPT = """You coordinate three specialists answering a question \
about six machine learning papers.

- researcher: searches the papers and lists the corpus. Collects evidence only.
- writer: writes the answer from the collected evidence, or revises it.
- verifier: checks each claim of the current draft against the evidence.

Rules:
- Greetings and thanks need no research: send them to the writer.
- Every other question needs evidence first: researcher, then writer.
- If the evidence does not cover the question yet and research has run only \
once, you may send the researcher again with a different angle.
- After every new draft, the verifier checks it.
- If the verifier lists unsupported claims, the writer revises once.
- Finish when the latest draft is verified, or there is nothing left to improve.

STATE
Question: {question}
Research runs: {research_runs}
Evidence: {evidence}
Researcher's note: {notes}
Draft: {draft}
Verifier: {verifier}
Revisions so far: {revisions}"""

RESEARCHER_PROMPT = """You gather evidence from a corpus of six machine \
learning papers for a colleague who will write the answer. Do not answer the \
question yourself.

Use search_papers for what the papers say. Split a compound question into one \
search per part. Use list_papers for questions about the corpus itself: which \
papers, how many, how long. If a passage points to a section you still need, \
search again with that wording. Stop when you have the passages, or when \
searches keep returning distances above about 1.6, which means the corpus does \
not cover it.

End with two or three lines: what the evidence covers and what it does not."""

WRITER_PROMPT = """You answer a question using ONLY the evidence below.

Greetings and pleasantries: reply briefly and offer to answer questions about \
the papers.

Otherwise: if the evidence fully answers the question, answer it. If it answers \
only part, say what it supports and state what is missing. If it does not \
address the question, say you don't know. Never add anything from your own \
knowledge, and never infer a fact the evidence does not state - for example, \
the highest page number in the evidence is not the length of a paper.

Cite sources exactly as the evidence labels them, document and page.

QUESTION:
{question}

EVIDENCE:
{evidence}
{revision}"""

# The first benchmark run (docs/12) shipped this note's own wording inside the
# answer: "the claim ... should be removed or stated as unsupported". The last
# paragraph is the fix: the reader of the answer never sees the review.
REVISION_NOTE = """
A reviewer found these claims in your previous draft unsupported by the \
evidence. Remove them or state that the evidence does not cover them:
{claims}

PREVIOUS DRAFT:
{draft}

Return only the revised answer, written for the person who asked. Do not \
mention the reviewer, this note, or which claims were removed."""

VERIFIER_PROMPT = """Check a draft answer against the evidence it was written \
from. List each factual claim in the draft and mark it supported only if the \
evidence states it or directly entails it. A claim that is true but not in the \
evidence is unsupported. Do not use your own knowledge. If the draft declines \
to answer because the evidence lacks the information, set is_refusal true and \
list no claims.

EVIDENCE:
{evidence}

DRAFT:
{draft}"""


# --------------------------------------------------------------------------- helpers


def _label(e: dict) -> str:
    return f"[{e['document']}]" if e["page"] == "-" else f"[{e['document']} p.{e['page']}]"


def format_evidence(evidence: list[dict]) -> str:
    """Same labels as query.format_docs, so citations look the same everywhere."""
    if not evidence:
        return "(none)"
    return "\n\n".join(f"{_label(e)}\n{e['text']}" for e in evidence)


def guard(choice: str, state: State) -> str:
    """Overrule the supervisor where its choice would waste a step or skip a check.

    The rules come from the first live run (docs/12): "Hi" was sent to the
    writer eight times until the step cap, and a refusal finished without the
    verifier. (A complete corpus listing researched twice was the third
    failure; that one was fixed by showing the supervisor the researcher's own
    note on coverage, not by a rule.)
    """
    route = state.get("route", [])
    draft = state.get("draft")
    researched = "researcher" in route
    needs_check = bool(draft) and researched and not state.get("verified")
    can_revise = bool(state.get("unsupported")) and state.get("revisions", 0) < MAX_REVISIONS

    if choice == "researcher" and route.count("researcher") >= MAX_RESEARCH:
        choice = "writer"
    if not draft:
        return "researcher" if choice == "researcher" else "writer"
    if choice == "writer" and not can_revise:
        # A rewrite with no reviewer feedback changes nothing worth paying for.
        choice = "verifier" if needs_check else "finish"
    if choice == "verifier" and not needs_check:
        choice = "writer" if can_revise else "finish"
    if choice == "finish" and needs_check:
        choice = "verifier"
    return choice


def evidence_from(messages) -> tuple[list[dict], list[dict]]:
    """Pull chunks and tool calls out of the researcher's message history.

    The tool results are the evidence, not the researcher's summary of them:
    the writer and verifier must see what retrieval returned, word for word.
    """
    evidence, calls = [], []
    for m in messages:
        for call in getattr(m, "tool_calls", None) or []:
            calls.append({"tool": call["name"], "args": call["args"]})
        if not isinstance(m, ToolMessage):
            continue
        try:
            data = json.loads(m.content)
        except (TypeError, json.JSONDecodeError):
            continue  # a tool error, already visible to the researcher
        for c in data.get("chunks", []):
            evidence.append({"document": c["document"], "page": str(c["page"]), "text": c["text"]})
        if "papers" in data:
            listing = "\n".join(f"{p['file']}: {p['pages']} pages" for p in data["papers"])
            evidence.append({"document": "corpus listing", "page": "-", "text": listing})
    return evidence, calls


# --------------------------------------------------------------------------- graph


def build_graph(researcher, router, writer, verifier, max_steps=MAX_STEPS):
    """Wire the four roles. Each argument only needs `ainvoke`, so tests pass fakes.

    researcher  ainvoke({"messages": [...]}) -> {"messages": [...]}
    router      ainvoke(str) -> Route
    writer      ainvoke(str) -> message with .content
    verifier    ainvoke(str) -> GroundednessVerdict
    """

    async def supervisor(state: State) -> dict:
        route = state.get("route", [])
        if len(route) >= max_steps:
            return {"next": "finish", "route": ["finish:step-cap"]}
        draft = state.get("draft")
        verifier_text = (
            "not run on this draft"
            if not state.get("verified")
            else ("unsupported: " + "; ".join(state["unsupported"]) if state.get("unsupported") else "all claims supported")
        )
        evidence = state.get("evidence", [])
        decision = await router.ainvoke(
            SUPERVISOR_PROMPT.format(
                question=state["question"],
                research_runs=route.count("researcher"),
                evidence=f"{len(evidence)} passages: "
                + ", ".join(f"{e['document']} p.{e['page']}" for e in evidence[:12])
                if evidence
                else "none",
                notes=state.get("research_notes") or "none",
                draft=draft or "none",
                verifier=verifier_text,
                revisions=state.get("revisions", 0),
            )
        )
        nxt = guard(decision.next, state)
        overrides = [f"{decision.next}->{nxt}"] if nxt != decision.next else []
        return {"next": nxt, "route": [nxt], "overrides": overrides}

    async def research(state: State) -> dict:
        result = await researcher.ainvoke(
            {"messages": [{"role": "user", "content": state["question"]}]}
        )
        evidence, calls = evidence_from(result["messages"])
        return {
            "evidence": evidence,
            "tool_calls": calls,
            "research_notes": result["messages"][-1].content,
        }

    async def write(state: State) -> dict:
        revising = bool(state.get("unsupported")) and bool(state.get("draft"))
        revision = (
            REVISION_NOTE.format(claims="\n".join(f"- {c}" for c in state["unsupported"]), draft=state["draft"])
            if revising
            else ""
        )
        message = await writer.ainvoke(
            WRITER_PROMPT.format(
                question=state["question"],
                evidence=format_evidence(state.get("evidence", [])),
                revision=revision,
            )
        )
        return {
            "draft": message.content,
            "verified": False,
            "unsupported": [],
            "revisions": state.get("revisions", 0) + int(revising),
        }

    async def verify(state: State) -> dict:
        verdict = await verifier.ainvoke(
            VERIFIER_PROMPT.format(evidence=format_evidence(state.get("evidence", [])), draft=state["draft"])
        )
        unsupported = [] if verdict.is_refusal else [c.claim for c in verdict.claims if not c.supported]
        return {"verified": True, "unsupported": unsupported}

    graph = StateGraph(State)
    graph.add_node("supervisor", supervisor)
    graph.add_node("researcher", research)
    graph.add_node("writer", write)
    graph.add_node("verifier", verify)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        lambda s: s["next"],
        {"researcher": "researcher", "writer": "writer", "verifier": "verifier", "finish": END},
    )
    for node in ("researcher", "writer", "verifier"):
        graph.add_edge(node, "supervisor")
    return graph.compile()


def build_default(tools):
    """The graph with real models: gpt-4o for the roles, gpt-4o-mini to verify."""
    model = get_chat_model(AGENT_PROVIDER, AGENT_MODEL, temperature=0)
    verifier_llm = get_chat_model(VERIFIER_PROVIDER, VERIFIER_MODEL, temperature=0)
    structured = {"method": "json_schema", "strict": True} if AGENT_PROVIDER == "openai" else {"method": "function_calling"}
    verifier_structured = (
        {"method": "json_schema", "strict": True} if VERIFIER_PROVIDER == "openai" else {"method": "function_calling"}
    )
    return build_graph(
        researcher=create_agent(model=model, tools=tools, system_prompt=RESEARCHER_PROMPT),
        router=model.with_structured_output(Route, **structured),
        writer=model,
        verifier=verifier_llm.with_structured_output(GroundednessVerdict, **verifier_structured),
    )


@asynccontextmanager
async def multi_agent(params=None):
    """Start the MCP server, build the graph on its research tools, stop on exit."""
    async with Client(params or server_params()) as client:
        yield build_default(await load_tools(client, only=RESEARCH_TOOLS))


async def run_multi(graph, question: str, extra_callbacks=None) -> dict:
    start = time.perf_counter()
    state = await graph.ainvoke(
        {"question": question, "route": [], "evidence": [], "tool_calls": [], "overrides": []},
        config={
            "callbacks": callbacks() + list(extra_callbacks or []),
            "run_name": "multi-agent",
            "tags": ["multi-agent", AGENT_PROVIDER],
            "metadata": {"model": AGENT_MODEL, "verifier": VERIFIER_MODEL},
            "recursion_limit": 4 * MAX_STEPS,
        },
    )
    return {
        "answer": state.get("draft", ""),
        "route": state.get("route", []),
        "overrides": state.get("overrides", []),
        "tool_calls": state.get("tool_calls", []),
        "evidence": state.get("evidence", []),
        "unsupported_left": state.get("unsupported", []) if state.get("verified") else None,
        "revisions": state.get("revisions", 0),
        "seconds": time.perf_counter() - start,
    }


async def main():
    questions = [
        "Hi, how are you?",
        "Which paper in the collection is the longest?",
        "How does BERT's pre-training objective differ from GPT's?",
        "What is the context window of GPT-4?",
    ]
    async with multi_agent() as graph:
        for question in questions:
            r = await run_multi(graph, question)
            print("=" * 72)
            print(f"Q: {question}  ({r['seconds']:.1f}s)")
            print(f"    route: {' -> '.join(r['route'])}  overrides: {r['overrides']}")
            for call in r["tool_calls"]:
                print(f"    {call['tool']}({json.dumps(call['args'])})")
            if r["unsupported_left"]:
                print(f"    still unsupported: {r['unsupported_left']}")
            print(f"    {r['answer']}\n")
    flush()


if __name__ == "__main__":
    asyncio.run(main())
