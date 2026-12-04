"""Tests for the supervisor graph in src/multi_agent.py.

Every role is a fake with `ainvoke`, so the graph's wiring, its guards and the
evidence it hands on are tested without a model. The router fakes replay a
script of choices; the guards are what decides whether that script is obeyed.
"""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from judge import ClaimVerdict, GroundednessVerdict
from multi_agent import Route, build_graph, evidence_from, format_evidence, guard, run_multi

pytestmark = pytest.mark.anyio

CHUNK = {"document": "BERT.pdf", "page": "3", "distance": 0.9, "text": "MLM and NSP."}


class ScriptedRouter:
    def __init__(self, *choices):
        self.choices = list(choices)
        self.prompts = []

    async def ainvoke(self, prompt):
        self.prompts.append(prompt)
        nxt = self.choices.pop(0) if self.choices else "finish"
        return Route(next=nxt, reason="scripted")


class FakeResearcher:
    def __init__(self, chunks=(CHUNK,), listing=False):
        self.chunks, self.listing, self.runs = list(chunks), listing, 0

    async def ainvoke(self, inputs):
        self.runs += 1
        messages = [HumanMessage(inputs["messages"][0]["content"])]
        messages.append(AIMessage("", tool_calls=[{"name": "search_papers", "args": {"query": "q"}, "id": "1"}]))
        messages.append(ToolMessage(json.dumps({"query": "q", "chunks": self.chunks}), tool_call_id="1"))
        if self.listing:
            messages.append(ToolMessage(json.dumps({"papers": [{"file": "GPT-3.pdf", "pages": 75}]}), tool_call_id="2"))
        messages.append(AIMessage("Covers BERT's tasks."))
        return {"messages": messages}


class FakeWriter:
    def __init__(self, *drafts):
        self.drafts = list(drafts) or ["MLM and NSP (BERT.pdf p.3)."]
        self.prompts = []

    async def ainvoke(self, prompt):
        self.prompts.append(prompt)
        return AIMessage(self.drafts.pop(0) if len(self.drafts) > 1 else self.drafts[0])


class FakeVerifier:
    def __init__(self, *verdicts):
        self.verdicts = list(verdicts)
        self.calls = 0

    async def ainvoke(self, prompt):
        self.calls += 1
        if self.verdicts:
            return self.verdicts.pop(0)
        return GroundednessVerdict(is_refusal=False, claims=[ClaimVerdict(claim="MLM", supported=True, evidence="MLM")])


def unsupported(claim):
    return GroundednessVerdict(is_refusal=False, claims=[ClaimVerdict(claim=claim, supported=False, evidence="")])


def graph(router, researcher=None, writer=None, verifier=None, **kw):
    return build_graph(
        researcher or FakeResearcher(), router, writer or FakeWriter(), verifier or FakeVerifier(), **kw
    )


# --- the happy path ------------------------------------------------------------


async def test_research_write_verify_finish():
    writer, verifier = FakeWriter(), FakeVerifier()
    result = await run_multi(graph(ScriptedRouter("researcher", "writer", "verifier", "finish"), writer=writer, verifier=verifier), "What are BERT's tasks?")

    assert result["route"] == ["researcher", "writer", "verifier", "finish"]
    assert result["answer"] == "MLM and NSP (BERT.pdf p.3)."
    assert result["tool_calls"] == [{"tool": "search_papers", "args": {"query": "q"}}]
    assert result["unsupported_left"] == [] and result["overrides"] == []
    # The writer saw the retrieved text under its citation label.
    assert "[BERT.pdf p.3]\nMLM and NSP." in writer.prompts[0]


async def test_unsupported_claim_triggers_one_revision_with_the_claim():
    writer = FakeWriter("BERT has 340M parameters and uses MLM.", "BERT uses MLM (BERT.pdf p.3).")
    verifier = FakeVerifier(unsupported("BERT has 340M parameters"))
    result = await run_multi(
        graph(ScriptedRouter("researcher", "writer", "verifier", "writer", "verifier", "finish"), writer=writer, verifier=verifier),
        "What does BERT use?",
    )

    assert result["revisions"] == 1
    assert result["answer"] == "BERT uses MLM (BERT.pdf p.3)."
    assert "- BERT has 340M parameters" in writer.prompts[1]
    assert verifier.calls == 2


# --- guards ----------------------------------------------------------------------


async def test_small_talk_is_written_once_not_looped():
    # The first live run: the router kept choosing the writer for "Hi".
    result = await run_multi(graph(ScriptedRouter(*["writer"] * 10)), "Hi, how are you?")
    assert result["route"] == ["writer", "finish"]
    assert result["overrides"] == ["writer->finish"]


async def test_a_researched_draft_is_always_verified():
    verifier = FakeVerifier()
    result = await run_multi(graph(ScriptedRouter("researcher", "writer", "finish"), verifier=verifier), "What is GPT-4's context window?")
    assert result["route"] == ["researcher", "writer", "verifier", "finish"]
    assert verifier.calls == 1
    assert "finish->verifier" in result["overrides"]


async def test_research_is_capped_at_two_runs():
    researcher = FakeResearcher()
    result = await run_multi(graph(ScriptedRouter(*["researcher"] * 10), researcher=researcher), "q")
    assert researcher.runs == 2
    assert result["route"][:3] == ["researcher", "researcher", "writer"]


async def test_only_one_revision_even_if_claims_stay_unsupported():
    verifier = FakeVerifier(unsupported("x"), unsupported("x"), unsupported("x"))
    result = await run_multi(
        graph(ScriptedRouter("researcher", "writer", "verifier", "writer", "verifier", "writer", "writer"), verifier=verifier), "q"
    )
    assert result["revisions"] == 1
    assert result["unsupported_left"] == ["x"]
    assert result["route"][-1] == "finish"


async def test_step_cap_ends_any_loop():
    class AlwaysResearch(ScriptedRouter):
        async def ainvoke(self, prompt):
            return Route(next="researcher", reason="again")

    result = await run_multi(graph(AlwaysResearch(), max_steps=3), "q")
    assert result["route"][-1] == "finish:step-cap"
    assert len(result["route"]) == 4


@pytest.mark.parametrize(
    ("choice", "state", "expected"),
    [
        ("verifier", {}, "writer"),  # nothing to verify yet
        ("finish", {}, "writer"),  # never finish without an answer
        ("writer", {"route": ["writer"], "draft": "Hi!"}, "finish"),  # small talk, done
        ("finish", {"route": ["researcher", "writer"], "draft": "d"}, "verifier"),
        ("writer", {"route": ["researcher", "writer", "verifier"], "draft": "d", "verified": True}, "finish"),
        ("verifier", {"route": ["researcher", "writer", "verifier"], "draft": "d", "verified": True}, "finish"),
        ("finish", {"route": ["researcher", "writer", "verifier"], "draft": "d", "verified": True, "unsupported": ["c"]}, "finish"),
        ("writer", {"route": ["researcher", "writer", "verifier"], "draft": "d", "verified": True, "unsupported": ["c"]}, "writer"),
    ],
)
def test_guard_rules(choice, state, expected):
    assert guard(choice, state) == expected


# --- evidence ----------------------------------------------------------------------


def test_evidence_is_the_tool_output_not_the_summary():
    messages = [
        AIMessage("", tool_calls=[{"name": "list_papers", "args": {}, "id": "1"}]),
        ToolMessage(json.dumps({"papers": [{"file": "GPT-3.pdf", "pages": 75}]}), tool_call_id="1"),
        ToolMessage("Error: k must be <= 10", tool_call_id="2"),  # tool errors are skipped
        ToolMessage(json.dumps({"chunks": [CHUNK]}), tool_call_id="3"),
        AIMessage("GPT-3 is long."),
    ]
    evidence, calls = evidence_from(messages)

    assert calls == [{"tool": "list_papers", "args": {}}]
    assert evidence == [
        {"document": "corpus listing", "page": "-", "text": "GPT-3.pdf: 75 pages"},
        {"document": "BERT.pdf", "page": "3", "text": "MLM and NSP."},
    ]
    assert format_evidence(evidence) == "[corpus listing]\nGPT-3.pdf: 75 pages\n\n[BERT.pdf p.3]\nMLM and NSP."


async def test_second_research_run_does_not_duplicate_evidence():
    result = await run_multi(graph(ScriptedRouter("researcher", "researcher", "writer", "verifier")), "q")
    assert len(result["evidence"]) == 1
