"""Tests for the MCP server's three tools, through the MCP client.

Every call goes through `mcp.Client` connected to the server in-process, so the
tests exercise what an agent sees: tool listing, argument validation, structured
results and isError on failure. No OpenAI key, vector store or running API is
needed - the store is a fake and HTTP goes to an httpx.MockTransport. One test
at the end launches the real server over stdio as a subprocess.
"""

import json
import os
import sys
from pathlib import Path

import httpx
import pytest
from langchain_core.documents import Document
from mcp import Client, StdioServerParameters

from mcp_server import build_server

pytestmark = pytest.mark.anyio

REPO_ROOT = Path(__file__).resolve().parent.parent


class FakeStore:
    """Just the two Chroma methods the server calls."""

    def __init__(self):
        self.searches = []

    def get(self, include):
        assert include == ["metadatas"]
        # Several chunks per paper, as in the real store; pages must not be summed.
        return {
            "metadatas": [
                {"source": "LoRA.pdf", "total_pages": 26, "page_label": "1"},
                {"source": "BERT.pdf", "total_pages": 16, "page_label": "3"},
                {"source": "LoRA.pdf", "total_pages": 26, "page_label": "7"},
            ]
        }

    async def asimilarity_search_with_score(self, query, k):
        self.searches.append((query, k))
        hits = [
            (Document("Rank r=1 suffices.", metadata={"source": "LoRA.pdf", "page_label": "7"}), 1.01234),
            (Document("MLM and NSP.", metadata={"source": "BERT.pdf", "page_label": 3}), 1.2),
        ]
        return hits[:k]


ANSWER = {
    "answer": "MLM and NSP (BERT.pdf p.3).",
    "sources": [{"document": "BERT.pdf", "page": "3", "score": 1.05}],
    "retrieval_ms": 210,
    "generation_ms": 1460,
}


def api(handler):
    return httpx.MockTransport(handler)


def server_with(store=None, handler=None, store_factory=None):
    return build_server(
        store_factory=store_factory or (lambda: store or FakeStore()),
        api_url="http://rag.test",
        transport=api(handler or (lambda request: httpx.Response(200, json=ANSWER))),
    )


async def call(server, tool, args=None):
    async with Client(server) as client:
        return await client.call_tool(tool, args or {})


# --- Listing ---------------------------------------------------------------


async def test_lists_three_tools_with_schemas():
    async with Client(server_with()) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}

    assert set(tools) == {"list_papers", "search_papers", "ask_papers"}
    for tool in tools.values():
        assert tool.description and tool.output_schema
    k = tools["search_papers"].input_schema["properties"]["k"]
    assert (k["minimum"], k["maximum"], k["default"]) == (1, 10, 4)
    assert tools["ask_papers"].input_schema["required"] == ["question"]


# --- list_papers -------------------------------------------------------------


async def test_list_papers_one_entry_per_paper():
    result = await call(server_with(), "list_papers")

    assert not result.is_error
    assert result.structured_content == {
        "papers": [{"file": "BERT.pdf", "pages": 16}, {"file": "LoRA.pdf", "pages": 26}]
    }


async def test_missing_store_is_a_tool_error_that_names_the_fix():
    def no_store():
        raise FileNotFoundError("No store at chroma_db. Run ingest.py first.")

    for tool, args in [("list_papers", {}), ("search_papers", {"query": "x"})]:
        result = await call(server_with(store_factory=no_store), tool, args)
        assert result.is_error
        assert "python src/ingest.py" in result.content[0].text


async def test_store_is_opened_once():
    opened = []

    def factory():
        opened.append(1)
        return FakeStore()

    async with Client(server_with(store_factory=factory)) as client:
        await client.call_tool("list_papers", {})
        await client.call_tool("search_papers", {"query": "rank"})

    assert len(opened) == 1


# --- search_papers -----------------------------------------------------------


async def test_search_returns_chunks_with_distance():
    store = FakeStore()
    result = await call(server_with(store), "search_papers", {"query": "LoRA rank", "k": 2})

    assert not result.is_error
    assert store.searches == [("LoRA rank", 2)]
    chunks = result.structured_content["chunks"]
    assert chunks[0] == {
        "document": "LoRA.pdf",
        "page": "7",
        "distance": 1.0123,
        "text": "Rank r=1 suffices.",
    }
    assert chunks[1]["page"] == "3"  # int page labels come back as strings


async def test_search_uses_default_k():
    store = FakeStore()
    await call(server_with(store), "search_papers", {"query": "rank"})
    assert store.searches == [("rank", 4)]


@pytest.mark.parametrize("tool", ["search_papers", "ask_papers"])
@pytest.mark.parametrize("k", [0, 11])
async def test_k_outside_1_to_10_is_rejected(tool, k):
    store = FakeStore()
    sent = []
    server = server_with(store, handler=lambda r: sent.append(r) or httpx.Response(200, json=ANSWER))
    arg = "query" if tool == "search_papers" else "question"

    result = await call(server, tool, {arg: "rank", "k": k})

    assert result.is_error
    assert "k" in result.content[0].text
    assert store.searches == [] and sent == []  # rejected before any work


# --- ask_papers --------------------------------------------------------------


async def test_ask_posts_to_api_and_returns_its_answer():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=ANSWER)

    result = await call(server_with(handler=handler), "ask_papers", {"question": "BERT tasks?", "k": 3})

    assert not result.is_error
    assert result.structured_content == ANSWER
    (request,) = requests
    assert request.method == "POST" and str(request.url) == "http://rag.test/ask"
    assert json.loads(request.content) == {"question": "BERT tasks?", "k": 3}


@pytest.mark.parametrize(
    "response, expected",
    [
        (httpx.Response(503, json={"detail": "Vector store returned no results."}), "HTTP 503: Vector store returned no results."),
        (httpx.Response(422, json={"detail": [{"msg": "too short"}]}), "HTTP 422"),
        (httpx.Response(500, text="Internal Server Error"), "HTTP 500: Internal Server Error"),
    ],
)
async def test_ask_http_errors_become_tool_errors(response, expected):
    result = await call(server_with(handler=lambda r: response), "ask_papers", {"question": "BERT tasks?"})

    assert result.is_error
    assert expected in result.content[0].text


async def test_ask_api_down_names_the_fix():
    def refused(request):
        raise httpx.ConnectError("connection refused", request=request)

    result = await call(server_with(handler=refused), "ask_papers", {"question": "BERT tasks?"})

    assert result.is_error
    assert "not reachable" in result.content[0].text
    assert "uvicorn src.api:app" in result.content[0].text


async def test_ask_timeout_is_a_tool_error():
    def slow(request):
        raise httpx.ReadTimeout("timed out", request=request)

    result = await call(server_with(handler=slow), "ask_papers", {"question": "BERT tasks?"})

    assert result.is_error
    assert "did not answer within" in result.content[0].text


async def test_ask_malformed_success_body_is_an_error():
    result = await call(
        server_with(handler=lambda r: httpx.Response(200, json={"answer": "no sources"})),
        "ask_papers",
        {"question": "BERT tasks?"},
    )
    assert result.is_error


# --- Real transport ----------------------------------------------------------


async def test_server_speaks_mcp_over_stdio():
    """Launch src/mcp_server.py as a client would and list its tools.

    Listing needs no store and no API, so this runs anywhere the dependencies
    are installed.
    """
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(REPO_ROOT / "src" / "mcp_server.py")],
        cwd=str(REPO_ROOT),
        env={**os.environ},
    )
    async with Client(params) as client:
        names = {t.name for t in (await client.list_tools()).tools}

    assert names == {"list_papers", "search_papers", "ask_papers"}
