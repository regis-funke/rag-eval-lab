"""Tests for the thin MCP client in src/agent_mcp.py.

The server runs in memory with the fake store and mocked API from
test_mcp_server, so these need no key, store or running API. What is checked is
the adapter: that the agent gets the server's tools unchanged, that results
arrive as the JSON the server produced, and that a tool error reaches the model
as text instead of ending its turn.
"""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from mcp import Client

from agent_mcp import load_tools, token_usage, tool_calls
from test_mcp_server import server_with

pytestmark = pytest.mark.anyio


async def test_tools_pass_through_unchanged():
    server = server_with()
    async with Client(server) as client:
        listed = {t.name: t for t in (await client.list_tools()).tools}
        tools = {t.name: t for t in await load_tools(client)}

    assert set(tools) == {"list_papers", "search_papers", "ask_papers"}
    for name, tool in tools.items():
        # Verbatim: the description is what the agent chooses by.
        assert tool.description == listed[name].description
        assert tool.args_schema == listed[name].input_schema


async def test_result_reaches_the_model_as_the_servers_json():
    async with Client(server_with()) as client:
        search = {t.name: t for t in await load_tools(client)}["search_papers"]
        text = await search.ainvoke({"query": "rank", "k": 1})

    chunks = json.loads(text)["chunks"]
    assert [(c["document"], c["page"]) for c in chunks] == [("LoRA.pdf", "7")]


async def test_tool_error_comes_back_as_text_not_exception():
    # k=11 passes the client (a JSON-schema dict is not validated locally) and
    # is rejected by the server; the model must see why.
    async with Client(server_with()) as client:
        search = {t.name: t for t in await load_tools(client)}["search_papers"]
        text = await search.ainvoke({"query": "rank", "k": 11})

    assert "less than or equal to 10" in text


async def test_api_down_message_reaches_the_model():
    def refuse(request):
        import httpx

        raise httpx.ConnectError("refused", request=request)

    async with Client(server_with(handler=refuse)) as client:
        ask = {t.name: t for t in await load_tools(client)}["ask_papers"]
        text = await ask.ainvoke({"question": "What is LoRA?"})

    assert "uvicorn src.api:app" in text


async def test_subset_and_unknown_tool():
    async with Client(server_with()) as client:
        only = await load_tools(client, only=["search_papers"])
        assert [t.name for t in only] == ["search_papers"]
        with pytest.raises(ValueError, match="no_such_tool"):
            await load_tools(client, only=["no_such_tool"])


def test_tool_calls_and_tokens_read_from_messages():
    messages = [
        HumanMessage("q"),
        AIMessage(
            "",
            tool_calls=[{"name": "list_papers", "args": {}, "id": "1"}],
            usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
        ),
        ToolMessage("{}", tool_call_id="1"),
        AIMessage(
            "six papers",
            usage_metadata={"input_tokens": 150, "output_tokens": 20, "total_tokens": 170},
        ),
    ]

    assert tool_calls(messages) == [{"tool": "list_papers", "args": {}}]
    assert token_usage(messages) == {"input_tokens": 250, "output_tokens": 30}
