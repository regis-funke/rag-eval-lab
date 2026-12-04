"""Phase 11: the agent from agent.py, with its tools fetched over MCP.

    uvicorn src.api:app                # ask_papers needs the API; own terminal
    python src/agent_mcp.py            # four demo questions, tools over MCP

agent.py binds its one tool in code. Here the agent starts src/mcp_server.py as
a subprocess, asks it over stdio which tools it has, and calls them through the
protocol. Model, system prompt and temperature are imported from agent.py
unchanged, so a difference between the two agents is a difference in how the
tools arrive and which tools there are - nothing else.

**Why no langchain-mcp-adapters.** Checked on 2026-12-04: the current release
(0.3.2) requires `mcp<2.0.0`, and three of its imports no longer exist in mcp
2.3.0 (`mcp.server.fastmcp`, `mcp.shared.session`, `RequestContext`). The
adapter it would replace is the forty lines below: list the tools, wrap each in
a StructuredTool whose schema is the server's JSON schema, forward the call.

**Errors stay in the conversation.** A tool result with isError set becomes a
ToolException, which LangChain hands back to the model as the tool's output
("Error: The RAG API ... is not reachable"). The agent can then say so or try
another tool; a stack trace would end the turn.
"""

import asyncio
import json
import os
import sys
import time
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.tools import StructuredTool, ToolException
from mcp import Client, StdioServerParameters

sys.path.insert(0, str(Path(__file__).parent))

from agent import AGENT_MODEL, AGENT_PROVIDER, SYSTEM_PROMPT  # noqa: E402
from providers import get_chat_model  # noqa: E402
from tracing import callbacks, flush  # noqa: E402

SERVER_SCRIPT = Path(__file__).resolve().parent / "mcp_server.py"
REPO_ROOT = SERVER_SCRIPT.parent.parent


def server_params() -> StdioServerParameters:
    """How a client launches the server: the same command the README gives."""
    return StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
        cwd=str(REPO_ROOT),
        env={**os.environ},
    )


def _result_text(result) -> str:
    """What the model sees: the structured result as JSON, else the text parts."""
    if result.structured_content is not None:
        return json.dumps(result.structured_content, ensure_ascii=False)
    return "\n".join(getattr(part, "text", "") for part in result.content)


def to_langchain_tool(client: Client, tool) -> StructuredTool:
    """Wrap one MCP tool. Name, description and input schema pass through as is.

    The description is the server's, verbatim - it is what the agent chooses
    by, and rewording it on the client would make the evaluation measure the
    client's wording instead of the server's.
    """

    async def call(**arguments: Any) -> str:
        result = await client.call_tool(tool.name, arguments)
        text = _result_text(result)
        if result.is_error:
            raise ToolException(text)
        return text

    return StructuredTool.from_function(
        coroutine=call,
        name=tool.name,
        description=tool.description or "",
        args_schema=tool.input_schema,
        handle_tool_error=True,
    )


async def load_tools(client: Client, only: Iterable[str] | None = None) -> list[StructuredTool]:
    """All tools the server offers, or the named subset (for isolating a variable)."""
    tools = (await client.list_tools()).tools
    if only is not None:
        wanted = set(only)
        missing = wanted - {t.name for t in tools}
        if missing:
            raise ValueError(f"Server has no tool(s): {', '.join(sorted(missing))}")
        tools = [t for t in tools if t.name in wanted]
    return [to_langchain_tool(client, t) for t in tools]


def build_agent(tools: list[StructuredTool]):
    """agent.py's agent, with these tools instead of its in-code retriever."""
    return create_agent(
        model=get_chat_model(AGENT_PROVIDER, AGENT_MODEL, temperature=0),
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )


@asynccontextmanager
async def mcp_agent(only: Iterable[str] | None = None, params=None) -> AsyncIterator[Any]:
    """Start the server, connect, build the agent; stop the server on exit.

    One server process per session, not per question: that is how a desktop
    client uses an MCP server, and it keeps the store's cold start (about ten
    seconds on the first search, measured) out of every answer but the first.
    """
    async with Client(params or server_params()) as client:
        yield build_agent(await load_tools(client, only))


def tool_calls(messages) -> list[dict]:
    """Every tool call the agent made, in order, with its arguments."""
    return [
        {"tool": call["name"], "args": call["args"]}
        for message in messages
        for call in (getattr(message, "tool_calls", None) or [])
    ]


def token_usage(messages) -> dict:
    """The agent model's own tokens. Not included: what ask_papers spends behind
    the API on its generator - that cost is real but invisible from here."""
    used = [getattr(m, "usage_metadata", None) or {} for m in messages]
    return {
        "input_tokens": sum(u.get("input_tokens", 0) for u in used),
        "output_tokens": sum(u.get("output_tokens", 0) for u in used),
    }


async def run_agent(agent, question: str, label: str = "agent-mcp") -> dict:
    """Same record as agent.run_agent, plus the tool names and token counts."""
    start = time.perf_counter()
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": question}]},
        config={
            "callbacks": callbacks(),
            "run_name": label,
            "tags": [label, AGENT_PROVIDER],
            "metadata": {"provider": AGENT_PROVIDER, "model": AGENT_MODEL},
        },
    )
    messages = result["messages"]
    return {
        "answer": messages[-1].content,
        "tool_calls": tool_calls(messages),
        "seconds": time.perf_counter() - start,
        **token_usage(messages),
    }


async def main():
    questions = [
        "Hi, how are you?",
        "Which papers are in the collection, and which one is the longest?",
        "What rank does the LoRA paper find sufficient for adapting Wq and Wv?",
        "What is the capital of Portugal?",
    ]
    async with mcp_agent() as agent:
        for question in questions:
            result = await run_agent(agent, question)
            print("=" * 72)
            print(f"Q: {question}  ({result['seconds']:.1f}s)")
            for call in result["tool_calls"]:
                print(f"    {call['tool']}({json.dumps(call['args'])})")
            print(f"    {result['answer']}\n")
    flush()


if __name__ == "__main__":
    asyncio.run(main())
