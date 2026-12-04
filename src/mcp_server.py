"""Phase 11: an MCP server that exposes the RAG pipeline as tools for any agent.

    python src/mcp_server.py                 # stdio, for MCP clients
    npx @modelcontextprotocol/inspector python src/mcp_server.py

Three tools, chosen so an agent has something to choose between:

- `list_papers`   what is in the corpus - read from the store's metadata
- `search_papers` raw retrieval: chunks with document, page and distance
- `ask_papers`    a grounded answer, via the existing REST API (POST /ask)

`ask_papers` goes over HTTP on purpose rather than importing the chain. The API
already owns the store, the generator and the source handling; calling it keeps
one implementation of "answer a question" and makes the tool a real REST
integration. The API runs as its own process:

    uvicorn src.api:app            # default http://127.0.0.1:8000
    RAG_API_URL=http://host:port python src/mcp_server.py

The other two read Chroma directly: they need no generator, so routing them
through the API would add a hop and a dependency for nothing.

The tool descriptions are prompts, not documentation - an agent picks a tool
from its description alone, exactly as with TOOL_DESCRIPTION in agent.py. They
are part of what the evaluation measures, so change them deliberately.

Errors are raised as ToolError with a message an agent can act on ("start the
API with ..."), not as stack traces. MCP returns them to the client as a tool
result with isError set, so a failed call does not end the agent's turn.
"""

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent))

from query import DEFAULT_K, load_vector_store  # noqa: E402

API_URL = os.environ.get("RAG_API_URL", "http://127.0.0.1:8000")

# Generation takes ~1.5s on the default model (docs/07); slower providers and a
# cold first call take longer. Long enough not to cut off a real answer, short
# enough that an agent is not left waiting on an API that has hung.
API_TIMEOUT_S = float(os.environ.get("RAG_API_TIMEOUT", "60"))

# Same bounds as AskRequest.k in api.py, for the same reason: k is the knob a
# caller could use to run up the bill, and k=10 is already well past what was
# measured to help (README, "k").
K = Annotated[int, Field(ge=1, le=10, description="Chunks to retrieve, 1-10.")]


# --- Output models ----------------------------------------------------------
#
# Pydantic, like the verdicts in judge.py. MCPServer derives each tool's output
# schema from these, so a client sees the shape before it calls.


class Paper(BaseModel):
    file: str
    pages: int


class PaperList(BaseModel):
    papers: list[Paper]


class Chunk(BaseModel):
    document: str
    page: str
    # Squared L2 distance as Chroma returns it: lower is closer. Kept because it
    # makes a refusal checkable - corpus questions retrieve around 1.0-1.3,
    # out-of-corpus ones from ~1.6 upward (README, "Returning the distance").
    distance: float
    text: str


class SearchResult(BaseModel):
    query: str
    chunks: list[Chunk]


class Source(BaseModel):
    document: str
    page: str
    score: float


class Answer(BaseModel):
    """Mirrors AskResponse in api.py field for field."""

    answer: str
    sources: list[Source]
    retrieval_ms: int
    generation_ms: int


# --- Descriptions -----------------------------------------------------------

CORPUS = (
    "six machine learning papers: Attention Is All You Need, BERT, GPT-3 "
    "(Language Models are Few-Shot Learners), InstructGPT, LoRA, and "
    "Retrieval-Augmented Generation (Lewis et al.)"
)

LIST_DESCRIPTION = (
    f"List the papers in the corpus with their page counts. The corpus is {CORPUS}. "
    "Use this for questions about the corpus itself - which papers it contains, "
    "how many, how long - not about their content."
)

SEARCH_DESCRIPTION = (
    f"Retrieve raw passages from {CORPUS}. Returns chunks with document, page and "
    "distance (lower is closer; above about 1.6 the corpus likely does not cover "
    "the query). Use this to inspect evidence or gather passages to reason over "
    "yourself. For a finished answer with sources, use ask_papers instead."
)

ASK_DESCRIPTION = (
    f"Get a grounded answer from {CORPUS}, with sources taken from the retrieved "
    "chunks. Use this for any question about what these papers say, their "
    "methods, results or terminology. The answer says explicitly when the papers "
    "only partly answer the question or do not address it."
)


# --- Server -----------------------------------------------------------------


def build_server(
    store_factory: Callable[[], Any] = load_vector_store,
    api_url: str = API_URL,
    transport: httpx.AsyncBaseTransport | None = None,
) -> MCPServer:
    """Build the server. Arguments exist so tests can swap the store and HTTP.

    The store is opened lazily, on the first tool call that needs it, and then
    reused. Opening it at import would make the server fail before a client
    could even list its tools when chroma_db/ is missing - the clear error
    belongs in the tool call that needs the store.
    """
    server = MCPServer(
        name="rag-eval-lab",
        instructions=f"Tools for questions about {CORPUS}.",
    )
    cache: dict[str, Any] = {}

    def store():
        if "db" not in cache:
            try:
                cache["db"] = store_factory()
            except FileNotFoundError as exc:
                raise ToolError(
                    f"{exc} The vector store is built once with: python src/ingest.py"
                ) from exc
        return cache["db"]

    @server.tool(description=LIST_DESCRIPTION)
    def list_papers() -> PaperList:
        metadatas = store().get(include=["metadatas"])["metadatas"]
        pages: dict[str, int] = {}
        for meta in metadatas:
            pages[meta["source"]] = int(meta["total_pages"])
        return PaperList(
            papers=[Paper(file=name, pages=n) for name, n in sorted(pages.items())]
        )

    @server.tool(description=SEARCH_DESCRIPTION)
    async def search_papers(query: str, k: K = DEFAULT_K) -> SearchResult:
        hits = await store().asimilarity_search_with_score(query, k=k)
        return SearchResult(
            query=query,
            chunks=[
                Chunk(
                    document=doc.metadata["source"],
                    page=str(doc.metadata["page_label"]),
                    distance=round(float(score), 4),
                    text=doc.page_content,
                )
                for doc, score in hits
            ],
        )

    @server.tool(description=ASK_DESCRIPTION)
    async def ask_papers(question: str, k: K = DEFAULT_K) -> Answer:
        try:
            async with httpx.AsyncClient(
                base_url=api_url, timeout=API_TIMEOUT_S, transport=transport
            ) as client:
                response = await client.post("/ask", json={"question": question, "k": k})
        except httpx.TimeoutException as exc:
            raise ToolError(
                f"The RAG API at {api_url} did not answer within {API_TIMEOUT_S:.0f}s."
            ) from exc
        except httpx.TransportError as exc:
            raise ToolError(
                f"The RAG API at {api_url} is not reachable. "
                "Start it with: uvicorn src.api:app"
            ) from exc

        if response.is_error:
            # FastAPI puts the reason in "detail"; fall back to the raw body for
            # anything that is not FastAPI's JSON error shape.
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise ToolError(f"The RAG API returned HTTP {response.status_code}: {detail}")

        return Answer.model_validate(response.json())

    return server


server = build_server()

if __name__ == "__main__":
    server.run("stdio")
