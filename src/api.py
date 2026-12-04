"""FastAPI wrapper: POST a question, get a grounded answer and its sources.

    uvicorn src.api:app --reload
    open http://127.0.0.1:8000/docs

The vector store and the LLM client are created once at startup, not per
request. Opening the store re-reads it from disk and constructing the client
re-reads configuration; doing either inside the handler would add that cost to
every call for no benefit.

Sources are built from the retrieved documents' metadata, never parsed out of
the model's answer text. The eval runs showed the model dropping page numbers
and, once, inventing the range "p.2-3" by merging two chunks - fine for a human
reader, useless as an API contract. Retrieval already knows exactly which
chunks it returned, so the API reports those.

The handler is async. A sync `def` would not be wrong - FastAPI runs those in a
worker thread pool - but each in-flight request then pins a thread for the
~1.5s the model takes to answer, and the pool size (40 by default) becomes the
concurrency ceiling. `await` parks the request on the event loop instead, where
a generation in flight costs nothing while it waits: the ceiling moves from a
thread count to the OpenAI rate limit, which is where it belongs. Measured
under concurrent load in docs/07-async-serving.md.
"""

import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent))

from providers import describe, get_chat_model  # noqa: E402
from query import (  # noqa: E402
    DEFAULT_K,
    LLM_MODEL,
    LLM_PROVIDER,
    PROMPT,
    format_docs,
    load_vector_store,
)
from tracing import callbacks  # noqa: E402
from tracing import enabled as tracing_enabled  # noqa: E402

# The running service can be pointed at another backend without a code change:
#
#     LLM_PROVIDER=bedrock LLM_MODEL=<console id> uvicorn src.api:app
#
# Defaults are the measured OpenAI pair, so an unset environment behaves exactly
# as before. Both are read once, at import, and reported by /health - a service
# whose backend is invisible is one nobody can debug.
PROVIDER = os.environ.get("LLM_PROVIDER", LLM_PROVIDER)
MODEL = os.environ.get("LLM_MODEL", LLM_MODEL)

# Populated at startup by the lifespan handler below.
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the store and build the chain once, before the first request.

    A missing store raises here rather than on the first call, so the failure
    shows up at startup with a clear message instead of as a 500 later.
    """
    db = load_vector_store()
    state["db"] = db
    # get_chat_model raises here on missing credentials for the selected
    # provider, so a misconfigured backend fails at startup rather than as a
    # 500 on the first question.
    state["chain"] = (
        PROMPT
        | get_chat_model(PROVIDER, MODEL, temperature=0)
        | StrOutputParser()
    )
    state["vectors"] = db._collection.count()
    print(f"Loaded {state['vectors']} vectors · generator {describe(PROVIDER, MODEL)}")
    yield
    state.clear()


app = FastAPI(
    title="RAG over ML papers",
    description="Ask a question; get an answer grounded in the indexed papers, "
    "or an explicit refusal when they do not contain it.",
    version="1.0.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(
        ..., min_length=3, examples=["What are BERT's two pre-training tasks?"]
    )
    # Bounded rather than free: k is what the caller could use to run up a bill,
    # since every extra chunk is context sent to the model.
    k: int = Field(DEFAULT_K, ge=1, le=10, description="Chunks to retrieve.")


class Source(BaseModel):
    document: str
    page: str
    # Distance from the query vector, squared L2 as Chroma returns it: lower is
    # closer. Exposed because a caller judging whether to trust an answer wants
    # to see how well the retrieval actually matched.
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    retrieval_ms: int
    generation_ms: int


@app.get("/health")
def health():
    """Liveness plus the two facts worth checking: store loaded, which backend."""
    return {
        "status": "ok",
        "vectors": state.get("vectors", 0),
        "provider": PROVIDER,
        "model": MODEL,
        "tracing": tracing_enabled(),
    }


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    db, chain = state["db"], state["chain"]

    # Both awaits below release the event loop while I/O is in flight, so a
    # second request proceeds while the first is waiting on the model. The
    # timers still measure this request's own wait, same as the sync version.
    start = time.perf_counter()
    hits = await db.asimilarity_search_with_score(request.question, k=request.k)
    retrieval_ms = int((time.perf_counter() - start) * 1000)

    if not hits:
        raise HTTPException(status_code=503, detail="Vector store returned no results.")

    docs = [doc for doc, _ in hits]

    start = time.perf_counter()
    answer = await chain.ainvoke(
        {"context": format_docs(docs), "question": request.question},
        # Tracing is per request rather than baked into the chain at startup,
        # so the trace carries this call's own k and provider. callbacks() is
        # an empty list when Langfuse is unconfigured, which is the default.
        config={
            "callbacks": callbacks(),
            "run_name": "api:/ask",
            "tags": ["api", PROVIDER],
            "metadata": {"provider": PROVIDER, "model": MODEL, "k": request.k},
        },
    )
    generation_ms = int((time.perf_counter() - start) * 1000)

    return AskResponse(
        answer=answer,
        sources=[
            Source(
                document=doc.metadata["source"],
                page=str(doc.metadata["page_label"]),
                score=round(float(score), 4),
            )
            for doc, score in hits
        ],
        retrieval_ms=retrieval_ms,
        generation_ms=generation_ms,
    )
