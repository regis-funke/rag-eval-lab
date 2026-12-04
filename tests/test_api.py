"""Tests for POST /ask and GET /health in src/api.py.

The lifespan handler, which opens the real store and builds the real chain, is
bypassed: the TestClient is used without a `with` block, so startup does not
run, and `api.state` is filled with fakes instead. One test runs the lifespan on
purpose, to check that a missing store fails at startup and not on the first
request.

What is pinned down here is the API contract the README promises: sources come
from retrieval metadata, never from the answer text; `k` is bounded; an empty
retrieval is a 503, not an empty answer.
"""

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

import api


class FakeStore:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    async def asimilarity_search_with_score(self, query, k):
        self.calls.append((query, k))
        return self.hits[:k]


class FakeChain:
    """Records what the prompt would receive; answers with a fixed string."""

    def __init__(self, answer):
        self.answer = answer
        self.inputs = []

    async def ainvoke(self, inputs, config=None):
        self.inputs.append(inputs)
        return self.answer


HITS = [
    (Document("MLM and NSP.", metadata={"source": "BERT.pdf", "page_label": 3}), 0.61812),
    (Document("Rank r=1 suffices.", metadata={"source": "LoRA.pdf", "page_label": "10"}), 0.9),
]


@pytest.fixture
def client(monkeypatch):
    store, chain = FakeStore(HITS), FakeChain("MLM and NSP (source: BERT.pdf p.4).")
    monkeypatch.setattr(api, "state", {"db": store, "chain": chain, "vectors": 872})
    return TestClient(api.app), store, chain


def test_sources_come_from_retrieval_not_from_the_answer(client):
    http, _, _ = client
    body = http.post("/ask", json={"question": "What are BERT's two tasks?", "k": 2}).json()

    # The answer cites p.4; retrieval returned p.3. The API reports retrieval.
    assert body["answer"].endswith("BERT.pdf p.4).")
    assert body["sources"] == [
        {"document": "BERT.pdf", "page": "3", "score": 0.6181},
        {"document": "LoRA.pdf", "page": "10", "score": 0.9},
    ]
    assert body["retrieval_ms"] >= 0 and body["generation_ms"] >= 0


def test_prompt_gets_chunks_with_their_citation_headers(client):
    http, store, chain = client
    http.post("/ask", json={"question": "What are BERT's two tasks?", "k": 1})

    assert store.calls == [("What are BERT's two tasks?", 1)]
    assert chain.inputs[0]["context"] == "[BERT.pdf p.3]\nMLM and NSP."
    assert chain.inputs[0]["question"] == "What are BERT's two tasks?"


def test_k_defaults_to_four(client):
    http, store, _ = client
    http.post("/ask", json={"question": "What is LoRA?"})
    assert store.calls[0][1] == 4


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "What is LoRA?", "k": 0},
        {"question": "What is LoRA?", "k": 11},
        {"question": "hi"},  # below min_length
        {"k": 4},
    ],
)
def test_invalid_requests_are_rejected_before_retrieval(client, payload):
    http, store, _ = client
    assert http.post("/ask", json=payload).status_code == 422
    assert store.calls == []


def test_empty_retrieval_is_503_not_an_empty_answer(monkeypatch):
    chain = FakeChain("unused")
    monkeypatch.setattr(api, "state", {"db": FakeStore([]), "chain": chain, "vectors": 0})
    response = TestClient(api.app).post("/ask", json={"question": "What is LoRA?"})

    assert response.status_code == 503
    assert chain.inputs == []


def test_health_reports_store_and_backend(client):
    http, _, _ = client
    body = http.get("/health").json()
    assert body["status"] == "ok"
    assert body["vectors"] == 872
    assert (body["provider"], body["model"]) == (api.PROVIDER, api.MODEL)


def test_missing_store_fails_at_startup(monkeypatch):
    def no_store():
        raise FileNotFoundError("No store at chroma_db. Run ingest.py first.")

    monkeypatch.setattr(api, "load_vector_store", no_store)
    with pytest.raises(FileNotFoundError, match="ingest.py"):
        with TestClient(api.app):
            pass
