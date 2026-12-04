"""Tests for the query side (src/query.py) and the ingest cleaning (src/ingest.py).

Retrieval runs against a real, in-memory Chroma with LangChain's deterministic
fake embeddings: identical text gets an identical vector, so the exact-match
chunk must come back first at distance 0. That exercises the same Chroma calls
the pipeline makes, with no OpenAI key and no store on disk.
"""

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.runnables import RunnableLambda

import query
from ingest import chunk_documents, clean_documents

CHUNKS = [
    Document("Masked LM and next sentence prediction.", metadata={"source": "BERT.pdf", "page_label": "4"}),
    Document("A rank of one suffices for Wq and Wv.", metadata={"source": "LoRA.pdf", "page_label": "10"}),
    Document("Self-attention has constant path length.", metadata={"source": "Attention.pdf", "page_label": "6"}),
]


@pytest.fixture
def store():
    db = Chroma(
        collection_name="test",
        embedding_function=DeterministicFakeEmbedding(size=64),
    )
    db.add_documents(CHUNKS)
    yield db
    db.delete_collection()


# --- retrieval ------------------------------------------------------------------


def test_exact_text_is_the_nearest_hit(store):
    hits = store.similarity_search_with_score("A rank of one suffices for Wq and Wv.", k=2)

    top, distance = hits[0]
    assert top.metadata == {"source": "LoRA.pdf", "page_label": "10"}
    assert distance == pytest.approx(0.0, abs=1e-6)
    assert hits[1][1] > distance


def test_format_docs_prefixes_every_chunk_with_source_and_page():
    text = query.format_docs(CHUNKS[:2])
    assert text == (
        "[BERT.pdf p.4]\nMasked LM and next sentence prediction.\n\n"
        "[LoRA.pdf p.10]\nA rank of one suffices for Wq and Wv."
    )


def test_chain_sends_retrieved_context_and_question_to_the_model(store, monkeypatch):
    seen = []

    def fake_model(prompt):
        seen.append(prompt.to_string())
        return "A rank of one (LoRA.pdf p.10)."

    monkeypatch.setattr(query, "get_chat_model", lambda *a, **kw: RunnableLambda(fake_model))
    chain = query.build_chain(store, k=1)

    answer = chain.invoke("A rank of one suffices for Wq and Wv.")

    assert answer == "A rank of one (LoRA.pdf p.10)."
    prompt = seen[0]
    assert "Answer using ONLY the context below" in prompt
    assert "[LoRA.pdf p.10]\nA rank of one suffices for Wq and Wv." in prompt
    assert "BERT.pdf" not in prompt  # k=1: only the nearest chunk
    assert prompt.rstrip().endswith("Question: A rank of one suffices for Wq and Wv.")


def test_missing_store_raises_with_the_fix(tmp_path):
    with pytest.raises(FileNotFoundError, match="ingest.py"):
        query.load_vector_store(tmp_path / "no_such_store")


# --- ingest: cleaning and chunking ----------------------------------------------


def test_clean_expands_ligatures_and_rejoins_hyphenated_words():
    page = Document("ﬁne-tuning uses representa-\ntion learning", metadata={"source": "/abs/path/BERT.pdf", "page": 0})
    cleaned = clean_documents([page])[0]

    assert cleaned.page_content == "fine-tuning uses representation learning"
    assert cleaned.metadata == {"source": "BERT.pdf", "page": 0}


def test_clean_leaves_the_input_untouched():
    page = Document("ﬁne", metadata={"source": "/abs/BERT.pdf"})
    clean_documents([page])
    assert page.page_content == "ﬁne"
    assert page.metadata["source"] == "/abs/BERT.pdf"


def test_known_limitation_real_hyphens_across_lines_are_merged_too():
    # Documented in clean_documents: accepted, because a severed word embeds
    # near nothing while the merged compound still embeds near the right one.
    page = Document("task-\nspecific", metadata={"source": "x.pdf"})
    assert clean_documents([page])[0].page_content == "taskspecific"


def test_chunks_keep_page_metadata_and_respect_size():
    page = Document(("word " * 600).strip(), metadata={"source": "BERT.pdf", "page_label": "4"})
    chunks = chunk_documents([page], chunk_size=1000, chunk_overlap=150)

    assert len(chunks) > 1
    assert all(len(c.page_content) <= 1000 for c in chunks)
    assert all(c.metadata["source"] == "BERT.pdf" and c.metadata["page_label"] == "4" for c in chunks)
    # add_start_index: each chunk is traceable to its offset in the page.
    assert [c.metadata["start_index"] for c in chunks] == sorted(c.metadata["start_index"] for c in chunks)
