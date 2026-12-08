"""Tests for hybrid retrieval (src/hybrid.py) and its measurement (docs/14).

No key, no store, no cross-encoder: Chroma runs in memory with LangChain's
deterministic fake embeddings, and the reranker is a fake scorer. What is
pinned is the logic the docs/14 numbers rest on: BM25 ranking, Reciprocal Rank
Fusion, the reranker's cut, chunk identity across BERT's repeated page labels,
the gold-file parser and the page- versus chunk-level scoring.
"""

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

import evaluate
import hybrid
import judge
from evaluate_hybrid import CONFIGS, answers, load_gold, on_page, score


def doc(text, source="BERT.pdf", page=0, start=0):
    return Document(text, metadata={"source": source, "page": page,
                                    "page_label": str(page + 1), "start_index": start})


CHUNKS = [
    doc("We mask 15% of all WordPiece tokens in each sequence.", page=3),
    doc("BERT uses 80% MASK, 10% random and 10% unchanged tokens.", page=15),
    doc("A rank as small as one suffices for Wq and Wv.", "LORA.pdf", page=9),
    doc("Self-attention has constant maximum path length.", "attention.pdf", page=5),
]


class RankedStore:
    """A store whose vector ranking is fixed by the test, so a case where the
    embedding misses and BM25 hits can be built on purpose. Fake embeddings
    are hashes and rank near-arbitrarily for any text but an exact match."""

    def __init__(self, ranking):
        self.ranking = ranking

    def similarity_search(self, query, k):
        return self.ranking[:k]

    def get(self, include):
        return {"documents": [d.page_content for d in self.ranking],
                "metadatas": [d.metadata for d in self.ranking]}


def keys(docs):
    return [hybrid.chunk_key(d) for d in docs]


# The vector search ranks the WordPiece chunk last.
MISSES = RankedStore([CHUNKS[3], CHUNKS[2], CHUNKS[1], CHUNKS[0]])
QUERY = "fraction of WordPiece tokens masked"


@pytest.fixture
def store():
    db = Chroma(collection_name="hybrid-test",
                embedding_function=DeterministicFakeEmbedding(size=64))
    db.add_documents(CHUNKS)
    yield db
    db.delete_collection()


# --- building blocks ------------------------------------------------------------


def test_tokenize_lowercases_and_keeps_numbers():
    assert hybrid.tokenize("BERT masks 15% of WordPiece-tokens") == [
        "bert", "masks", "15", "of", "wordpiece", "tokens"]


def test_bm25_ranks_the_rare_term_first_and_drops_non_matches():
    index = hybrid.BM25Index(CHUNKS)
    hits = index.search("Wq Wv rank", n=4)
    assert hits[0].metadata["source"] == "LORA.pdf"
    # Chunks that share no term with the query carry no lexical signal.
    assert all("attention" not in d.metadata["source"] for d in hits)


def test_bm25_needs_chunks():
    with pytest.raises(ValueError):
        hybrid.BM25Index([])


def test_rrf_rewards_agreement_between_lists():
    a, b, c = CHUNKS[:3]
    fused = hybrid.rrf([[a, b, c], [c, b]])
    # b is 2nd in both lists, c is 3rd and 1st: c wins, then b, then a.
    assert fused == [c, b, a]


def test_rrf_ties_keep_first_seen_order_and_dedupe():
    a, b = CHUNKS[:2]
    fused = hybrid.rrf([[a], [b]])
    assert fused == [a, b]
    assert hybrid.rrf([[a, b], [a, b]]) == [a, b]


def test_chunk_key_separates_pages_with_the_same_label():
    # BERT's appendix restarts its page labels: p.3 names pdf pages 3 and 14.
    body = doc("same text", page=2)
    appendix = doc("same text", page=13)
    appendix.metadata["page_label"] = body.metadata["page_label"]
    assert hybrid.chunk_key(body) != hybrid.chunk_key(appendix)
    assert len(hybrid.rrf([[body], [appendix]])) == 2


def test_rerank_orders_by_score_and_is_stable():
    def scorer(query, texts):
        return [1.0 if "LoRA" in t or "Wq" in t else 0.0 for t in texts]

    a, b, c = CHUNKS[:3]
    assert hybrid.rerank("q", [a, b, c], 2, scorer) == [c, a]


# --- the retriever over a real (in-memory) Chroma -------------------------------


def test_vector_mode_is_exactly_the_baseline_call(store):
    r = hybrid.Retriever(store, "vector")
    query = CHUNKS[2].page_content
    assert r.search(query, 2) == store.similarity_search(query, k=2)


def test_hybrid_adds_a_lexical_match_the_vector_search_misses():
    vector = hybrid.Retriever(MISSES, "vector").search(QUERY, 2)
    fused = hybrid.Retriever(MISSES, "hybrid", candidates=4).search(QUERY, 2)
    assert keys(vector) == keys([CHUNKS[3], CHUNKS[2]])
    # BM25 returns only the WordPiece chunk: "tokens" is in half the chunks, so
    # its IDF is zero. RRF then adds that chunk's two ranks (BM25 1st, vector
    # 4th) and it overtakes the vector list's first chunk, which has one rank.
    assert keys(fused) == keys([CHUNKS[0], CHUNKS[3]])


def test_rerank_mode_uses_the_scorer_on_the_fused_pool(store):
    seen = []

    def scorer(query, texts):
        seen.append(len(texts))
        return [1.0 if "80%" in t else 0.0 for t in texts]

    r = hybrid.Retriever(store, "hybrid-rerank", candidates=4, rerank_n=3, scorer=scorer)
    top = r.search("BERT MASK tokens", 1)
    assert top[0] is not None and "80%" in top[0].page_content
    assert seen == [3]  # only the first rerank_n fused candidates are scored


def test_unknown_mode_is_rejected(store):
    with pytest.raises(ValueError, match="Unknown retrieval mode"):
        hybrid.Retriever(store, "bm25-only")


# --- the measurement: gold file and scoring -------------------------------------


def test_gold_file_parses_with_patterns_and_question_text():
    gold = load_gold()
    assert sorted(gold) == sorted([f"Q{i}" for i in range(1, 9)] + [f"X{i}" for i in range(1, 6)])
    assert gold["Q4"]["text"] == "What proportion of tokens does BERT mask during pre-training?"
    assert all(len(gold[x]["evidence"]) == 2 for x in ("Q5", "Q6", "X1", "X2", "X3", "X4", "X5"))
    assert all(p["pattern"] for g in gold.values() for p in g["evidence"])


def test_gold_line_without_a_pattern_is_rejected(tmp_path):
    path = tmp_path / "gold.md"
    path.write_text("## Q1\n\n- bert · 4 — no pattern\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no /pattern/"):
        load_gold(path, questions=[{"id": "Q1", "text": "?"}])


def test_page_hit_is_not_a_chunk_hit_when_the_chunk_does_not_answer():
    piece = {"doc": "bert", "pages": [4], "pattern": "15% of all WordPiece"}
    answering = doc("We mask 15% of all WordPiece tokens.", source="BERT- x.pdf", page=3)
    neighbour = doc("Task #2: Next Sentence Prediction", source="BERT- x.pdf", page=3)
    assert on_page(neighbour, piece) and not answers(neighbour, piece)
    assert answers(answering, piece)

    s = score([neighbour], [piece])
    assert s["all_pages"] and not s["all_chunks"] and s["first_rank"] is None
    s = score([neighbour, answering], [piece], pool=[answering])
    assert s["all_chunks"] and s["first_rank"] == 2 and s["in_pool"]


def test_two_document_question_needs_both_pieces():
    pieces = [{"doc": "bert", "pages": [4], "pattern": "15%"},
              {"doc": "lora", "pages": [10], "pattern": "rank"}]
    lora = doc("a rank as small as one", source="LORA- x.pdf", page=9)
    s = score([lora, lora], pieces)
    assert s["chunks_found"] == 1 and not s["all_chunks"] and not s["all_docs"]


# --- the report round trip: harness writes, judge reads -------------------------


def test_report_with_retrieval_modes_parses_back_for_the_judge(tmp_path):
    questions = [{"id": "Q1", "category": "c", "text": "What is it?"}]
    result = {"answer": "It. [x.pdf p.1]", "sources": ["x.pdf p.1"], "retrieval_s": 0.1,
              "generation_s": 0.2, "context_chars": 10, "usd": 0.0002}
    results = {c["name"]: [dict(result)] for c in CONFIGS}

    path = evaluate.write_report(questions, results, configs=CONFIGS, results_dir=tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "| retrieval |" in text and "generator cost" in text

    configs, items, _ = judge.parse_report(path)
    assert {n: c["retrieval"] for n, c in configs.items()} == {
        "vector": "vector", "hybrid": "hybrid", "hybrid-rerank": "hybrid-rerank"}
    assert len(items) == 3


def test_old_reports_keep_their_table_and_cost_columns(tmp_path):
    configs = [dict(evaluate.CONFIGS[0])]
    result = {"answer": "a", "sources": ["s"], "retrieval_s": 0.1, "generation_s": 0.2,
              "context_chars": 10}
    path = evaluate.write_report([{"id": "Q1", "category": "c", "text": "q?"}],
                                 {configs[0]["name"]: [result]}, configs=configs,
                                 results_dir=tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "| name | chunk | overlap | embedding | k | generator |\n" in text
    assert "generator cost" not in text


def test_judge_rebuilds_hybrid_context_with_the_same_mode(monkeypatch):
    monkeypatch.setattr(judge, "get_store", lambda *a: MISSES)
    config = {"chunk_size": 1000, "chunk_overlap": 150, "embedding": "e", "k": 2,
              "retrieval": "hybrid"}
    expected = hybrid.Retriever(MISSES, "hybrid").search(QUERY, 2)
    recorded = [f"{d.metadata['source']} p.{d.metadata['page_label']}" for d in expected]

    assert keys(judge.rebuild_docs(QUERY, config, recorded)) == keys(expected)
    # The same answer judged as if it were a vector run: the context differs,
    # and the judge stops instead of grading against chunks it never saw.
    with pytest.raises(SystemExit, match="no longer reproduces"):
        judge.rebuild_docs(QUERY, {**config, "retrieval": "vector"}, recorded)
