"""Hybrid retrieval: BM25 next to the vector search, fused, optionally reranked.

Three modes, one interface (`Retriever.search(query, k)`), so the eval harness
and the judges' context rebuild call the same code:

- `vector`: plain similarity search, the baseline every docs page measured.
- `hybrid`: the top CANDIDATES of the vector search and of BM25, fused by
  Reciprocal Rank Fusion, cut to k.
- `hybrid-rerank`: the same fused list; its first RERANK_N candidates are
  re-scored by a cross-encoder that reads question and chunk together, cut to k.

`vector-rerank` (vector candidates, cross-encoder, no BM25) exists only for the
retrieval-only measurement in docs/14, to tell the reranker's share from the
fusion's.

**Why BM25 at all.** docs/06 lists "a single query vector skews to one
document" as a known limitation. One vector for a question naming two topics
lands nearest one of them. BM25 scores every query term on its own, so a chunk
that shares rare terms with the question ("Wq", "WordPiece", "BooksCorpus")
can surface even when the embedding ranks it low.

**Why RRF.** BM25 scores and cosine distances live on different scales, and
normalising them is a tuning problem of its own. RRF uses ranks only:
score = sum over lists of 1 / (RRF_K + rank). RRF_K = 60 is the constant from
the original paper (Cormack et al., 2009) and was not tuned here; ten questions
cannot tune it without fitting them.

**Why a cross-encoder.** Both first-stage retrievers score question and chunk
separately. A cross-encoder reads them as one input and is far slower, so it
only sees a short candidate list. The model is ms-marco-MiniLM-L-6-v2, the
small standard choice, run on CPU so the scores do not depend on the machine's
GPU backend.

The reranker needs `sentence-transformers` (requirements-rerank.txt), which is
optional: importing this module does not need it, and the tests pass a fake
scorer.
"""

import re
from functools import lru_cache

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

MODES = ("vector", "hybrid", "hybrid-rerank")
DIAGNOSTIC_MODES = ("vector-rerank",)

# How many candidates each first-stage retriever contributes. Twenty is five
# times the final k: enough room for a chunk the vector search ranks 5th-20th
# to be rescued, small enough that the reranker stays well under a second.
CANDIDATES = 20
RRF_K = 60
RERANK_N = 20
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_TOKEN = re.compile(r"\w+")


def tokenize(text):
    """Lowercased word tokens. No stemming and no stop-word list: BM25's IDF
    already discounts words that occur everywhere, and a stemmer would merge
    terms such as "attention"/"attend" that the papers keep apart."""
    return _TOKEN.findall(text.lower())


def chunk_key(doc):
    """Identity of a chunk across retrievers.

    Source, PDF page and character offset. The page label alone is not unique:
    BERT restarts its labels in the appendix, so "p.3" names two pages.
    """
    m = doc.metadata
    return (m.get("source"), m.get("page"), m.get("start_index"), doc.page_content[:50])


class BM25Index:
    """BM25 over every chunk in the store. Built in memory from the store's
    own text, so lexical and vector search always see the same chunks."""

    def __init__(self, docs):
        if not docs:
            raise ValueError("BM25Index needs at least one chunk.")
        self.docs = list(docs)
        self._bm25 = BM25Okapi([tokenize(d.page_content) for d in self.docs])

    @classmethod
    def from_store(cls, db):
        got = db.get(include=["documents", "metadatas"])
        docs = [
            Document(page_content=text, metadata=meta)
            for text, meta in zip(got["documents"], got["metadatas"], strict=True)
        ]
        # The store's own order is an implementation detail; sorting makes the
        # tie-breaking below reproducible across store rebuilds.
        docs.sort(key=chunk_key)
        return cls(docs)

    def search(self, query, n):
        """The n best chunks by BM25, best first. Chunks sharing no term with
        the query (score 0) are never returned: they carry no lexical signal,
        and padding the list with them would hand RRF arbitrary ranks."""
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [self.docs[i] for i in order[:n] if scores[i] > 0]


def rrf(rankings, k=RRF_K):
    """Reciprocal Rank Fusion of several best-first lists of documents.

    Ties keep the order in which the chunk was first seen, walking the lists in
    the order given. With the vector list first, a tie resolves toward the
    baseline's ranking.
    """
    scores, first_seen, docs = {}, {}, {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            key = chunk_key(doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            if key not in first_seen:
                first_seen[key] = len(first_seen)
                docs[key] = doc
    order = sorted(scores, key=lambda key: (-scores[key], first_seen[key]))
    return [docs[key] for key in order]


@lru_cache(maxsize=2)
def cross_encoder(model_name=RERANK_MODEL):
    """Load the cross-encoder once per process. Imported lazily: the
    dependency is optional and heavy (torch)."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise SystemExit(
            "Reranking needs sentence-transformers: "
            "pip install -r requirements-rerank.txt"
        ) from exc
    model = CrossEncoder(model_name, device="cpu")

    def score(query, texts):
        return [float(s) for s in model.predict([(query, t) for t in texts])]

    return score


def rerank(query, docs, k, scorer):
    """Re-order docs by the scorer's relevance and keep the best k.
    Stable: equal scores keep the incoming order."""
    scores = scorer(query, [d.page_content for d in docs])
    order = sorted(range(len(docs)), key=lambda i: (-scores[i], i))
    return [docs[i] for i in order[:k]]


class Retriever:
    """One retrieval mode over one store. `search(query, k)` returns the k
    chunks the generator will see, best first."""

    def __init__(self, db, mode="vector", candidates=CANDIDATES, rerank_n=RERANK_N,
                 scorer=None, bm25=None):
        if mode not in MODES + DIAGNOSTIC_MODES:
            raise ValueError(f"Unknown retrieval mode {mode!r}; one of {MODES}.")
        self.db = db
        self.mode = mode
        self.candidates = candidates
        self.rerank_n = rerank_n
        self._scorer = scorer
        self._bm25 = bm25

    @property
    def bm25(self):
        if self._bm25 is None:
            self._bm25 = BM25Index.from_store(self.db)
        return self._bm25

    @property
    def scorer(self):
        if self._scorer is None:
            self._scorer = cross_encoder()
        return self._scorer

    def candidates_for(self, query):
        """The list the final cut is taken from, before reranking."""
        if self.mode == "vector":
            return self.db.similarity_search(query, k=self.candidates)
        vec = self.db.similarity_search(query, k=self.candidates)
        if self.mode == "vector-rerank":
            return vec
        return rrf([vec, self.bm25.search(query, self.candidates)])

    def search(self, query, k):
        if self.mode == "vector":
            # Exactly the baseline call, so a vector run reproduces the
            # reports that were hand-graded.
            return self.db.similarity_search(query, k=k)
        pool = self.candidates_for(query)
        if self.mode == "hybrid":
            return pool[:k]
        return rerank(query, pool[: self.rerank_n], k, self.scorer)
