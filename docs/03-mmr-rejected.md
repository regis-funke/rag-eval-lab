# 03 — MMR tested and rejected

**Result: Maximal Marginal Relevance has no useful operating point on this
corpus.** Plain similarity search is used instead. Kept as an option in
`preview()` so the comparison can be re-run.

A negative result, documented deliberately. MMR is standard advice for RAG
retrieval and appears in most LangChain tutorials as the better default, so
"we did not use it" needs evidence rather than an omission.

## What was measured

| `lambda_mult` | Behaviour |
|---|---|
| 0.5 | Evicted the chunk that answered the question, replacing it with unrelated material from two other papers |
| 0.8 | Byte-identical output to plain similarity search |

Nothing between those two produced a distinct, better result.

## Why it fails here

MMR rewards dissimilarity from what has already been selected. That is the right
objective when a query has several legitimate facets and the risk is returning
four near-copies of one of them — a survey question over a broad corpus, say.

It is the wrong objective when the answer lives in one place. On this corpus the
answering passage is usually a single dense region of a single paper, and the
chunks around it are its neighbours. Penalising a chunk *for resembling the best
hit* is, in that situation, penalising it for being relevant.

The near-duplicate problem MMR exists to solve is real here — it is exactly what
k=6 surfaced in [02](02-chunking-and-depth.md). But the fix that worked was
retrieving fewer chunks with a better embedding, not diversifying a weak ranking.

## The general form

Diversity-based reranking assumes the ranking is good enough that its main
defect is redundancy. When the defect is ordering rather than redundancy,
diversity makes it worse, because the top hit is the one thing every subsequent
selection is measured against.

Hybrid retrieval with BM25 and a cross-encoder reranker is a different proposal
and is not covered by this result — that changes the ranking rather than
diversifying it. It was measured in [14](14-hybrid-search.md): it widened the
candidate pool and did not improve the answers.

---

[← back to the README](../README.md)
