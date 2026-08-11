# 02 — Chunk size and retrieval depth: more context is not better retrieval

**Settings: chunk size 1000, overlap 150, k = 4.** Both were tuned before the
embedding model was, and both turned out to matter less — but the reasons they
failed are more specific than "it scored worse", and they are the reasons worth
keeping.

## Chunk size 1000, overlap 150

600 loses to 1000 even at a matched context budget, and the failure has a single
identifiable cause.

BERT's Figure 1 caption block — `E[CLS] E1 E[SEP]... NSP Mask LM` — is the only
place in the corpus that names its two pre-training objectives. The prose defers
to "Section 3.1"; the figure answers the question. Figure text has no paragraph
structure for a recursive splitter to respect, so at 600 characters it fragments
into pieces too sparse to retrieve. At 1000 it survives intact.

1500 tested no better than 1000. The parameter has a floor set by the largest
unstructured block that has to survive chunking, and above that floor it stops
buying anything.

## k = 4

k=6 returned near-duplicate chunks — the overlap between adjacent chunks means
consecutive hits often carry the same sentences.

k=7 sent 76% more context and scored no better. It still answered two questions
wrong, and the reason is the important part: **the wrong chunk was ranked first
in both cases.** Adding more chunks below a bad first hit does not fix a bad
first hit. The generator reads the context in order and anchors on what it sees
first.

This is why the embedding-model result in [01](01-embedding-model.md) beat every
depth setting. `k` adjusts how much of the ranking is passed on. It cannot
improve the ranking.

## What this rules out

A common instinct when a RAG answer is wrong is to raise `k` and enlarge the
chunks — both are one-line changes and both feel like they add information. On
this corpus, both were measured and neither addressed the failures. What
addressed them was a better ranking, which came from a better embedding.

Worth stating in the negative, because "we increased context and it got better"
is a claim that is very easy to make without a control.

---

[← back to the README](../README.md)
