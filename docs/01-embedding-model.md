# 01 — Embedding model: the variable that mattered most

**Result: `text-embedding-3-small` → `-large` took the eval score from 6/10 to
9/10.** Larger than any gain from chunk size or retrieval depth, both of which
had absorbed far more tuning effort.

Measured on the ten-question eval set in [`../evals/eval_questions.md`](../evals/eval_questions.md),
with expected answers verified against the source PDFs. Full answers per
configuration are in [`../evals/results/`](https://github.com/regis-funke/rag-eval-lab/tree/main/evals/results).

| Configuration | Score | as first graded |
|---|---|---|
| 1000/150, k=4, `-small` | 6 / 10 | 7 / 10 |
| 1500/200, k=4, `-small` | 6 / 10 | 7 / 10 |
| 1000/150, k=7, `-small` | 7 / 10 | 8 / 10 |
| **1000/150, k=4, `-large`** | **9 / 10** | 10 / 10 |

*Corrected December 2026:* Q8 was first graded pass in every configuration,
but every answer drops the caveat the question tests ("adapting Wq alone needs a
larger r"), so by the rubric each is partial. Every score drops by one; the gap
and the ranking do not change ([15 — Ragas](15-ragas.md), where the
omission was found).

## Why it is the interesting result

It fixed both failures that chunk size and `k` could not, while generating from
*less* context than k=7 — 3,644 characters against 6,250 — and cost about two
cents more to build the index.

The order in which the variables got attention was almost exactly inverted
against the order in which they mattered. Chunk size and `k` are the parameters
a RAG tutorial tells you to tune, so they were tuned first and hardest. The
embedding model is a one-line change that looks like a procurement decision
rather than an engineering one, so it was left at the default until the sweep
made it obvious.

That is the transferable lesson, and it is not about embeddings: the parameters
that feel tunable attract effort out of proportion to their leverage. The sweep
is what corrected it, which is the argument for having one at all.

## What it did to a query that had already been diagnosed

A deliberately vague question — *what problem does attention solve?* — had
previously ranked the paper's title and author block above the passage that
answered it, with a 3.2% relative spread across the top four hits. That is an
ordering barely distinguishable from noise.

Re-run unchanged against the `-large` store, the answering chunk ranks **first**,
the spread widens to 7.4%, and the title block does not appear. See
[06 — two conclusions I had to revise](06-revised-conclusions.md) for what that
did to the original diagnosis, which was that the query was the problem.

## Cost

Rebuilding the index with `-large` is a one-off of a few cents on this corpus
(872 chunks). Query-time cost is unchanged — the embedding of the question is
negligible next to generation. There was no operational reason not to do it, and
no measurement that would have surfaced it either, until the sweep ran.

---

[← back to the README](../README.md)
