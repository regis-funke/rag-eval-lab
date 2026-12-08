# 14 — Hybrid search and reranking: more candidates, not better answers

**Decision: vector search stays the default. BM25 fused with the vector search
by Reciprocal Rank Fusion did what docs/06 hoped it would at the candidate
stage. For questions that need two documents, the answering chunks were in the
candidate pool for 5 of 6 questions instead of 2 of 6. But the four chunks the
model sees covered both documents no more often than before: 2 of 6. On the
ten-question eval set, hybrid lost one answer (8 passes against 9). A
cross-encoder reranker on top lost two (7 against 9). It pushed out the chunk
that states BERT's 15% masking rate, and the model answered with the 80/10/10
split instead. A second, larger reranker did worse on the eval set. Generator
cost per answer was the same in all three variants. Reranking added about
0.4 s of retrieval latency with the small model and 1.7 s with the larger
one.**

```bash
pip install -r requirements-rerank.txt             # optional: torch + cross-encoder
python src/evaluate_hybrid.py --check-gold         # every gold pattern matches a chunk
python src/evaluate_hybrid.py --retrieval-only     # four modes, no LLM, ~10 s
python src/evaluate_hybrid.py --retrieval-only --rerank-model BAAI/bge-reranker-base --suffix bge
python src/evaluate_hybrid.py                      # plus 30 answers, ~$0.01
python src/judge.py evals/results/eval_2026-12-08_1201.md   # ~$0.40
pytest                                             # no key, store or torch needed
```

## What was built

[`src/hybrid.py`](../src/hybrid.py): one `Retriever` with three modes, used by
the eval harness and by the judges when they rebuild an answer's context.

| mode | candidates | final cut |
|---|---|---|
| `vector` | – | similarity search, k = 4: the baseline, unchanged |
| `hybrid` | top 20 by vector, top 20 by BM25 | Reciprocal Rank Fusion (k = 60), first 4 |
| `hybrid-rerank` | the same fused list | first 20 re-scored by a cross-encoder, best 4 |
| `vector-rerank` | top 20 by vector | cross-encoder, best 4. Retrieval-only, to separate the reranker's effect from the fusion's |

BM25 is built in memory from the store's own chunks (0.09 s for 863 chunks),
so lexical and vector search always see the same text. RRF uses ranks only,
because BM25 scores and cosine distances are on different scales. The RRF
constant is the one from the original paper. Twenty candidates and a cut at
the first twenty for the reranker were set before the first run and not tuned.
Ten questions would only fit them.

The reranker is `cross-encoder/ms-marco-MiniLM-L-6-v2`, the small standard
choice, on CPU. It was fixed before the first run and is the one the answers
were generated with. `BAAI/bge-reranker-base` (278M parameters against 22M) was
measured afterwards on retrieval only, to see whether the result was a
small-model effect.

Everything else is the baseline of docs/01: `text-embedding-3-large`, 1000/150
chunks, k = 4, the same prompt, `gpt-4o-mini` at temperature 0. The store is
the cached eval store that every hand-graded report used (see "What is still
broken" for why that matters).

## Two measurements

**Retrieval, against a gold set.** [`evals/retrieval_gold.md`](../evals/retrieval_gold.md)
lists, for each question, every piece of evidence it needs: the document, the
PDF pages that carry it, and a pattern the answering chunk contains. It covers
Q1–Q8 of the eval set (Q9 and Q10 have no evidence) and five more questions,
X1–X5, that each need two documents. The eval set has only one of those (Q6),
too few to evaluate separately, as the brief asked. X1–X5 have no hand grades
and are not answered. They are scored on retrieval only.

Scored at two levels. **Page**: a chunk from a page that carries the evidence
is in the top 4. That is what the brief asked for. **Chunk**: the answering
chunk itself is in the top 4. The page level turned out too coarse. A page
holds up to four chunks, and the reranker's Q3 list got page credit for a
chunk that does not answer. So the patterns were added after the first run,
and the gold file says so. A second correction came from reading the answers:
Q6's LoRA evidence was also in the abstract, phrased as "freezes". Both runs
before the corrections are kept (`hybrid_retrieval_2026-12-08_1140*`), with
page-level scoring only.

**Answers, against hand grades.** The ten eval questions, answered once under
`vector`, `hybrid` and `hybrid-rerank`, hand-graded on the rubric in
`eval_questions.md`, then judged by both in-house judges (docs/10).
[Report](../evals/results/eval_2026-12-08_1201.md) ·
[judged](../evals/results/judged_eval_2026-12-08_1201.md).

## Result: retrieval

[MiniLM run](../evals/results/hybrid_retrieval_2026-12-08_1202_minilm.md) ·
[bge run](../evals/results/hybrid_retrieval_2026-12-08_1204_bge.md). The vector
and hybrid rows are identical in both runs. Latency is the median of three
calls and includes the network call that embeds the question.

**Eval set, Q1–Q8** (8 questions, 10 pieces of evidence):

| mode | evidence page in top 4 | answering chunk in top 4 | pieces found | answering chunk in candidate pool | median latency |
|---|---|---|---|---|---|
| vector | 7/8 | 7/8 | 9/10 | 7/8 | 223 ms |
| hybrid | 7/8 | 7/8 | 9/10 | **8/8** | 223 ms |
| hybrid-rerank, MiniLM | 6/8 | 5/8 | 7/10 | 8/8 | 592 ms |
| hybrid-rerank, bge | 6/8 | 4/8 | 6/10 | 8/8 | 1,928 ms |
| vector-rerank, MiniLM | 6/8 | 5/8 | 7/10 | 7/8 | 605 ms |
| vector-rerank, bge | 6/8 | 4/8 | 6/10 | 7/8 | 2,106 ms |

**Two-document questions, Q6 and X1–X5** (6 questions, 12 pieces):

| mode | evidence pages in top 4 | answering chunks in top 4 | pieces found | both documents in top 4 | answering chunks in candidate pool |
|---|---|---|---|---|---|
| vector | 2/6 | 2/6 | 6/12 | 2/6 | 2/6 |
| hybrid | 2/6 | 2/6 | 7/12 | 3/6 | **5/6** |
| hybrid-rerank, MiniLM | 1/6 | 1/6 | 6/12 | 4/6 | 4/6 |
| hybrid-rerank, bge | 2/6 | 2/6 | **8/12** | 4/6 | 4/6 |
| vector-rerank, MiniLM | 1/6 | 1/6 | 5/12 | 3/6 | 2/6 |
| vector-rerank, bge | 2/6 | 2/6 | 6/12 | 3/6 | 2/6 |

What the tables show:

- **BM25 fixes the candidate stage.** For two-document questions, both
  answering chunks were among the vector search's top 20 in 2 of 6 cases. In
  the fused list they were there in 5 of 6. On Q6, the BERT chunk saying all
  parameters are fine-tuned enters the pool through BM25.
- **The final cut undoes it.** Four slots, and the document the query vector
  lands on still fills most of them. Q6's top 4 under hybrid is four LoRA
  chunks, as it was under vector. "Both documents in top 4" moves from 2 to 3
  of 6. "All evidence in top 4" does not move. docs/06's limitation ("a single
  query vector skews to one document") is now a limitation of the cut, not of
  candidate generation.
- **Both rerankers lose answering chunks that the first stage had.** Q4 under
  both: the §3.1 chunk with "15% of all WordPiece tokens" drops out, and the
  appendix chunks on the masking procedure (A.1, C.2) take its place. One of
  them, in MiniLM's list, is the 80/10/10 table. Q3 under both: neither the
  §3.1 chunk nor the Figure 1 chunk survives. bge also loses one of Q5's two pieces. The
  rerankers were trained on web search queries (MS MARCO), and the eval set
  asks about a specific number in a specific paper. Neither got the chance to
  be adapted, and with ten questions no adaptation could be checked.
- **The larger reranker trades the eval set for the two-document set.** bge is
  the best mode on X1–X5 (8 of 12 pieces, the first answering chunk at rank 1
  in all six) and the worst on Q1–Q8 (6 of 10). Six questions written for this
  page are too few to call that a strength.
- **BM25 itself costs nothing measurable.** Hybrid and vector have the same
  median latency. The reranker is the whole cost: +0.4 s with MiniLM, +1.7 s
  with bge, on a laptop CPU.

## Result: answers

Hand grades, pass / partial / fail, proposed in the report and open to being
overruled:

| | vector | hybrid | hybrid-rerank |
|---|---|---|---|
| **hand grades** | **9 / 1 / 0** | **8 / 1 / 1** | **7 / 1 / 2** |
| correctness judge | 9 / 1 / 0 | 8 / 1 / 1 | 7 / 2 / 1 |
| groundedness judge | 10 / 0 / 0 | 10 / 0 / 0 | 9 / 1 / 0 |
| correctness judge agrees with hand grade | 8/10 | 8/10 | 7/10 |
| groundedness judge agrees with hand grade | 9/10 | 8/10 | 6/10 |
| mean retrieval time | 0.25 s | 0.33 s | 0.69 s |
| mean generation time | 1.95 s | 1.73 s | 1.52 s |
| generator cost per answer | $0.000201 | $0.000189 | $0.000189 |
| context per answer | 3,644 chars | 3,471 chars | 3,508 chars |

The two lost answers:

- **Q3, hybrid and hybrid-rerank: fail.** Both say the context does not name
  BERT's two tasks. Under `vector` the context held two chunks that do it
  together: §3.1's "we pre-train BERT using two unsupervised tasks … Task #1:
  Masked LM", and Figure 1, whose label text reads "NSP Mask LM". Hybrid kept
  the figure and lost the §3.1 chunk to a related-work chunk from the fused
  list. With label text alone, the model would not name the tasks. The
  reranker dropped both. The chunk-level retrieval score counts the figure
  chunk as a hit, so it scored hybrid's Q3 retrieval the same as vector's. A
  chunk that contains the answer is not always one the model will use, and
  that limit applies to the retrieval tables above too.
- **Q4, hybrid-rerank: fail.** The model answered with the 80/10/10
  replacement split and cited p.1 for it. `eval_questions.md` warns about
  exactly this confusion for Q4. docs/01 recorded the same error under the
  `-small` embedding, for the same reason: the wrong passage ranked first.

The `vector` column retrieved exactly the sources of the hand-graded run of
2026-08-12, in the same order. Five of its ten answer texts still differ from
that run. gpt-4o-mini at temperature 0 does not repeat itself word for word.
The grades did not change.

The judges agree with the hand grades 23 of 30 times each. Their
disagreements are the known ones from docs/10 and docs/15: Q8's dropped caveat
(both judges), Q6's "the context says nothing about BERT" read as partial
(correctness), and refusals counted as grounded (groundedness, by design).
The correctness judge ranks the three variants in the same order as the hand
grades. The groundedness judge cannot see the Q3 and Q4 losses: a refusal is
grounded, and the 80/10/10 answer is grounded in the chunks it was given.

## Cost

Generator cost per answer did not change, at about $0.0002 for k = 4. The
context stays four chunks, whichever retriever picks them. The reranker runs
locally and has no API cost. Its costs are latency, a 90 MB (MiniLM) or 1.1 GB
(bge) model download, and torch as a dependency. The whole page cost about
$0.41: the 30 answers ($0.006), the two judges ($0.40 at docs/10's rate,
estimated, not metered) and the query embeddings (under a cent).

## What this does not show

- **Ten questions, one run each.** A one-answer difference between variants
  is one question. The losses are explained answer by answer above. That makes
  them real for these questions, not for the method.
- **Five two-document questions written for this page.** The gold set and the
  questions were written before the first hybrid run. The patterns were added
  after it, for the reason given above.
- **No tuning.** RRF constant, candidate counts and reranker cut are defaults.
  A reranker fine-tuned on this corpus, or BM25 with a field for figure and
  table text, could change the result. None was tried.
- **BM25 alone** was not measured as a mode. It is half of every hybrid row,
  and its contribution shows in the candidate-pool column.

## What is still broken

- **The eval store is not the corpus.** `eval_stores/text-embedding-3-large_1000_150`
  has 863 chunks and the NeurIPS copy of *Attention Is All You Need*.
  `chroma_db/` and the README have 872 chunks and the arXiv copy. The store
  cache in `evaluate.py` is keyed by settings, not by corpus, so it was never
  rebuilt after the swap. Every hand-graded report since August (docs/08, 10,
  13, 15 and this page) ran on the old store. The comparisons inside each page
  are sound, because every variant used the same store. A statement about "the
  872-chunk corpus" is not backed by them. Rebuilding the store means
  regenerating and re-grading the baseline.
- **The final cut is the bottleneck for two-document questions,** and nothing
  here addresses it. Candidates: a per-document quota in the top k, a larger k
  only when the pool spans two documents, or decomposing the question. The
  agent in docs/05 does the last one on its own.
- **Evidence split over two chunks** is scored by its best single chunk.
  Vector's Q3 answer came from §3.1 and Figure 1 together. The score credits
  the figure chunk alone, which hybrid also had, and so cannot tell the two
  apart.
- **Ragas next to the reranker.** `requirements-rerank.txt` and
  `requirements-ragas.txt` disagree about `huggingface-hub` on paper. Both are
  installed in the venv this ran in, and the test suite passes, but Ragas was
  not re-run against that version.

---

[← back to the README](../README.md)
