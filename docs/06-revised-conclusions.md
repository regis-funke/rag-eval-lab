# 06 — Two conclusions I had to revise, and what is still broken

The two reversals are the most useful thing in this repo. Both were confidently
written down, both were wrong, and in both cases the evidence that overturned
them came from work done for another reason.

## "The query was the bottleneck, not the index"

A deliberately vague question — *what problem does attention solve?* — ranked
the paper's title and author block above the passage that answered it, with a
3.2% relative spread across the top four hits. That is an ordering barely
distinguishable from noise.

Rephrasing the question in the paper's own vocabulary fixed it. The conclusion
drawn at the time: retrieval is healthy, the query was underspecified.

**What overturned it.** Re-running the same unrewritten query against the
`-large` store ranks the answering chunk **first**, spread 7.4%, title block
absent.

The conclusion was half right. Phrasing and embedding quality are two ways of
closing the same gap, and the cheap diagnosis — blame the query — hid a fixable
weakness in the index. It is a comfortable failure mode, because rewriting the
query always works well enough to make the investigation stop.

## "Filter the boilerplate chunks"

Title blocks and bibliography entries kept polluting results. A length or
junk-character heuristic would have removed them easily, and the change was
about to be made.

**What overturned it.** The same filter would have deleted the chunk of BERT's
Figure 1 label text — `E[CLS] E1 E[SEP]... NSP Mask LM` — which is the only
place in the corpus that names BERT's two pre-training tasks. The prose defers
to "Section 3.1"; the figure answers the question.

Filter proposed, evidence found against it, filter dropped. The general form:
heuristics that delete low-information-looking text are judged on what they
remove, and the cost only shows up in the questions that no longer have an
answer anywhere.

---

# Known limitations

Current, unfixed, and listed because a limitation nobody has written down is
indistinguishable from one nobody has noticed.

## Retrieval cannot follow cross-references

Both BERT and GPT-3 define their pre-training objectives by pointer — "the two
pre-training tasks presented in Section 3.1", "similar to the process described
in [RWC+19]". Retrieval lands on the right page, and the page defers elsewhere.

A human follows the pointer. A fixed chain cannot. This is the clearest argument
for an agent that can decide to retrieve a second time, which is what
[05](05-chain-vs-agent.md) tests.

## Refusal tests do not prove groundedness

Both refusal questions passed under every configuration. Yet two configurations
asserted that BERT fine-tuning updates all parameters while retrieving **no BERT
chunk at all** — the claim came from the model's own knowledge and sat next to a
citation to a different paper.

A refusal test only catches leakage when the model knows it has nothing. It says
nothing about the case where the model has something irrelevant and fills the
gap from memory. Grading answers against their retrieved sources is what catches
the rest, which is why the eval harness records them.

This is the limitation most likely to be true of other people's RAG systems too.
"It refuses when it should" is the standard demonstration of groundedness, and
it is testing a narrower property than it appears to.

## A single query vector skews to one document

No configuration retrieved from both papers when asked to compare two. Multi-query
retrieval is the obvious next step and is not implemented in the chain — though
the agent in [05](05-chain-vs-agent.md) reaches it by decomposing the question
on its own.

Hybrid search ([14](14-hybrid-search.md)) moved the problem rather than solving
it. BM25 puts the second document's chunk into the candidate pool, but the
top 4 is still filled by the document the query vector lands on.

## Citation fidelity is not enforced

The model occasionally drops a page number, or invents a range like `p.2-3` by
merging two chunks. Acceptable in prose, useless as an API contract.

Returning sources programmatically from the retrieved documents' metadata,
rather than trusting the model to transcribe them, is the robust fix — and is
what `POST /ask` does. The prose answer is still unenforced.

---

[← back to the README](../README.md)
