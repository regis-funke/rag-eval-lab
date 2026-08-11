# 04 — Groundedness prompt and PDF text cleaning

Two decisions about what reaches the model, both made against evidence from the
eval runs.

## A groundedness prompt with three outcomes

The prompt permits: answer fully / answer partially and name what is missing /
say you don't know.

An earlier binary version — answer or refuse — discarded usable information.
Asked to compare BERT and GPT, it held a chunk stating GPT's objective and
refused outright because BERT's was missing. The honest response there is not a
refusal; it is half an answer plus a statement of which half is absent.

The looser wording still refuses out-of-corpus questions. That was **verified,
not assumed** — both refusal questions in the eval set pass under the three-way
prompt. Loosening a refusal instruction is exactly the kind of change that
quietly reopens a hallucination path, so it needed the check.

See [06 — two conclusions I had to revise](06-revised-conclusions.md) for why
passing those refusal tests turned out to be weaker evidence than it looked.

## PDF text cleaning

Two fixes, both specific to LaTeX-produced PDFs, both applied before chunking.

### NFKC normalization

LaTeX emits the `fi` ligature as the single character U+FB01. So `fine-tuning`
is stored as `ﬁne-tuning`, and a query for the former does not match it —
the two strings share no bytes at that position.

This affected BERT's central concept, which is the kind of failure that is
invisible until you look for it. Nothing errors. Retrieval just quietly returns
the wrong passage for one of the most obvious questions the corpus can answer.

### Rejoining hyphenated line breaks

`representa-\ntion` embeds as two meaningless fragments.

**Known limitation, accepted:** the rule cannot distinguish a soft hyphen
inserted by line-breaking from a real one in a compound word, so `task-specific`
broken across lines becomes `taskspecific`.

The trade was made deliberately. A merged form still embeds near the correct
word — the character sequence is intact, only the hyphen is gone. A severed word
embeds near nothing at all. When both errors are possible, prefer the one that
degrades rather than the one that destroys.

## What generalises

Both of these are pre-retrieval, and both were found by reading failing eval
answers rather than by inspecting the pipeline. Neither would have been caught
by a test that checks the pipeline runs.

---

[← back to the README](../README.md)
