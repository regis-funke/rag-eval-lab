# Retrieval gold set

Where the evidence for each question sits, so retrieval can be scored on its
own, without a model writing an answer (docs/14). `src/evaluate_hybrid.py`
parses this file; keep the format.

**Pages are PDF pages, counted from 1 the way a PDF viewer counts them, not
the printed page labels.** BERT restarts its labels in the appendix, so its
"p.3" names two different pages (docs/15). The reports print labels; this file
does not.

Each `- ` line is one piece of evidence the question needs: a document, the
pages any of which carries it, and a pattern (case-insensitive regex between
slashes) that the answering chunk contains. Two levels are scored:

- **page**: a retrieved chunk comes from one of the listed pages. What the
  brief asked for, and coarse: a page holds up to four chunks, and the one
  retrieved need not be the one that answers.
- **chunk**: a retrieved chunk from one of those pages also matches the
  pattern. The answering text itself is in front of the model.

A question is fully covered when every line is matched. Every page and pattern
below was found by searching the stored chunks on 2026-12-08, in the store the
hand-graded reports used (`eval_stores/text-embedding-3-large_1000_150`);
`tests/test_hybrid.py` does not need the store, so the check that each pattern
matches a chunk on its pages is `python src/evaluate_hybrid.py --check-gold`.

**Changed after the first run.** The first version had pages only. Checking
which chunk a reranker had returned for Q3 showed that page-level credit was
given for chunks that do not answer, so the patterns were added. In the same
check, page 1 of BERT was found to name both pre-training tasks in its
introduction (offset 3324) and was added to Q3 and Q5. Page 8 also names both,
inside the ablation's "No NSP" description, and was left out: it does not say
these are BERT's tasks.

**Changed again after grading the answers.** Q6's LoRA line had pattern
`frozen` on pages 2 and 4. Reading the answers showed the abstract (page 1)
saying the same thing as "freezes". Page 1 and `freezes` were added.

Document names are short aliases, matched against the chunk's source file:
`attention`, `bert`, `gpt3`, `instructgpt`, `lora`, `rag`.

Q9 and Q10 have no evidence in the corpus and are not scored here.

---

## Q1

- attention · 6 · /O\(1\)|constant number of sequential/ — Table 1 and the prose under it

## Q2

- attention · 4 · /extremely small gradients/ — §3.2.1

## Q3

- bert · 1, 2, 3, 4, 13 · /(?=[\s\S]*(masked (LM|language model)|MLM|Mask LM))(?=[\s\S]*(next sentence|NSP))/ — MLM and NSP named in one chunk: introduction, Figure 1 labels, appendix A.2

## Q4

- bert · 4 · /15% of all WordPiece/ — §3.1

## Q5

- bert · 13, 14 · /left-to-right Transformer/ — GPT trains a left-to-right Transformer LM (Figure 3, §A.4)
- bert · 1, 2, 3, 4, 13 · /(?=[\s\S]*(masked (LM|language model)|MLM|Mask LM))(?=[\s\S]*(next sentence|NSP))/ — BERT's two pre-training tasks

## Q6

- lora · 1, 2, 4 · /frozen|freezes/ — pre-trained weights frozen (abstract, introduction, §4.1)
- bert · 3, 9 · /all (of the )?parameters are (jointly )?fine-tuned/ — all parameters fine-tuned

## Q7

- lora · 1 · /10,000 times/ — abstract, 10,000 times and 3 times

## Q8

- lora · 10 · /rank as small as one|very small r/ — §7.2

---

The five questions below are not in `eval_questions.md` and have no hand
grades. They are retrieval-only: each needs evidence from two documents, the
case docs/06 says a single query vector handles badly, and the ten-question set
has only one such question (Q6). Written for docs/14, after the hybrid code and
before the first hybrid run; patterns added after it (above).

## X1 — two documents

**Question:** How many layers does the Transformer encoder stack have, and how many layers does BERT-base have?

- attention · 2 · /stack of N ?= ?6/ — §3.1, encoder of N = 6 identical layers
- bert · 3 · /L=12/ — BERT-base (L=12, H=768, A=12)

## X2 — two documents

**Question:** What text corpora was BERT pre-trained on, and which dataset makes up the largest share of GPT-3's training mix?

- bert · 5, 14 · /BooksCorpus/ — BooksCorpus (800M words) and English Wikipedia
- gpt3 · 8, 9 · /60%/ — Common Crawl, 60% of the training mix (Table 2.2)

## X3 — two documents

**Question:** Which Adam β1 and β2 values do the Transformer paper and the InstructGPT paper use?

- attention · 7 · /0\.98/ — §5.3, β1 = 0.9, β2 = 0.98
- instructgpt · 40 · /0\.95/ — appendix C, β1 = 0.9, β2 = 0.95

## X4 — two documents

**Question:** Which model does RAG use as its generator, and which model does InstructGPT fine-tune?

- rag · 3, 18 · /BART-large/ — the generator
- instructgpt · 1, 8 · /fine-tune GPT-3/ — the model fine-tuned

## X5 — two documents

**Question:** What fraction of tokens does BERT mask, and what rank does LoRA find sufficient for adapting Wq and Wv?

- bert · 4 · /15% of all WordPiece/ — 15% of WordPiece tokens
- lora · 10 · /rank as small as one|very small r/ — a rank as small as one
