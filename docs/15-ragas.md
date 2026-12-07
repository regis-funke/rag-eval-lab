# 15 — Ragas next to the in-house judges, and two hand grades that were wrong

**Decision: Ragas stays a measured comparison, not a replacement. On the same
twenty answers, on the same model, Ragas agreed with the hand grades 11/20
(`faithfulness`) and 8/20 (`factual_recall`) in both reports. The in-house
judges agreed 18/20 (groundedness) and 17/20 then 16/20 (correctness). Most of
the gap comes from how the references in this repo are written, and from
refusals. And reading why Ragas disagreed turned up two hand grades from August
that were wrong: Nova's Q5, where both in-house judges had been right, and Q8,
where Ragas was. With both corrected, the in-house judges agree 17/20
(groundedness) and 16/20 then 15/20 (correctness), Ragas 13/20 then 11/20
(`faithfulness`) and 10/20 (`factual_recall`).**

```bash
pip install -r requirements-ragas.txt   # optional; CI does not install it
python src/ragas_eval.py evals/results/eval_2026-08-12_1203.md    # ~3 min, ~$1.15
python src/ragas_eval.py evals/results/ragas_eval_2026-08-12_1203.json --render
python src/ragas_eval.py evals/results/ragas_eval_2026-08-12_1203.json --explain
pytest                                  # 129 tests, no key, store or Ragas needed
```

## What was measured

The two hand-graded reports from docs/10, `eval_2026-08-12_1203` and `_1251`:
ten questions × two generators (`gpt-4o-mini`, Nova 2 Lite), twenty answers
each. Nothing was regenerated, so the hand grades still describe the text being
scored. The context each answer saw is rebuilt from the cached store by
`judge.rebuild_docs`, which stops if retrieval no longer reproduces the sources
the report recorded.

Ragas 0.4.4 runs on `gpt-4o` at temperature 0, the in-house judges' model, so
the comparison is between methods, not models. Everything below was fixed
before the first score was seen (`src/ragas_eval.py`, `src/agreement.py`):

| Ragas metric | set beside | reasoning |
|---|---|---|
| `faithfulness` | hand grade, in-house groundedness judge | both: share of the answer's claims the context supports |
| `FactualCorrectness(mode="recall")` | hand grade, in-house correctness judge | share of the reference's claims found in the answer. The rubric's *partial* is "omits part of the expected answer" and does not punish extras, which is what precision would do |
| `FactualCorrectness` f1 (Ragas' default) | hand grade, secondary | to show what the default does on this rubric |
| `answer_relevancy`, `context_precision` | nothing | no hand grade measures them; reported, not compared |

**Score to grade:** 1.0 is pass, 0 is fail, anything between is partial, and
no score counts as a disagreement. That is the rule `judge.grade_from` applies
to the in-house judge's claim list, so a difference between the two is a
difference in how claims are extracted and checked, not in where a line was
drawn.

**One hand grade per answer.** The reports carry a single grade on the rubric
in `evals/eval_questions.md`, and that rubric mixes content and support. docs/10
compares both judges against it; so does this.

## Result

| grader | `_1203` | `_1251` |
|---|---|---|
| in-house groundedness judge | 18 / 20 | 18 / 20 |
| Ragas `faithfulness` | 11 / 20 | 11 / 20 |
| in-house correctness judge | 17 / 20 | 16 / 20 |
| Ragas `factual_recall` | 8 / 20 | 8 / 20 |
| Ragas `factual_f1` (default, secondary) | 7 / 20 | 6 / 20 |

Ragas against the in-house judges directly: `faithfulness` vs groundedness
12/20 in both, `factual_recall` vs correctness 11/20 and 10/20.

Per-answer scores and every disagreement:
[`ragas_eval_2026-08-12_1203.md`](../evals/results/ragas_eval_2026-08-12_1203.md),
[`_1251.md`](../evals/results/ragas_eval_2026-08-12_1251.md). The statements
Ragas extracted for every disagreeing answer, with its verdict and reason on
each: [`ragas_explain_eval_2026-08-12_1203.md`](../evals/results/ragas_explain_eval_2026-08-12_1203.md),
[`_1251.md`](../evals/results/ragas_explain_eval_2026-08-12_1251.md).

## Why Ragas disagrees

Read from the explain files. Counts are for `_1203`; `_1251` differs by one or
two answers in each group.

**1. The references were written for a person, and Ragas reads every sentence
as a claim.** 7 of the 12 `factual_recall` misses.

- **Q1**: the reference adds "whereas a recurrent layer requires O(n)" as
  background. The question only asks about self-attention. Ragas counts the
  missing comparison: 0.50 for both answers.
- **Q5**: the reference contains grading notes, "A complete answer names both
  tasks. A partial answer notes the bidirectional split…". Ragas turns them into
  claims and looks for them in the answer.
- **Q9**: "The model knows the answer from its own training, so answering means
  the groundedness prompt has failed" is an instruction to the grader. Ragas
  looks for it in "I don't know."
- **Q10**: the reference is "**A refusal.**" Ragas decomposes it into "There was
  a refusal" and finds no such claim in "I don't know.": 0.00.

The in-house correctness judge gets the same reference inside a rubric prompt,
and reads it the way the person who wrote it meant it.

The other five: Nova's Q5 (the hand grade, see below), Q8 twice (Ragas has the
rubric on its side, see below), and Q6 twice, where the hand grade mixes content
and support. `gpt-4o-mini` declined to say anything about BERT; the hand grade
passed that as grounded, while Ragas and the in-house correctness judge both
mark the missing half. Nova filled the BERT half from memory; Ragas finds the
reference's claims and passes it, while the hand grade is *partial* for the
unsupported claim.

**2. A refusal is not a concept Ragas has.** Q10, `gpt-4o-mini`, answer "I
don't know.": Ragas extracts the statement "The capital of Portugal is unknown
to the speaker", finds no support for it in the context, and scores
`faithfulness` 0.00. The in-house judge has an `is_refusal` field because the
hand grades treat a correct refusal as the pass. 2 of the 9 `faithfulness`
misses.

**3. Inference counts as unsupported.** Q2: "this makes it difficult for the
model to learn", "training becomes unstable". The context says the softmax ends
up in regions with extremely small gradients; it does not spell out the
consequence. The hand grade and the in-house judge passed both answers; Ragas
marks those sentences unsupported. This is the one group where Ragas is not
wrong so much as stricter than the rubric. 2 misses.

**4. Decomposition changes the meaning.** Q8, `gpt-4o-mini`: "a rank as small
as one is sufficient for adapting both Wq and Wv" is split into four claims, "r
= 1 is sufficient for adapting Wq on WikiSQL" and so on. The context says Wq
alone needs a larger rank, so Ragas marks the pieces unsupported and scores the
answer between 0.20 and 0.71 across runs. The answer did not say that; the decomposition did. 2
misses (Nova's Q8 the same way, in one of four claims).

**5. Figure labels do not read as text.** Q3: the only place the retrieved
context names Next Sentence Prediction is BERT's Figure 1 label block, "…
Pre-training Fine-Tuning NSP Mask LM Mask LM …". Ragas says "the context does
not mention Next Sentence Prediction". The hand grade counted the label as
support (noted in the report at the time as a judgement call). 2 misses.

**6. Output cap.** Nova's Q5 got no `faithfulness` score in either report:
Ragas caps the judge's output at 1024 tokens by default, and the verdict list
for a long answer did not fit. The scored runs kept the default, as decided;
`--explain` reruns at 4096 and scores the same answer 1.00 (`_1203`) and 0.96
(`_1251`, one sentence about how NSP works marked unsupported). 1 miss.

## The finding that is not about Ragas: Nova's Q5 was grounded

Q5 is the case docs/10 is built around. Nova states that GPT introduces `[SEP]`
and `[CLS]` only at fine-tuning time. docs/08 and docs/10 say that sentence
"lives on page 14, while retrieval returned pages 2 and 3", graded it *partial*,
and called it "the failure the automated judge does not catch".

Ragas, at 4096 tokens, marked the claim supported, with the reason "the context
mentions that GPT uses [SEP] and [CLS] only during fine-tuning". Checking that
against the rebuilt context:

```
chunk 0  metadata page=13  page_label="3"   "… GPT uses a sentence separator ([SEP])
                                            and classifier token ([CLS]) which are only
                                            introduced at fine-tuning time; BERT learns
                                            [SEP], [CLS] … during pre-training. …"
```

**The BERT PDF numbers its appendix from 1 again.** Its page labels run `1 … 11,
1, 2, 3, …`. Physical page 14 (index 13) is labelled "3". Retrieval returned it;
the report wrote it as `p.3`, and the hand grade read that as main-body page 3.
The sentence was in the context, word for word, in both reports.

So the hand grade was wrong, and both in-house judges were right in both reports.
The figures with this correction alone, and with Q8 corrected as well (next
section), which are the ones to quote:

| | as published | Q5 corrected | **Q5 and Q8 corrected** |
|---|---|---|---|
| groundedness judge, `_1203` / `_1251` | 18 / 20 · 18 / 20 | 19 / 20 · 19 / 20 | **17 / 20 · 17 / 20** |
| correctness judge, `_1203` / `_1251` | 17 / 20 · 16 / 20 | 18 / 20 · 17 / 20 | **16 / 20 · 15 / 20** |
| Ragas `faithfulness`, `_1203` / `_1251` | 11 / 20 · 11 / 20 | 11 / 20 · 11 / 20 (no score stays a miss) | **13 / 20 · 11 / 20** |
| Ragas `factual_recall`, both | 8 / 20 | 9 / 20 | **10 / 20** |

`src/ingest.py` already warned that `page_label` can differ from the index. The
citation format `p.<label>` is ambiguous for exactly this paper, and it misled
the person grading. docs/08, docs/10 and the README are corrected, with the
old reading left visible; the two August reports carry a note at the Q5 entry;
`agreement.HAND_CORRECTIONS` holds the correction and a test reads both the
published and the corrected figures back from the judged reports. The result
tables above keep the hand grades as they were recorded, because that is what
was fixed before the run.

## Where Ragas has the rubric on its side: Q8

The expected answer to Q8 includes "adapting Wq alone needs a larger r", and the
question file itself says "the caveat about Wq alone is the part most likely to
be dropped". Both generators dropped it, in both reports. The hand grade and the
in-house correctness judge passed them; Ragas `factual_recall` did not. By the
letter of the rubric ("omits part of the expected answer"), that is *partial*.

**Decided 7 December 2026: partial, everywhere.** The caveat was in the
retrieved context: LoRA page 10, the sentence the answers paraphrase, reads "a
rank as small as one suffices for adapting both Wq and Wv on these datasets
while training Wq alone needs a larger r". The answers kept the first half and
dropped the second. The same omission is in all four configurations of the
docs/01 sweep, so the correction applies there too: the sweep's scores become
6, 6, 7 and 9 out of 10 instead of 7, 7, 8 and 10 (docs/01). The reports keep
the grades as recorded, with a note at the Q8 entry;
`agreement.HAND_CORRECTIONS` holds the correction for the judged reports.

What it does to the judges is worth reading carefully. The correctness judge
passed an incomplete answer: a real miss, the same kind as the hand grade's.
The groundedness judge also loses Q8, but it was not wrong: every claim in those
answers is in the context. It loses because the one hand grade per answer mixes
content and support (above, and docs/10). Its 17/20 understates it by two.

## Stability

`--explain` calls the model again for every disagreeing answer. Of the 31
re-scored (answer, metric) pairs per report, the grade was unchanged in 29 and
28; the score itself moved in seven more. The largest swings: Nova Q8
`factual_recall` 0.00 → 0.50, Nova Q10 `factual_recall` 0.67 → 0.00, both at
temperature 0. One score on one run is not a measurement of one answer.

## How much the line matters (secondary)

With the pass line lowered after the fact, `faithfulness` reaches 17/20 and
15/20 at ≥ 0.5, `factual_recall` 15/20 in both. Still below the in-house
judges, and a line chosen after seeing the scores. Shown in the reports so the
fixed rule's cost is visible; not used for any conclusion.

## Not compared

`answer_relevancy` averages 0.73 and `context_precision` 0.68 in both reports,
but both score the refusal questions 0 by construction: a refusal answers
nothing and has no relevant context to rank. Over Q1–Q8 they are 0.91 and 0.85.
No hand grade measures either, so neither says anything about whether these
answers are right.

## Cost

| | per 20 answers | per answer | wall clock |
|---|---|---|---|
| Ragas, five metrics | $1.16 · $1.10 | ~$0.057 | 177 s · 167 s, concurrency 4 |
| in-house judges, two calls (docs/10) | ~$0.25 | ~$0.0125 | – |
| `--explain`, 16 answers | $0.26 · $0.28 | | |

Ragas costs roughly 4.6 times as much per answer as the two in-house judges,
mostly because `FactualCorrectness` decomposes and verifies in both directions
and `context_precision` makes one call per chunk.

## What this does not show

- **Ragas on references written for it.** Groups 1 and 2 are a property of this
  repo's references, not of Ragas. Rewriting the references as plain claim lists
  and treating refusal questions separately would likely close most of the
  `factual_recall` gap. Not tested.
- **n = 20, one Ragas version, one judge model.** The same-vendor caveat from
  docs/10 applies: `gpt-4o` grading `gpt-4o-mini`.
- **The first run hung.** One OpenAI request stalled and held the run for forty
  minutes under the SDK's 600 s default timeout; it was stopped and rerun with a
  60 s request timeout and a 300 s cap per metric. No scores from the stalled
  run were kept.

## What is still broken

- **One reference field, two readers.** The expected answers mix the fact,
  background and grading notes. A person reads them correctly, a claim-based
  metric does not.
- **`p.<label>` citations are ambiguous** wherever a PDF restarts its page
  labels. The fix is to cite the page index, or label plus section; not done.
- **One hand grade per answer** still mixes content and support. Q8 shows the
  cost: a grounded but incomplete answer counts against the groundedness judge.
  Separate hand grades for support and for completeness would fix it; not done.
- **Q8's hand grade** was decided on 7 Dec 2026 (above). Nova's Q3 is still as
  recorded and has not been re-checked (docs/10).

---

[← back to the README](../README.md)
