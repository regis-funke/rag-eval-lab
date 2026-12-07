# 10 — Judging the judge

**Decision: two judges, each blind to what the other sees, both validated
against hand grades before anything is concluded from them. The disagreements
are the output; the agreement rate is only the licence to look at them.**

An unvalidated judge is a way of generating numbers, not evidence. Every figure
below therefore comes with the count of times the judge was wrong about grades a
human had already verified against the source PDFs.

## Why two, and why blind

`docs/08` produced the case that forced this. Nova's Q6 answer adds that BERT
fine-tuning retrains all model parameters. That claim is **true**, and it is
**not in the retrieved context**, which covers LoRA only.

A judge grading correctness passes it. A judge grading groundedness has to fail
it. One number cannot say both, so there are two:

*Corrected December 2026.* This page first made the case with Nova's Q5 answer,
the claim that GPT introduces `[SEP]` and `[CLS]` only at fine-tuning time,
said to live on page 14 while retrieval returned pages 2 and 3. It was in the
context: the BERT PDF restarts its page labels in the appendix, and the `p.3`
in the report was page 14. docs/15 found it. The argument for two judges does
not depend on Q5; Q6 makes it on its own, in all four runs of docs/08. What the
correction changes is the agreement figures and the section on what the judge
misses, both below. A second hand grade was corrected on 7 December 2026: Q8,
from pass to partial for both generators, because every answer drops the caveat
the rubric tests (docs/15).

| | sees | never sees |
|---|---|---|
| `judge_groundedness` | question, answer, **retrieved context** | the expected answer |
| `judge_correctness` | question, answer, **verified reference** | the retrieved context |

The blinding is the load-bearing part. Given the expected answer, a groundedness
judge will mark a claim supported *because it is true*, which is precisely the
confusion being measured. Symmetrically, a correctness judge that could see the
context would start grading support instead of accuracy.

## Two design choices that are not cosmetic

**The schema is enforced by the provider, not requested in the prompt.** Both
judges return Pydantic models through `with_structured_output`, which uses
OpenAI's `json_schema` mode with `strict=True`. A judge whose own output needs
defensive parsing is the least trustworthy component in a measurement pipeline.
(`ChatBedrockConverse` does not expose a JSON-schema response format, so a
Bedrock judge falls back to `method="function_calling"` — handled in
`_structured()`.)

**The verdict is computed, not generated.** `GroundednessVerdict` carries
`is_refusal` and a per-claim list, and nothing else. "Grounded" or "leaked" is
derived in Python from those claims. Asking a model for both a breakdown and a
conclusion creates two sources of truth that can contradict each other, and then
the interesting cases become the ones where the model's summary disagrees with
its own evidence — noise dressed as signal.

Claims are itemised for the same reason. "Is this answer grounded" is too coarse
for the failures that actually occur: Q6 is an answer where most claims are
supported and one is not. A single boolean either passes them, missing the leak,
or fails them, misreading a mostly-good answer as a bad one. The hand grades call
these *partial*; a per-claim list is what reproduces that.

## Agreement with the hand grades

Two reports, each 20 answers (ten questions × two generators), judged by
`openai:gpt-4o`. Published in August against the hand grades as recorded, and
again with two hand grades corrected (`agreement.corrected()`): Nova's Q5 up to
pass (above), and Q8 down to partial for both generators (docs/15):

| report | groundedness | correctness | groundedness, corrected | correctness, corrected |
|---|---|---|---|---|
| `judged_eval_2026-08-12_1203` | 18 / 20 | 17 / 20 | **17 / 20** (85%) | 16 / 20 (80%) |
| `judged_eval_2026-08-12_1251` | 18 / 20 | 16 / 20 | **17 / 20** (85%) | 15 / 20 (75%) |

Both judges were right about Nova's Q5 in both reports; the hand grade was
wrong. On Q8 the hand grade and the correctness judge were both wrong: they
passed answers that leave out the part of the expected answer the question
tests. The groundedness judge loses Q8 too, but only because the one hand grade
mixes content and support: the Q8 answers are fully grounded. The corrected
columns are the ones to quote. Between 5 and 7 December they read 19/20 and
18/20 · 17/20, with only Q5 corrected.

**Groundedness is the more reliable judge, and it is the cheaper claim to make.**
Deciding whether a sentence appears in a block of provided text is close to an
extraction task. Correctness requires deciding whether an answer means the same
thing as a reference, which is a judgement, and it is where the disagreements
cluster.

Quote both numbers. A single "90% agreement" figure covering both judges is
wrong, and it flatters the weaker one.

## The finding: the two judges reward opposite behaviour

Q6 asks which approach freezes the pre-trained weights, LoRA or BERT fine-tuning.
The retrieved context covers LoRA and does not cover BERT fine-tuning.

- **`gpt-4o-mini` stayed inside the context.** It answered LoRA, then said the
  context does not support the BERT half of the comparison. Groundedness: pass.
  **Correctness: partial** — it omitted part of the expected answer.
- **Nova filled the gap from memory**, asserting that BERT fine-tuning retrains
  all parameters. True, absent from the context. Groundedness: partial, one
  unsupported claim. **Correctness: pass.**

The model that behaved correctly scored *worse* on answer quality than the model
that leaked. This is not a quirk of one question — it is what the two metrics
are for, pointing in opposite directions on the same answer.

**The consequence is practical.** Optimise a RAG feature on answer-quality
scores — which is what most eval harnesses report — and the gradient points
toward exactly the ungrounded output the groundedness check exists to catch. Any
system tuned on a single quality number is being tuned to hallucinate
confidently, and its own metrics will improve while it does so.

## The failure the automated judge did not catch was the hand grade's

This section was written in August under the title *The failure the automated
judge does not catch*. It said Nova's Q5 claim was right but never retrieved,
that the groundedness judge passed it in both runs against a hand grade of
*partial*, and that this was the concrete argument for human-in-the-loop
evaluation: the judge cannot certify that nothing leaked.

The judge was right and the hand grade was wrong. The sentence was in the
retrieved context, on the page the report cited as `p.3`, which in the BERT PDF
is the appendix page 14. The person grading checked the fact against the PDF,
correctly, and then checked the page against the report's label, which was not
enough: the label "3" occurs twice in that file. It stood for four months and
was found when Ragas marked the claim supported and its reason was checked
against the rebuilt context (docs/15).

With that corrected, the groundedness judge has three disagreements left in
each report. Two are Q8, where the answers are grounded and the hand grade is
partial for completeness (above). The third is Nova's Q3, and it errs the other
way: it flags the description of
next-sentence prediction as unsupported, and the hand grade passed the answer.
The answer itself says NSP is "not explicitly detailed in the provided
excerpts", so the judge has a case. That hand grade has not been re-checked and
stays as recorded.

**The argument for human review still stands, in a different form.** The
in-house judge missed no leak in these forty answers. The human grade got one
wrong, and the automated judge, and then a second automated grader, were what
put it in question. A check by a person is not a ground truth; it is a third
grader with its own failure modes, and here the one that mattered was reading a
citation format the pipeline itself produces. Where person and judge disagree,
both get checked against the source.

## What this does not show

**Judge stability is not isolated by this design.** The two reports judge two
*different* eval runs, so the answers themselves differ. The correctness
movement from 18/20 to 17/20 is therefore attributable to generation variance,
judge variance, or both, and this evidence cannot separate them. Isolating it
means judging one saved report twice and diffing the verdicts — cheap, not yet
done, and the honest reading until then is that the correctness judge sits
somewhere around 85–90% and no tighter.

**The judge and one of the systems under test share a vendor.** `gpt-4o` grading
`gpt-4o-mini` is same-family, and self-preference bias in LLM judges is a
documented effect. The comparison in `docs/08` is OpenAI against Bedrock, which
is precisely the axis that bias would distort. Running the same reports through a
Bedrock judge is the check, and `JUDGE_PROVIDER` already exists to make it a
one-line change.

**n = 20 per report.** Two disagreements out of twenty is 90%, and so is three
out of thirty; the confidence interval on twenty items is wide enough that the
95% and 85–90% figures should be read as "the judges are roughly right, and here is
where they are wrong" rather than as measurements.

## Cost

Two judge calls per answer, roughly **$0.25** for a twenty-answer report on
`gpt-4o`. The judge model is configurable:

```bash
JUDGE_PROVIDER=openai JUDGE_MODEL=gpt-4o python src/judge.py evals/results/eval_2026-08-12_1203.md
```

It writes `evals/results/judged_<name>.md`, prints agreement against the hand
grades already in that report, and lists every disagreement and every unsupported
claim individually — because the disagreements are the reason the script exists.

---

[← back to the README](../README.md)
