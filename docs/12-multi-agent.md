# 12 — Multi-agent: what a supervisor and three specialists buy, and what they cost

**Result: with the same tools and model, the multi-agent system answered fully
grounded more often (77 of 80 against 71 of 80, after reading the judge's
errors). It cost 2.9 times as much per answer and took 3.6 times as long. Its
correctness was lower, for one reason that is a trade-off and one that was a
bug. The LLM supervisor itself added almost nothing: the code guards around it
overruled it 78 times in 88 questions.**

```bash
python src/multi_agent.py               # four demo questions
python src/evaluate_multi.py --runs 4   # the benchmark below, ~25 min, ~$2.50
```

## What was built

[`src/multi_agent.py`](../src/multi_agent.py) is a LangGraph `StateGraph` with
four roles:

| Role | Model | Tools | Job |
|---|---|---|---|
| supervisor | gpt-4o, schema-enforced `Route` | – | picks the next role |
| researcher | gpt-4o agent | `search_papers`, `list_papers` over MCP | collects evidence, does not answer |
| writer | gpt-4o | – | answers from the evidence only; revises on feedback |
| verifier | **gpt-4o-mini** | – | marks each claim of the draft as supported or not |

The evidence passed on is the **tool output**, not the researcher's summary of
it. The writer and the verifier see what retrieval returned, word for word,
under the same `[document p.page]` labels as the chain.

The verifier is deliberately *not* the groundedness judge from docs/10. If it
used the judge's prompt and model, the benchmark's groundedness score would be
the system grading itself. It has its own prompt and a different model, and it
reuses only the per-claim schema.

The supervisor is built by hand rather than with `langgraph-supervisor`, which
is still at 0.0.x. This way every routing decision is a field in the result,
and the benchmark needs to count them.

**Guards are code, not prompt.** After the supervisor chooses, `guard()`
checks the choice. A verifier needs a draft, and so does finishing. Research
runs at most twice, revision at most once, and the number of steps is capped.
Each rule comes from a failure in the first live run. "Hi" was sent to the
writer eight times until the step cap stopped it. A refusal finished without
being verified. A complete corpus listing was researched twice. The third
failure was fixed differently: the supervisor now sees the researcher's own
note on what the evidence covers.

## The benchmark

The baseline is `single`: the docs/05 agent with the same two MCP tools, the
same model and the same 22 questions as docs/11. Both systems ran four times,
sequentially and interleaved. Correctness was graded by the judge for Q and O
and by regex for M. Groundedness was judged against the evidence each system
had actually retrieved. Every model call was counted by a usage callback, so
the supervisor's and the verifier's calls are in the bill.
[Report](../evals/results/multi_eval_2026-12-04_1826.md) ·
[raw records](../evals/results/multi_eval_2026-12-04_1826.json).

| 80 graded answers each (Q, O, M × 4 runs) | single | multi |
|---|---|---|
| Correctness pass / partial / fail, judge | 77 / 3 / 0 | 70 / 10 / 0 |
| Groundedness pass / partial / fail, judge | 71 / 9 / 0 | 73 / 7 / 0 |
| **Groundedness, judge errors corrected by hand** | **71 / 9 / 0** | **77 / 3 / 0** |
| Refusals (Q9, Q10, O1–O5) | 28 / 28 | 28 / 28 |
| Corpus questions (M1–M5) | 20 / 20 | 20 / 20 |
| Median seconds, all / content questions | 2.4 / 3.2 | 8.7 / 11.0 |
| **Cost per answer**, all / content questions | **$0.0046** / $0.0074 | **$0.0132** / $0.0207 |
| Input tokens (of which cached) · output tokens, 88 answers | 145k (36k) · 8.7k | 566k (222k) · 27.7k |

The hand correction concerns four `multi` answers to Q6. The answer says the
evidence leaves open whether BERT fine-tuning freezes the weights. The judge
read that as the claim that it does. Passes were not re-read.

The costs use OpenAI list prices: gpt-4o at $2.50 / $10.00 and gpt-4o-mini at
$0.15 / $0.60 per million input / output tokens, with cached input at half
price. The gpt-4o-mini prices reproduce docs/09's Langfuse-measured $0.000200
per answer to the cent, and a test pins that. Check the gpt-4o prices before
quoting the dollar figures. The token counts do not depend on them. The
verifier's share of the bill is 1.4%.

## Finding 1: grounded more often, from two different places

`single` added claims the evidence did not carry in 9 of 80 answers. `multi`
did so in 3. Two questions account for almost all of the difference, and the
mechanism is different in each:

- **Q2, the verifier.** Both systems first wrote "the scaling helps keep the
  gradients in an effective range for learning". The paper says the dot
  products push the softmax into regions with *extremely small gradients*. The
  rest is a plausible paraphrase that goes further than the text. `single`
  shipped it 4 times out of 4. In `multi`, the gpt-4o-mini verifier flagged it
  and the writer revised.
- **Q3, the researcher.** The eval set calls this its most valuable question.
  `single`'s search did not retrieve any passage that names Next Sentence
  Prediction. It named NSP anyway and described it, from memory, in 4 of 4
  runs. The judge was right to mark that as unsupported. `multi`'s researcher
  searched with different wording and retrieved a passage that names both
  tasks, and the writer cited it.

So the gain is real, but "multi-agent" is the wrong name for it. One part is a
check before the answer goes out. The other is a role that only collects
evidence and does it more thoroughly. Both could be added to a single agent.

## Finding 2: lower correctness, one trade-off and one bug

`multi` lost correctness points on three questions:

- **Q6, a trade-off (4 of 4 runs).** Asked whether LoRA or BERT fine-tuning
  freezes the weights, both systems had the same evidence. LoRA page 1 says
  that *fine-tuning updates all the parameters*, in general, not about BERT.
  `single` made the step to BERT. The judge accepted it as both correct and
  grounded, and it is a fair reading. `multi`'s writer refused to make it.
  The reason is its own prompt: "never infer a fact the evidence does not
  state". That rule was written to stop the docs/11 failure, where the highest
  page retrieved became the length of the paper. It does stop that failure,
  and here it also stops a legitimate generalisation. This is the same
  tension docs/10 found between its two judges, now inside one system.
- **Q4, terseness (3 of 4).** "BERT masks 15% of the input tokens" leaves out
  "at random". The judge is strict here, but by the rubric it is correct to be.
- **Q2, a bug (3 of 4).** The revised answers contained the reviewer's own
  instructions: *"the claim … should be removed or stated as unsupported by
  the evidence"*. The revision prompt now says to return only the answer and
  never to mention the review.
  [Re-run of Q2 with the fix](../evals/results/multi_eval_2026-12-04_1846.md):
  4 of 4 pass on both correctness and groundedness, two of them after a clean
  revision.

Corrected for the bug, `multi` would sit at about 73 / 7 / 0 on correctness
against `single`'s 77 / 3 / 0. That number is not measured as a whole, because
the full benchmark was not repeated. The Q2 re-run is.

## Finding 3: the supervisor was mostly decoration

The supervisor made 345 routing decisions for 88 questions, about four gpt-4o
calls per answer just to decide who goes next. The guards overruled 78 of
those decisions:

| Override | Count | What the supervisor wanted |
|---|---|---|
| `researcher → writer / verifier / finish` | 37 | a third research run |
| `writer → finish` | 30 | another draft of a finished or verified answer |
| `writer → verifier` | 11 | a rewrite without any feedback |

The choices that got through and differ from a fixed pipeline
(research → write → verify → revise once) are these:

- **Skipping research** for Q10 (4 runs) and O2 (2 runs). Both are trivial
  out-of-corpus questions, and the writer refused correctly. `single` also
  skipped its tools there.
- **A second research run** on O3, O4 and Q9 in every run. All three are
  out-of-corpus questions. The second run found nothing, and the answer was
  the same refusal that `single` gave after one search.

None of these changed an outcome. A fixed graph with the same guards would
have produced the same answers without the routing calls. A deterministic
pipeline is the better design for this task. An LLM supervisor earns its cost
when the next step really depends on content. That would be the case with
several kinds of tools, or with tasks that branch. "Answer a question from six
papers" is not such a task.

## Finding 4: the first live run is where the design came from

Before the benchmark, `python src/multi_agent.py` was run on four questions.
Three of the four exposed a flaw: the small-talk loop, the unverified refusal
and the duplicate research. Each became a guard or a change to the prompt
before any measurement was made. The Q2 bug came from reading the benchmark
answers, not from its numbers. The score said "partial", and only the text
showed why.

## What this does not show

- **One model, one corpus.** A weaker writer model would leak more, which
  would make the verifier worth more. Neither was tested.
- **Correctness after the fix was measured for Q2 only.** The 73 / 7 / 0 above
  is arithmetic, not a run.
- **Hand correction covered the judge's non-passes only.** A passed answer
  that should have failed would not have been caught.
- **The supervisor's token share is not separated.** The usage callback counts
  per model, and the supervisor, researcher and writer all run on gpt-4o. The
  call count is exact (345). Its share of the bill is not measured.
- **Latency is sequential.** The roles run one after another by design.
  Running research and verification in parallel was not attempted.

---

[← back to the README](../README.md)
