# 09 — Tracing, and the number the harness could not see

**Decision: optional Langfuse tracing on the chain, the agent, the API and the
sweep. Off unless two environment variables are set.**

## What was missing

`evaluate.py` has measured retrieval latency, generation latency and
characters of context since the first sweep. Every conclusion in docs/01–03
rests on those three numbers. None of them is money.

Context length is a proxy for cost, and it is a decent one within a single
model — the k=7 configuration sending 76% more context is obviously more
expensive than k=4. Across models it is a worse proxy: tokenizers differ, input
and output are priced differently, and docs/08 shows Nova answering the same
questions at more than twice the length of `gpt-4o-mini`. Same context in, a
different bill out. The harness cannot see that, because token counts come back
in the provider's response and nothing here was reading them.

Tracing reads them. That is the whole reason this page exists: not
observability as a checkbox, but the one axis of the comparison that was being
estimated rather than measured.

## Why Langfuse and not LangSmith

LangSmith would have been less code — one environment variable and the
LangChain integration traces itself. It is also tied to the framework this
pipeline happens to be built on, and docs/08 exists precisely because the
pipeline should not be tied to any single vendor. Tracing the swap through a
LangChain-owned backend would have undone that on the observability axis while
fixing it on the generation axis.

Langfuse is self-hostable, accepts traces from things that are not LangChain,
and its managed offering has an EU region — the same reason the Bedrock region
is pinned rather than inherited. The price is an explicit callback handler
instead of an implicit one, which is `src/tracing.py`, and that file is short.

## The shape

```python
from tracing import callbacks
chain.invoke(question, config={"callbacks": callbacks()})
```

`callbacks()` returns `[]` when the keys are unset, so every call site passes it
unconditionally and there is exactly one code path whether tracing is on or
off. Three rules the module holds to:

- **Half-configured counts as off.** A public key without a secret key would
  otherwise fail inside the callback on the first LLM call, which is a
  confusing place to discover a missing variable.
- **A tracing failure degrades to no tracing.** Import errors and construction
  errors print a warning and return no callbacks. Observability must not be
  able to take down the thing it observes.
- **Flush before a short process exits.** The SDK batches in a background
  thread, so a sweep that finishes and exits immediately can drop its last
  traces — an eval run that completed and reported nothing.

Sweep runs are tagged with the configuration name, provider and model, which is
what makes cost per configuration readable rather than one undifferentiated
pile of generations.

## Setup

```bash
# cloud.langfuse.com (EU) or self-hosted; create a project, copy both keys
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
python src/tracing.py          # prints the host and confirms the handler builds
python src/evaluate.py --sweep providers
```

## Measurement

Two traced runs, `eval_2026-08-12_1203` and `_1251`: ten questions each, two
providers, same store, k=4, temperature 0. Forty `GENERATION` observations
exported from Langfuse. The table docs/08 could not fill, from `_1251`:

| | context chars (mean) | input tokens | output tokens | cost per answer |
|---|---|---|---|---|
| openai:gpt-4o-mini | 3,644 | 1,053 | 69 | $0.000200 |
| bedrock:eu.amazon.nova-2-lite-v1:0 | 3,644 | 1,065 | 168 | $0.000965 |

The first run's Bedrock cost came back empty, and why is worth the sentence.
Langfuse infers cost by regex-matching the model string against its model
definitions, and it ships definitions for OpenAI, Anthropic and Google;
`eu.amazon.nova-2-lite-v1:0` matched none of them. A custom definition fixed
it, priced from AWS's **Geo cross-region inference** column at $0.39 and $3.27
per million input and output tokens. The `eu.` prefix is a Geo profile;
Global cross-region inference is a separate and cheaper tier, and reading the
wrong one understates the bill by 30%. Costs are computed at ingestion and
never backfill, so the first run stays empty permanently and `_1251` is the run
with money in it.

Input token counts are identical across both runs, to the decimal, because the
retrieved context is deterministic. Only the answers move.

### The prediction, graded

Written on this page before the run, so that it could be wrong in public:

> input tokens will be close, since the context is identical by construction
> and only tokenization differs, while output tokens will diverge sharply […]
> If cost per answer tracks output length rather than context length, then the
> k and chunk-size tuning that consumed most of the effort in docs/02 was
> optimising the cheaper half of the bill.

**Input tokens would be close. Held, and more tightly than it was claimed.**
Nova's input is **+1.1% above `gpt-4o-mini` by total**, with the per-question
spread running from **−0.5% to +3.0%**. Two different tokenizers over
byte-identical context agree inside three percent in the worst case. Both
figures are quoted because the next paragraph turns on the difference between
them.

**Output tokens would diverge sharply. Direction right, magnitude wrong.** The
measured ratio is **2.18x in tokens and 2.17x in characters** in the first run
and **2.42x** in the second, not the "roughly four times" this page asserted
before either. Tokens and characters agreeing rules out a tokenizer artifact;
the estimate was simply too high.

Where the overestimate came from is the useful part. Per-question ratios range
from **0.88x to 7.50x** — Nova is the more concise of the two on Q6 — and
averaging those ten ratios gives 2.84x, which is close to the figure that got
written down. That is the wrong statistic. The largest ratios sit on the
shortest answers: Q10 is 7.50x because a four-token "I don't know." became a
thirty-token refusal. Those are the cheapest answers in the set, they dominate
a mean of ratios, and they contribute almost nothing to the bill. The ratio of
totals is the one that matters, and it is 2.2x.

**Cost would track output length. True of one provider, false of the other,
and the split is the actual finding.**

| | output:input price ratio | output tokens | output share of the bill |
|---|---|---|---|
| openai:gpt-4o-mini | 4.0x | 69 | **20.9%** |
| bedrock:eu.amazon.nova-2-lite-v1:0 | 8.4x | 168 | **57.0%** |

For `gpt-4o-mini` the prediction is refuted. Context is nearly four fifths of
the bill, so the chunk-size and k tuning in docs/02 was working on the
expensive part rather than the cheap one. For Nova the prediction holds:
output is the majority of the bill, because Nova prices output at 8.4 times its
input and then emits well over twice as much of it.

So cost structure is not a property of this pipeline. It is a property of the
model's price sheet, and it inverts between two models answering the same
questions from byte-identical context. The docs/02 tuning was the right
priority for the model it was tuned on, and would be the wrong priority on
Nova, where the lever is answer length rather than context length.

The compounding is worth one number. Nova 2 Lite costs **4.8x more per answer**
than `gpt-4o-mini` here, despite being the cheaper-sounding model, because a
2.4x verbosity gap and an 8.4x output multiplier multiply.

### A paragraph this page used to contain

Before the Bedrock prices were available, this section closed by pricing Nova's
verbosity at `gpt-4o-mini`'s rates, arriving at 63.3% input to 36.7% output,
and concluding that input dominance "survives the obvious objection". The real
prices reverse it.

That is recorded here rather than deleted quietly, for the same reason the
retraction in docs/08 is. Holding one model's prices fixed while varying
another model's behaviour is not a robustness check. It is a way of asking a
question whose answer was already written, and it produced a confident sentence
that one lookup would have refuted.

### Two checks that came free

Traced latency matches the harness's own means in both runs: 2,110ms against
2.13s and 1,531ms against 1.53s in the first, 1,321ms against 1.34s and
1,776ms against 1.78s in the second. Two independent measurement paths agreeing
is a validation of the harness that no amount of re-reading its code would have
produced.

It also settles the latency question the other way. `gpt-4o-mini` was the
slower of the two in the first run and the faster in the second, on identical
inputs an hour apart. Three runs have now produced a tie, one ordering and its
reverse, which is as clear a statement as this eval set can make that ten
questions do not measure the latency of a hosted endpoint.

`input_cache_read` is 0 on all twenty generations, so no prompt caching
contaminated the comparison. Cached input is priced differently, and cache hits
on one side only would have made the input-cost figure meaningless.

The agent is the other place worth reading, and the more interesting one: a
run with three tool calls pays for three retrievals plus a longer conversation,
and the searches-per-question count in docs/05 summarises exactly that away.
