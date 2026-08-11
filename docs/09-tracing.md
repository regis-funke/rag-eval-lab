# 09 — Tracing, and the number the harness could not see

**Decision: optional Langfuse tracing on the chain, the agent, the API and the
sweep. Off unless two environment variables are set.**

## What was missing

`evaluate.py` has measured retrieval latency, generation latency and
characters of context since the first sweep. Every conclusion in docs/01–03
rests on those three numbers. None of them is money.

Context length is a proxy for cost, and it is a decent one within a single
model — the k=7 configuration sending 76% more context is obviously more
expensive than k=4. Across models it is a bad proxy and gets worse the further
apart the models are: tokenizers differ, input and output are priced
differently, and docs/08 has just shown that Nova answers the same questions at
roughly four times the length of `gpt-4o-mini`. Same context in, very different
bill out. The harness cannot see that, because token counts come back in the
provider's response and nothing here was reading them.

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

*Pending a traced run.* The table docs/08 could not fill:

| | context chars (mean) | input tokens | output tokens | cost per answer |
|---|---|---|---|---|
| openai:gpt-4o-mini | 3,644 | *pending* | *pending* | *pending* |
| bedrock:eu.amazon.nova-2-lite-v1:0 | 3,644 | *pending* | *pending* | *pending* |

The prediction, written before the run so it can be wrong in public: input
tokens will be close, since the context is identical by construction and only
tokenization differs, while output tokens will diverge sharply — Nova's answers
in the docs/08 sweep run several times longer for the same question. If cost
per answer tracks output length rather than context length, then the k and
chunk-size tuning that consumed most of the effort in docs/02 was optimising
the cheaper half of the bill.

The agent is the other place worth reading, and the more interesting one: a
run with three tool calls pays for three retrievals plus a longer conversation,
and the searches-per-question count in docs/05 summarises exactly that away.
