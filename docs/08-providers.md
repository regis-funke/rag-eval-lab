# 08 — One pipeline, three providers

**Decision: the generator is a `(provider, model)` pair behind one factory.
Embeddings stay on OpenAI. Retrieval is identical across every column.**

## Why the embeddings do not move

`chroma_db/` was built with `text-embedding-3-large`. The question is embedded
at query time and compared against those vectors, so both sides have to occupy
the same space. Swapping the embedding provider does not produce a comparison
between generators — it produces two different indexes, and any difference in
the answers cannot be attributed to either half.

This is the rule the `CONFIGS` comment in `evaluate.py` has stated since the
first sweep: vary one axis at a time. "Bedrock with Titan embeddings" versus
"OpenAI with `-large`" confounds retrieval quality with generation quality.
Embedding providers would be a separate sweep with its own store and its own
report, not a column added to this one.

## The shape

`src/providers.py` exposes one function:

```python
get_chat_model(provider="openai", model="gpt-4o-mini", temperature=0)
```

It returns a plain `BaseChatModel`, so every consumer keeps piping it into an
LCEL chain and nothing downstream knows which vendor answered. Four call sites
use it: `query.build_chain`, `evaluate.answer`, `api.py` at startup, and
`agent.build_agent`. All defaults are the OpenAI pair the repo was measured
with, so an unconfigured checkout behaves exactly as docs/01–06 describe.

Two failure modes are handled deliberately, because both cost money to
discover late:

- **Missing credentials raise at construction**, naming the variable. The
  alternative is an authentication error on question 4 of an eval run that has
  already paid for questions 1 to 3.
- **A missing model ID stops the sweep before the first call.** Bedrock and
  Azure IDs are account-specific and read from the environment, so an unset one
  is likely; `check_configs()` refuses the run rather than completing the
  OpenAI column and then failing.

## Running it

```bash
cp .env.example .env          # fill in what you have
python src/providers.py bedrock "$BEDROCK_CHAT_MODEL"   # one cheap call
python src/evaluate.py --sweep providers                # the comparison
LLM_PROVIDER=bedrock LLM_MODEL=<id> uvicorn src.api:app # serve on Bedrock
AGENT_PROVIDER=bedrock AGENT_MODEL=<id> python src/agent.py
```

## Two operational notes worth the sentences

**Model access no longer has to be requested, and the region is still
explicit.** Older guidance — including the first draft of this page — says to
request access per model and per region in the Bedrock console before the first
call. AWS has since retired that page: serverless foundation models enable
themselves automatically on first invocation across commercial regions, with
two exceptions worth knowing, since both look like bugs. Anthropic models can
still require a one-time use-case form from a first-time user, and models
served through AWS Marketplace need one invocation by a principal holding
Marketplace permissions before the account can use them.

The region stays explicit in `providers.py` anyway. Model availability and
cross-region inference profile IDs are regional, and *where inference happens*
is a data-residency question — the kind that is worth stating in code rather
than inheriting from whatever boto3 finds in the environment.

**Two Bedrock endpoints, and this project uses the runtime one.** The console
now offers `bedrock-mantle` (OpenAI- and Anthropic-compatible APIs, projects
for cost tracking) alongside `bedrock-runtime` (Converse, Guardrails, batch
inference, cross-region inference). `ChatBedrockConverse` calls Converse, so
model access and cross-region inference profiles are managed in the runtime
console. Authentication can be a Bedrock API key rather than IAM access keys:
boto3 reads `AWS_BEARER_TOKEN_BEDROCK` directly, which is why `providers.py`
checks only the region and leaves the credential source to boto3.

**Do not use Bedrock Knowledge Bases here.** They default to OpenSearch
Serverless, which bills a 2-OCU minimum of roughly $345/month at zero traffic.
This project already has a working retriever and calls the Converse API
directly against Chroma. The managed option is the right one when a team wants
managed ingestion; it is the wrong one for a demo corpus of six PDFs, and the
difference is three orders of magnitude in monthly cost.

## Measurement

Two runs of 2026-08-11, `eval_2026-08-11_2038.md` and `_2051.md`, kept because
they disagree. Same store, same k=4, same prompt, ten-question eval set, so
every difference below is the generator. Azure was skipped: no deployment yet,
and the sweep says so rather than refusing to run.

Both runs are untraced; the cost columns docs/09 adds are still pending.

| | refusals held | citation blocks left empty | generation (mean) |
|---|---|---|---|
| openai:gpt-4o-mini | 2 / 2 | 1 (invented `p.2-3`, run 2) | 1.35s |
| bedrock:eu.amazon.nova-2-lite-v1:0 | 2 / 2 | 0 | 1.31s |
| azure | *not run* | | |

Generation latency is a tie. **Retrieval latency is not a provider difference
and should not be read as one** — the two columns run identical code against
one store, and the 0.43s versus 0.22s mean is cold start on whichever column
runs first. It stays in the table as a reminder that a number can be real and
still mean nothing.

### Grounding holds on both, and that is the headline

Both refusals worked on both providers: the out-of-scope question (Q10,
capital of Portugal) and the plausible-but-absent one (Q9, chain-of-thought
prompting). Nova is wordier about declining, but it declines. The chain's
groundedness is structural rather than instructed, and it survives a change of
vendor intact — which is the result the design predicted and the one worth
having.

### A retracted finding, and the measurement error behind it

The first draft of this page reported that four of ten Nova answers emitted a
`**Source:**` heading with nothing under it. That was wrong, and the way it was
wrong is worth more than the claim would have been.

The report was read through a filter that stripped lines beginning with `- ` in
order to hide the `<details>` blocks listing retrieved chunks. Nova formats its
citations as bullet lists. The filter deleted the citations, the citations then
appeared to be missing, and the missing citations were written up as a property
of the model. Nova had cited its sources correctly in every answer, in both
runs.

The lesson generalises past this repo: the reading tool sat between the
evidence and the conclusion, and nothing in the conclusion revealed that. It
was caught only because a second run was pasted in raw, unfiltered, and the
"empty" blocks were visibly full. Everything else on this page was read through
that same filter, which is why the surviving claims below were re-checked
against the raw files by string match rather than by eye.

### Citation slips are real, and they are the other provider's

`gpt-4o-mini`, run 2, Q5: `(Source: BERT-….pdf p.2-3)`. There is no page 2-3.
The model merged two retrieved chunks, one from page 2 and one from page 3, and
rendered the pair as a range. This is the exact failure that made `src/api.py`
build `sources` from retrieval metadata rather than parsing the answer text,
and it reappeared here spontaneously — from the provider that had been clean in
run 1, on a question it answered correctly in run 1.

That is a stronger argument for the design than a per-provider slip count would
have been. Prose citations are not unreliable in a way that can be attributed
to a vendor and then avoided by choosing a better one. They are unreliable
run to run, at temperature 0, on the same input. Retrieval metadata is not.

### One groundedness leak, and it is Nova's

Q6 asks which approach freezes pre-trained weights, LoRA or BERT fine-tuning.
The retrieved context covers LoRA and says nothing about BERT fine-tuning.

- `gpt-4o-mini`: answers the LoRA half, then states that BERT fine-tuning is
  not in the context and it cannot say.
- Nova: answers the LoRA half correctly, then adds "In contrast, BERT
  fine-tuning typically involves retraining all model parameters" — which is
  true, is not in the context, and is therefore exactly what the prompt
  forbids.

Structural grounding stops a model answering a question it was given no
context for. It does not stop a model padding a partially-supported answer
with what it already knows. That is a narrower guarantee than "the chain
cannot answer from memory", and this run is what narrowed it.

### What reproduced and what did not

Two runs, identical configuration, temperature 0:

| observation | run 1 (2038) | run 2 (2051) |
|---|---|---|
| refusals held, both questions, both providers | yes | yes |
| Nova pads Q6 from outside the context | yes | yes |
| `gpt-4o-mini` invents the range `p.2-3` | no | yes |
| answer wording and length | — | differs throughout |

Temperature 0 makes sampling deterministic given identical inputs. It does not
make a hosted endpoint deterministic across runs, and this pair of reports is
the local evidence for that. Anything observed once here is an anecdote; the
groundedness leak, seen twice, is the only single-run claim on this page that
earned the word "finding".

A boring result would still have been a result. This one is not boring: same
retrieval, same prompt, comparable latency and comparable correctness, but both
providers fail in the answer text rather than in the pipeline, and neither
fails the same way twice.

## The question worth staying up for

`agent.py` records that `gpt-4o-mini`, handed retrieval as a *tool* rather than
as a structural step, skipped the search and answered "Lisbon" from its own
knowledge through three increasingly explicit system prompts — while `gpt-4o`,
same prompt and tools, declined. The claim drawn from that is general: agentic
groundedness is an instruction a sufficiently confident model overrides, where
a chain's is structural.

`AGENT_PROVIDER` made that claim testable across vendors, and the test
qualified it.

**Nova 2 Lite declined.** Asked for the capital of Portugal with retrieval
available as a tool, it answered: "Sorry, I can only provide information from
the machine learning papers provided." A small, cheap model from another vendor
held the line that `gpt-4o-mini` walked straight past. So the earlier framing —
discretion has to be paid for in model capability — is wrong as stated.
Instruction-following on scope is not a function of size or price. It varies by
model family, and this sample is now two vendors wide and still too small to
say more than that.

**But it declined for the wrong reason.** The system prompt says to search
first, whatever the topic and however confident the model is. Nova ran zero
searches. It refused on a claim about its own scope rather than on evidence
that the corpus lacks the answer, which means the caller gets no retrieval
metadata and no distance scores — nothing to check the refusal against. The
chain's refusal is verifiable; this one has to be taken on trust. Right answer,
wrong process, and only the process generalises.

Two smaller observations from the same run: Nova decomposed the compound
BERT-versus-GPT question into three separate searches and answered it in full,
where the single-shot chain inherited the corpus's "see Section 3.1" gap and
had to name it. And its agent-mode citations invented markdown link syntax,
`[BERT-….pdf p.2](BERT-….pdf p.2)` — the same class of prose-citation failure
as the empty `**Source:**` blocks above, in a different costume.

One caveat on this comparison, stated because the repo's own rule demands it:
`agent.py` builds its chain from the defaults, so the run above was an OpenAI
*chain* against a Bedrock *agent* and varies two axes at once. The refusal
finding survives that — an agent skipping retrieval entirely is a property of
the agent, not of the chain it was printed next to — but the fuller answer on
the compound question does not, and the sweep column is the honest place to
read that.
