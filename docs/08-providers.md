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

Four runs: `eval_2026-08-11_2038.md` and `_2051.md`, then
`eval_2026-08-12_1203.md` and `_1251.md`. Same store, same k=4, same prompt,
ten-question eval set, so every difference below is the generator. Azure was
skipped: no deployment yet, and the sweep says so rather than refusing to run.

Runs 1 and 2 are untraced. Runs 3 and 4 carry the token counts, and run 4 the
cost, in docs/09.

| | refusals held (4 runs) | Q5 citation | generation, runs 1 / 3 / 4 |
|---|---|---|---|
| openai:gpt-4o-mini | 8 / 8 | degraded 4 / 4 | 1.35s / 2.13s / 1.34s |
| bedrock:eu.amazon.nova-2-lite-v1:0 | 8 / 8 | clean 4 / 4 | 1.31s / 1.53s / 1.78s |
| azure | *not run* | | |

**Generation latency has now produced a tie, an ordering and its reverse.** Run
1 was a tie. In run 3 `gpt-4o-mini` was slower, 2.13s to 1.53s. In run 4, an
hour later on identical inputs, it was faster, 1.34s to 1.78s. Ten questions do
not measure the latency of a hosted endpoint, and three inconsistent results
are the local evidence for that.

**Retrieval latency is not a provider difference at all and should not be read
as one.** The two columns run identical code against one store. The 0.48s
versus 0.21s mean in run 3 is cold start on whichever column runs first: drop
the two warm-up questions and it is 0.23s versus 0.20s. It stays in the reports
as a reminder that a number can be real and still mean nothing.

Nova's answers run **2.2x to 2.4x longer** than `gpt-4o-mini`'s, measured in
runs 3 and 4 in both tokens and characters. That is the number behind "wordier"
below. It costs more than the ratio suggests, because Nova prices output at 8.4
times its input where `gpt-4o-mini` charges 4 times: docs/09 has the split, and
the answer is that Nova is **4.8x more expensive per answer** here.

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
of the model. Nova had cited its sources correctly in every answer, in all four
runs.

The lesson generalises past this repo: the reading tool sat between the
evidence and the conclusion, and nothing in the conclusion revealed that. It
was caught only because a second run was pasted in raw, unfiltered, and the
"empty" blocks were visibly full. Everything else on this page was read through
that same filter, which is why the surviving claims below were re-checked
against the raw files by string match rather than by eye.

### Citation slips are real, they are one provider's, and they are always Q5

`gpt-4o-mini`'s citation on Q5 has been wrong in **all four runs**, in two
different ways:

| run | `gpt-4o-mini`, Q5 citation |
|---|---|
| 1 (2038) | `(Source: BERT-….pdf)` — document, no page |
| 2 (2051) | `(Source: BERT-….pdf p.2-3)` — a page range that does not exist |
| 3 (1203) | `(Source: BERT-….pdf)` — document, no page |
| 4 (1251) | `(Source: BERT-….pdf)` — document, no page |

Nova cited document and page correctly on every question in every run.

Q5 is the cross-reference trap: *how does BERT's pre-training objective differ
from GPT's*. The answer legitimately rests on several chunks from different
pages, and that is exactly where this model's prose citation gives way. Three
times it dropped the page rather than choose between them. Once it merged
pages 2 and 3 into the range `p.2-3`, which reads like a citation and is not
one.

An earlier draft of this page called the slips unpredictable, on the evidence
of two runs. Four runs say the opposite and say something more useful: the
failure is **a function of the question**, not of the run. It appears whenever
one answer has to cite several pages at once, and it is reproducible enough to
be demonstrated on demand.

That is a stronger argument for `src/api.py` than unpredictability was. If
prose citations failed randomly, better prompting or a better model might fix
them. They fail structurally, on the questions where a citation is most load
bearing, from the more accurate of the two models. Retrieval already knows
exactly which chunks it returned, and `sources` is built from that metadata
rather than parsed out of the answer, which is why the API is unaffected by
everything in this table.

### One groundedness leak, Nova's, and one that was a misread page label

**Q6, in four runs out of four.** The question asks which approach freezes
pre-trained weights, LoRA or BERT fine-tuning. The retrieved context covers
LoRA and says nothing about BERT fine-tuning.

- `gpt-4o-mini`: answers the LoRA half, then states that BERT fine-tuning is
  not in the context and it cannot say.
- Nova: answers the LoRA half correctly, then adds "In contrast, BERT
  fine-tuning typically involves retraining all model parameters" — which is
  true, is not in the context, and is therefore exactly what the prompt
  forbids.

**Q5, in two runs out of four: not a leak. Corrected December 2026.** Nova's
answer to the BERT-versus-GPT question includes: "GPT introduces `[SEP]` and
`[CLS]` tokens only at fine-tuning time." This page originally said that
sentence lives on BERT's page 14 while the chunks retrieved for Q5 were pages 2
and 3, and called it the worse leak: the model reciting the source document from
memory.

That was wrong. The BERT PDF numbers its appendix from 1 again, so its page
labels run `1 … 11, 1, 2, 3, …`. One of the chunks retrieved for Q5 was physical
page 14, labelled "3", and the report cited it as `p.3`. The sentence was in the
context, word for word, in both runs. Reading `p.3` as main-body page 3 was the
grader's mistake, not the model's. It was found in docs/15, by reading the
claims Ragas marked supported against the rebuilt context.

Structural grounding stops a model answering a question it was given no context
for. It does not stop a model padding a partially-supported answer with what it
already knows: Q6 shows that in all four runs. The stronger claim this page used
to make, that a model will quote the very document under retrieval from memory,
rested on Q5 alone and does not stand.

### What reproduced and what did not

Four runs, identical configuration, temperature 0:

| observation | run 1 (2038) | run 2 (2051) | run 3 (1203) | run 4 (1251) |
|---|---|---|---|---|
| refusals held, both questions, both providers | yes | yes | yes | yes |
| Nova pads Q6 from outside the context | yes | yes | yes | yes |
| Nova states the p.14 sentence on Q5 (in context: labelled `p.3`, see above) | no | no | yes | yes |
| `gpt-4o-mini`'s Q5 citation is degraded | yes | yes | yes | yes |
| ...by inventing the range `p.2-3` | no | yes | no | no |
| every answer cites its document, both providers | yes | yes | yes | yes |
| answer wording and length | — | differs throughout | differs | differs |

Temperature 0 makes sampling deterministic given identical inputs. It does not
make a hosted endpoint deterministic across runs, and the wording moves every
time. What does not move is more interesting than what does.

**Two failures reproduce in all four runs, and neither is random.** Nova pads
Q6 from outside the context. `gpt-4o-mini` degrades its citation on Q5. Both
are properties of a specific model meeting a specific question shape — a
partially-supported comparison in one case, a multi-page answer in the other —
and both were invisible until the same configuration was run four times.

A third failure was reported here, Nova reciting page 14 on Q5 in half the
runs, found by checking a claim against the source PDF. It was not a failure:
the page had been retrieved, under the label "3" (above). Checking against the
PDF was right; checking against the page labels in the report was not enough,
because a label is not a page.

That is the argument for running an eval set more than once. A single run
produces ten answers and no way to tell a property from an accident. The first
two runs here disagreed about the page range and led to a claim about
randomness that four runs then reversed. Everything on this page that survived
did so by repeating.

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
