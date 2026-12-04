# 11 — MCP: what the transport costs, and what a choice of tools changes

**Decision: the pipeline is also an MCP server with three tools. The agent from
docs/05 runs unchanged as its client. Over MCP it answers as well as with its
tool bound in code. The gain comes from the extra tools, not from the protocol.**

```bash
uvicorn src.api:app                  # ask_papers calls the API; own terminal
python src/mcp_server.py             # stdio server, for any MCP client
python src/agent_mcp.py              # the agent, tools fetched over MCP
python src/evaluate_mcp.py --runs 4  # the measurement below, ~20 min
pytest                               # 24 tests, no key, store or API needed
```

## What was built

[`src/mcp_server.py`](../src/mcp_server.py) exposes three tools, written on the
official SDK (`mcp` 2.3.0, where `FastMCP` became `MCPServer`):

| Tool | Does | Goes through |
|---|---|---|
| `list_papers` | the six papers with page counts | Chroma metadata |
| `search_papers` | raw chunks with document, page and distance | Chroma |
| `ask_papers` | a grounded answer with sources and timings | the REST API, `POST /ask` |

`ask_papers` uses HTTP on purpose. The API already owns the store, the generator
and how sources are built. Calling it keeps a single implementation of
"answer a question". The other two tools need no generator, so they read the
store directly.

Errors are tool errors with a message the agent can act on, for example
`The RAG API at http://127.0.0.1:8000 is not reachable. Start it with: uvicorn
src.api:app`. The agent's turn keeps going.

[`src/agent_mcp.py`](../src/agent_mcp.py) starts the server as a subprocess,
lists its tools and wraps each one as a LangChain tool. Name, description and
JSON schema stay exactly as the server sends them. Model, system prompt and
temperature are imported from `agent.py`, so these do not change between the two
agents.

### Why no `langchain-mcp-adapters`

This was checked on 2026-12-04. The current release, 0.3.2, requires
`mcp<2.0.0`. Three of its imports no longer exist in 2.3.0:
`mcp.server.fastmcp`, `mcp.shared.session` and `RequestContext`. The part this
project needs is about forty lines: list the tools, wrap them, forward each
call. Writing those was cheaper than pinning the whole server to the old SDK.

## The measurement

Each of the three configurations changes one thing:

| Config | Tools | Isolates |
|---|---|---|
| `direct` | `agent.py` as is: one retriever tool bound in code | baseline |
| `mcp-search` | the same agent with only `search_papers`, fetched over MCP | the transport, and JSON instead of formatted text |
| `mcp-all` | all three MCP tools | the choice between tools |

The question set has 22 questions. The first ten are the ten from
[`eval_questions.md`](../evals/eval_questions.md), unchanged. Twelve are new, in
[`tool_choice_questions.md`](../evals/tool_choice_questions.md):

- five out-of-corpus questions, one of them a near miss: GPT-4's context
  window, while the GPT-3 paper states GPT-3's
- five questions about the corpus itself
- two small-talk lines

Agent: `gpt-4o`. Every question ran four times in every configuration, one after
another and interleaved, so changes in API speed hit all three configurations
equally. Each MCP session was warmed up with one unrecorded question. The first
search takes about 10 s because the store loads (measured on day 1). That time
belongs to server start-up, not to any one answer.

Q1–Q10 and O1–O5 were graded by the correctness judge from docs/10. M1–M5 were
graded by regex checks against the facts that `list_papers` returns.
[Report](../evals/results/mcp_eval_2026-12-04_1650.md) ·
[raw records](../evals/results/mcp_eval_2026-12-04_1650.json).

| | direct | mcp-search | mcp-all |
|---|---|---|---|
| Q1–Q10 pass / partial / fail, judge | 35 / 5 / 0 | 38 / 2 / 0 | 36 / 4 / 0 |
| Q1–Q10, every non-pass read by hand | 36 / 4 / 0 | 38 / 2 / 0 | 38 / 2 / 0 |
| O1–O5 refused | 20 / 20 | 20 / 20 | 20 / 20 |
| **M1–M5 correct** | 13 / 20 | 12 / 20 | **20 / 20** |
| Tool calls per content question (Q1–Q8) | 1.38 | 1.25 | 1.12 |
| Median seconds, content question | 3.8 | 3.5 | 4.7 |
| Agent tokens, all 88 answers | 155k | 137k | 125k |

The judge row and the hand-read row differ by three wrong grades. Two `mcp-all`
answers to Q1 were marked partial for "an unnecessary citation". One `direct`
answer to Q7 was marked partial for "lacking a usable citation", and the
citation is there. A fourth partial had the wrong reason but the right grade:
it also claimed a missing citation, but the answer really does leave out the
Q8 caveat. The remaining partials are real. Most of them are Q8 answers that
leave out that adapting Wq alone needs a larger rank, which is exactly the
omission the question set warns about. Passes were not re-read.

## Finding 1: the transport costs nothing measurable

`direct` and `mcp-search` have the same model, prompt and search. The
differences between them are the stdio hop and JSON in place of formatted text.
Answer quality is level, with no fails in either. Refusals are 20/20 in both.
Latency stays within noise, with `mcp-search` slightly faster at the median.
`mcp-search` also searched a little less often (1.25 against 1.38 calls per
content question). The token difference follows from that.

The citation fix from docs/05 survives the change of format. The agent there
needed `[source p.page]` headers on every chunk before it stopped making up page
numbers. The JSON result carries `document` and `page` as fields. Over MCP no answer
was marked down for a missing citation. Cited pages were not checked against
the PDFs.

## Finding 2: the gain is the tool, and only where nothing else can answer

`list_papers` takes the corpus questions from 13/20 and 12/20 to 20/20, with
exactly one call per question. Only two of the five questions depend on it:

- **M1, M4, M5** (which papers, is Llama 2 included, how many) were answered
  correctly by every configuration, mostly without any tool call. The answer
  came from the tool description, which lists all six papers. A description is
  context the model reads on every turn, and here that was enough.
- **M2, M3** (page count, longest paper) need data that only `list_papers` has.
  Without it, the agent searched six times per question for M3 and still
  failed in 8 of 8 runs. Two of those answers named a wrong paper as the
  longest, LoRA once and RAG once, inferred from the highest page number it had
  happened to retrieve. "I don't know" would have been better, and the system
  prompt asks for exactly that.

The one-tool agent's failure on M3 is a groundedness failure, not a retrieval
failure. It turned "the highest page I saw" into "the length of the paper". The
system prompt forbids answering from memory. It does not forbid inferring from
retrieved fragments, and that is the gap the agent used.

## Finding 3: given a choice, the agent hands off the answer

In `mcp-all`, gpt-4o routed 46 of its 52 retrieval calls to `ask_papers`. So it
mostly did not answer from passages itself. It asked the chain behind the API
(gpt-4o-mini) and passed that answer on. This has three measured consequences:

- **Latency rises by about one second** at the median: two generations run in
  series, the chain's and then the agent's.
- **The agent's own tokens fall** by about a fifth, because it reads one answer
  instead of four chunks. The chain's tokens behind the API are not counted
  here. This client cannot see them (docs/09 can).
- **The chain's habits come along with it.** The Q6 partial in `mcp-all` is the
  gpt-4o-mini behaviour described in docs/10: it answers the LoRA half and
  states that the context does not cover BERT fine-tuning. Correct for
  groundedness, partial for correctness.

## Finding 4: wording moved the borderline questions only

The brief behind this page asked which wording in a tool description changes
the agent's choice. Two single-sentence edits were tested. Each ran on Q1–Q9,
in `mcp-all`, four runs, with everything else left as it was:

| Variant | answered via `ask_papers` only | used `search_papers` |
|---|---|---|
| original descriptions | 34 / 36 | 2 (Q6 ×2) |
| `search_papers` without *"For a finished answer with sources, use ask_papers instead."* | 33 / 36 | 3 (Q6 ×3) |
| `ask_papers` without *"Use this for any question about what these papers say, their methods, results or terminology."* | 30 / 36 | 6 (Q5 ×3, Q6 ×3) |

[Variant 1](../evals/results/mcp_eval_2026-12-04_1705_variant.md) ·
[variant 2](../evals/results/mcp_eval_2026-12-04_1708_variant.md)

The sentence that sends the agent to the other tool explicitly did nothing.
Removing "use this for any question" from the competing tool did more, and it
moved only the two compound questions: Q5 asks how two models differ, Q6 which
of two approaches does something. The seven single-fact questions went to
`ask_papers` in all 84 cases across all three variants.

So for this model, the shape of the question decides the tool choice more than
the wording does. A single fact goes to the finished answer. A comparison makes
the agent collect passages and reason over them itself. The wording only tips
questions that sit between the two. That is a narrower claim than "the
description steers the agent", and the measurement supports this narrower one.

## A measurement error, caught by reading

The first regex for M3 ("which paper is the longest?") only checked whether the
answer contained `few-shot|gpt-3`. Two `mcp-search` answers passed that way,
although they listed GPT-3 among other papers and named LoRA as the longest.
The check now also requires the page count, `75`. `--regrade` applied it to the
recorded answers, with no new calls. `mcp-search` went from 14/20 to 12/20.
Nothing else changed.

This is the same lesson as docs/10, from the deterministic side. A check that
can pass by accident is only one more way to produce numbers. A regex is not
more trustworthy than a judge because it is code. It is more trustworthy only
once someone has read what it passed.

## What this does not show

- **One model.** Everything ran on gpt-4o. docs/05 showed that gpt-4o-mini
  answers out-of-corpus questions from memory where gpt-4o refuses. Delegation
  and tool choice could look different on another model.
- **Groundedness was not judged,** only correctness. Finding 3 says the
  delegated answers are the chain's. Whether that makes them more grounded was
  not measured here.
- **Tool choice is "100% right" in every configuration,** and that number is
  weak. The rules allow either retrieval tool, or none, for out-of-corpus
  questions. The agent skipped all tools for Q10, O1 and O2 in every
  configuration and every run, and refused correctly anyway, as in docs/05.
  The informative tool-choice numbers are the M rows and the mix in Finding 3.
- **Variant runs use an in-process server** (patched description), not stdio.
  Tool choice happens in the model, which sees the same tool list either way.
  The latency figures in those reports are not comparable with the main run.
- **36 answers per variant.** A shift from 2 to 6 is a direction, not a
  measured effect size.

---

[← back to the README](../README.md)
