# 05 — Chain vs. agent: what discretion buys and what it costs

```bash
python src/agent.py     # runs four questions through both, side by side
```

The chain has retrieval wired in structurally — every question triggers a
search, because that is what the pipe does. The LangGraph agent gets retrieval
as a *tool* and decides whether to call it, how to word the query, and whether
one call was enough.

## Searches per question, measured

| Question | Chain | Agent |
|---|---|---|
| "Hi, how are you?" | 1 | **0** |
| LoRA rank | 1 | 1, reworded to `LoRA paper rank sufficient for adapting Wq and Wv` |
| BERT vs GPT objectives, and what are the two tasks | 1 | **2** — `BERT pre-training objective`, then `GPT pre-training objective` |
| "What is the capital of Portugal?" | 1 | **0** |

Two things the agent does that the chain cannot.

It **skips retrieval** when the question is not about the corpus. The chain
answers "I don't know" to a greeting only after retrieving four irrelevant
chunks and paying for them.

And it **decomposes** a compound question into two searches. That is the
multi-query retrieval the eval work pointed at as the obvious next step — see
[06 — limitations](06-revised-conclusions.md#a-single-query-vector-skews-to-one-document)
— arrived at here without being engineered.

## What it cost

Giving the model discretion over retrieval is the same as giving it discretion
to answer without retrieving.

Asked for the capital of Portugal, **gpt-4o-mini skipped the search and answered
"Lisbon"** — through three increasingly explicit system prompts, ending with a
flat instruction never to answer a factual question from its own knowledge.

Prompting did not fix it. A stronger model did: gpt-4o, same prompt and same
tools, declined. So the agent runs on gpt-4o while the chain stays on
gpt-4o-mini.

The reason is worth stating plainly, because it is the whole trade:

> The chain's groundedness is **structural** — retrieved context is the only
> text it ever sees. The agent's groundedness is a **request**, which a
> sufficiently confident model will override.

## The trade has no free side

The alternative fix is structural: force a search before the model may answer
anything that is not a greeting. That restores the guarantee on a cheap model,
but the greeting starts costing a retrieval and the first row of the table above
disappears.

You can have *skips pointless retrieval* or *cannot answer ungrounded*. They are
the same discretion seen from two sides.

## One measured detail worth keeping

`create_retriever_tool` defaults `document_prompt` to `{page_content}`, handing
the agent bare text with no metadata.

The first run cited "pages 6-7" (invented) and "arXiv:1810.04805v2, page 1"
(scraped from the arXiv stamp printed inside the chunk itself). Passing a
`document_prompt` that mirrors `format_docs` fixed it.

The agent was not fabricating so much as guessing from the only evidence it had.
Worth remembering before attributing a citation failure to the model: check
first what the model was actually shown.

---

[← back to the README](../README.md)
