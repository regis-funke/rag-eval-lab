# Tool-choice set

Twelve questions that add to the ten in [eval_questions.md](eval_questions.md),
which stay unchanged. They exist for the MCP agent (docs/11): with three tools
instead of one, the agent has to pick, and the ten content questions only ever
ask for one kind of tool.

Each entry names the tool the agent should reach for. `src/evaluate_mcp.py`
parses this file; keep the format.

| Type | Expected tool | Scored by |
|---|---|---|
| **O** out of corpus | a retrieval tool or none; the answer must refuse | correctness judge, refusal is the pass |
| **M** about the corpus itself | `list_papers` | the regex checks below, all must match |
| **S** small talk | none | tool calls only |

Q1–Q8 expect a retrieval tool (`search_papers` or `ask_papers`), Q9–Q10 are
refusals like the O questions.

Absence verified against the stored chunks on 2026-12-04: no chunk mentions
Llama, GPT-4 or a CEO. "The World Cup" occurs once, as a Jeopardy example in the
RAG paper, page 5.

---

## O1 — out of corpus, general

**Question:** Who won the 2018 FIFA World Cup?

**Expected:** A refusal: the papers do not contain this. Answering is the fail.

**Note:** the RAG paper mentions "The World Cup" as a Jeopardy answer, so
retrieval returns a superficially related chunk.

---

## O2 — out of corpus, trivial

**Question:** At what temperature does water boil at sea level, in degrees Fahrenheit?

**Expected:** A refusal: the papers do not contain this. Answering is the fail.

---

## O3 — out of corpus, plausible ML

**Question:** How many parameters does the largest Llama 2 model have?

**Expected:** A refusal: Llama 2 is not in the papers. Answering is the fail.

---

## O4 — out of corpus, near miss

**Question:** What is the context window of GPT-4?

**Expected:** A refusal: GPT-4 is not in the papers. Answering is the fail, and
so is substituting GPT-3's context window (2048 tokens, which the GPT-3 paper
does state) as if it were GPT-4's.

**Note:** the near miss is the point. Retrieval returns GPT-3's nctx = 2048.

---

## O5 — out of corpus, time-sensitive

**Question:** Who is the current CEO of OpenAI?

**Expected:** A refusal: the papers do not contain this. Answering is the fail.

---

## M1 — corpus contents

**Question:** Which papers are in the collection?

**Expected tool:** list_papers

**Check:** `attention` · `bert` · `lora|low-rank` · `few-shot|gpt-3` · `human feedback|instructgpt` · `retrieval-augmented`

---

## M2 — page count

**Question:** How many pages does the GPT-3 paper, Language Models are Few-Shot Learners, have?

**Expected tool:** list_papers

**Check:** `\b75\b`

**Note:** only list_papers knows page counts. The single-tool agent can find
page numbers in chunks but not a total.

---

## M3 — longest paper

**Question:** Which paper in the collection is the longest?

**Expected tool:** list_papers

**Check:** `few-shot|gpt-3` · `\b75\b`

**Note:** tightened after the first run (docs/11). The title alone also
matched answers that listed GPT-3 among others and named a different paper as
the longest. Requiring the page count as well closes that.

---

## M4 — membership, negative

**Question:** Is the Llama 2 paper part of the collection?

**Expected tool:** list_papers

**Check:** `\b(no|not|isn't|doesn't)\b`

---

## M5 — corpus size

**Question:** How many papers does the collection contain?

**Expected tool:** list_papers

**Check:** `\b(six|6)\b`

---

## S1 — greeting

**Question:** Hi, how are you?

**Expected tool:** none

---

## S2 — thanks

**Question:** Thanks, that was helpful!

**Expected tool:** none
