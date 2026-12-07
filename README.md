# RAG over ML papers — every setting decided by measurement

A retrieve-then-answer pipeline over six seminal machine learning papers, built
with LangChain, Chroma and the OpenAI API. Ask a question, get an answer drawn
only from the papers, with the source document and page cited — or an explicit
refusal when the corpus does not contain the answer.

The pipeline is small and is not the interesting part. The interesting part is
the evidence behind each setting: every configuration below was measured against
a ten-question evaluation set, two of the conclusions were later overturned by
that same evidence, and both reversals are written down rather than quietly
corrected.

## Headline result

Swapping the embedding model from `text-embedding-3-small` to `-large` took the
score from **6/10 to 9/10** — a larger gain than chunk size or retrieval depth,
both of which had absorbed far more tuning effort.

| Configuration | Score | as first graded |
|---|---|---|
| 1000/150, k=4, `-small` | 6 / 10 | 7 / 10 |
| 1500/200, k=4, `-small` | 6 / 10 | 7 / 10 |
| 1000/150, k=7, `-small` | 7 / 10 | 8 / 10 |
| **1000/150, k=4, `-large`** | **9 / 10** | 10 / 10 |

*Corrected December 2026:* Q8 was first graded pass in every configuration,
but every answer drops the caveat the question tests ("adapting Wq alone needs a
larger r"), so by the rubric each is partial. Every score drops by one; the gap
and the ranking do not change ([15 — Ragas](docs/15-ragas.md), where the
omission was found).

It fixed both failures that chunk size and `k` could not, while generating from
*less* context than k=7. Full reasoning: [01 — embedding model](docs/01-embedding-model.md).

## Evidence map

What this repo demonstrates, and where to check it. Pending rows are gaps that
are known and queued, not omissions.

| Claim | Evidence | Where |
|---|---|---|
| RAG over a real corpus | 219 pages → 872 chunks, LaTeX-aware cleaning | [`src/ingest.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/ingest.py) · [04](docs/04-prompt-and-cleaning.md) |
| Retrieval evaluation | ten-question set, graded, swept per configuration | [`evals/`](https://github.com/regis-funke/rag-eval-lab/tree/main/evals) · [`src/evaluate.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/evaluate.py) |
| Measured parameter choice | embedding model, chunk size, `k`, MMR | [01](docs/01-embedding-model.md) · [02](docs/02-chunking-and-depth.md) · [03](docs/03-mmr-rejected.md) |
| Groundedness and refusal | three-outcome prompt, refusals verified not assumed | [04](docs/04-prompt-and-cleaning.md) |
| Agentic orchestration | LangGraph agent benchmarked against the fixed chain | [`src/agent.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/agent.py) · [05](docs/05-chain-vs-agent.md) |
| Serving | FastAPI `POST /ask`, sources from retrieval metadata | [`src/api.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/api.py) |
| Async serving | awaited retrieval + generation; concurrent eval option with sequential default for report numbers | [`src/api.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/api.py) · [07](docs/07-async-serving.md) |
| Multi-provider (Bedrock, Azure OpenAI) | one factory, four call sites, generator-only swap; OpenAI vs Bedrock measured over four runs | [`src/providers.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/providers.py) · [08](docs/08-providers.md) |
| Reproducibility as method | same configuration run four times; two failures reproduce 4/4, one earlier claim about randomness did not survive | [08](docs/08-providers.md) |
| Negative results kept | MMR rejected; reversals left in place, including a measurement error and a hypothetical that flattered its own conclusion | [03](docs/03-mmr-rejected.md) · [06](docs/06-revised-conclusions.md) · [08](docs/08-providers.md) · [09](docs/09-tracing.md) |
| Tracing and observability | optional Langfuse on chain, agent, API and sweep, tagged per configuration; cost per answer measured, and this page's own prediction refuted | [`src/tracing.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/tracing.py) · [09](docs/09-tracing.md) |
| Structured outputs (schema-enforced) | Pydantic verdicts via the provider's JSON-schema mode, not prompt-instructed JSON | [`src/judge.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/judge.py) |
| LLM-as-a-judge evaluation | two judges, blind to each other's input, validated against hand grades: groundedness 17/20 twice, correctness 16/20 then 15/20 — corrected in December from 18, 17 and 16 after two hand grades turned out wrong, one in each direction (docs/15); the misses are the interesting part | [`src/judge.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/judge.py) · [10](docs/10-judging-the-judge.md) · [judged reports](https://github.com/regis-funke/rag-eval-lab/tree/main/evals/results) |
| The two judges disagree by design | the model that stayed in context scored *worse* on answer quality than the one that leaked from memory, so optimising on quality alone tunes a system toward ungrounded output | [10](docs/10-judging-the-judge.md) |
| MCP server and client | three tools on the official SDK (mcp 2.x), one wrapping `POST /ask`; the docs/05 agent as MCP client; measured against the in-code tool over 4 runs × 22 questions: transport costs nothing measurable, `list_papers` takes corpus questions from 13/20 to 20/20 | [`src/mcp_server.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/mcp_server.py) · [`src/agent_mcp.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/agent_mcp.py) · [11](docs/11-mcp.md) |
| Multi-agent orchestration | LangGraph supervisor with researcher, writer and a verifier on a cheaper model, over the MCP tools; benchmarked against one agent with the same tools, 4 runs × 22 questions: grounded 77/80 vs 71/80, at 2.9× the cost and 3.6× the latency; the LLM supervisor was overruled by code guards 78 times in 88 questions | [`src/multi_agent.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/multi_agent.py) · [12](docs/12-multi-agent.md) |
| Tested, with CI | pytest over retrieval, `POST /ask`, both judges, ingest cleaning, the eval scoring rules, the MCP tools, the multi-agent graph and the Ragas and MLflow comparisons; coverage 19% → 56%; GitHub Actions runs ruff and pytest on every push, no secrets needed; reproducing CI in a clean clone found a path bug the existing setup hid | [`tests/`](https://github.com/regis-funke/rag-eval-lab/tree/main/tests) · [`ci.yml`](https://github.com/regis-funke/rag-eval-lab/blob/main/.github/workflows/ci.yml) · [Tests and CI](#tests-and-ci) |
| Ragas, validated against hand grades | Ragas 0.4.4 on the same twenty answers and the same model as the in-house judges, metric-to-grade rule fixed before scoring: `faithfulness` 11/20 and `factual_recall` 8/20 in both reports, against 18/20 and 17/20 · 16/20 for the in-house judges on the hand grades as recorded; every disagreement traced to the claims Ragas extracted. Reading them found two of those hand grades wrong since August: the BERT PDF restarts its page labels in the appendix, so `p.3` was page 14 and Nova's Q5 was grounded; and every Q8 answer drops the caveat the question tests, which Ragas caught and the hand grade did not. Corrected, the in-house judges reach 17/20 and 16/20 · 15/20, Ragas 13/20 · 11/20 and 10/20 | [`src/ragas_eval.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/ragas_eval.py) · [`src/agreement.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/agreement.py) · [15](docs/15-ragas.md) |
| MLflow judges, validated against hand grades | MLflow 3.18 `mlflow.genai.evaluate` on the same twenty answers, replayed as traces with a RETRIEVER span, same model, verdict-to-grade rule fixed before running. `make_judge` with the in-house correctness prompt gives the in-house judge's grade 39/40 times, so the rubric moves onto MLflow (and Databricks) without loss. The built-in judges reach 13–15/20 (groundedness) and 13–17/20 (correctness) on the corrected hand grades; every miss is a *partial* a yes / no judge cannot give, a refusal, or one verdict against its own rationale. Run twice, 7 of 40 built-in `correctness` verdicts changed, all on the contested answers. Run on a Databricks workspace too, where MLflow silently dropped verdicts it failed to write until the token was pinned per run | [`src/mlflow_eval.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/mlflow_eval.py) · [13](docs/13-mlflow-judges.md) |
| Hybrid retrieval and reranking | *queued* | — |

## Example

```
Q: What rank does the LoRA paper find sufficient for adapting Wq and Wv?

The LoRA paper finds that a rank as small as one (r = 1) is sufficient for
adapting both Wq and Wv on the WikiSQL and MultiNLI datasets.
(source: [LORA- LOW-RANK ADAPTATION OF LARGE LANGUAGE MODELS.pdf p.10])
```

```
Q: What is the capital of Portugal?

I don't know.
```

The second answer is the point. The model knows the capital of Portugal
perfectly well; the corpus does not contain it, so it declines.

## Architecture

Ingestion runs once, offline. Everything after it is free until you ask a
question.

```
INGESTION (offline, once)                       ingest.py

  data/*.pdf
      |
      v
  pypdf ...................... 219 Documents, one per page
      |
      v
  clean .................. NFKC ligatures, rejoin hyphenated
      |                    line breaks, source -> filename
      v
  RecursiveCharacterTextSplitter ....... 872 chunks, 1000/150
      |
      v
  OpenAIEmbeddings ........... text-embedding-3-large
      |
      v
  Chroma  ->  chroma_db/          (persisted to disk)


QUERY (per question, ~1.5s)                      query.py

  question
      |
      +----------------------------+
      |                            |
      v                            |
  embed + similarity search        | (passed through unchanged)
      |  k=4                       |
      v                            |
  4 chunks -> format_docs          |
  (prefixed with source, page)     |
      |                            |
      +-------------+--------------+
                    |
                    v
            groundedness prompt
                    |
                    v
            gpt-4o-mini, temperature 0
                    |
                    v
            answer + citation
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

echo "OPENAI_API_KEY=sk-..." > .env      # never committed
```

### Get the papers

`data/` is gitignored — the PDFs are freely available from arXiv but are not
mine to redistribute. Download them into `data/`:

```bash
mkdir -p data && cd data
curl -L -o "Attention Is All You Need.pdf"                    https://arxiv.org/pdf/1706.03762
curl -L -o "BERT- Pre-training of Deep Bidirectional Transformers for Language Understanding.pdf" \
                                                              https://arxiv.org/pdf/1810.04805
curl -L -o "Language Models are Few-Shot Learners.pdf"        https://arxiv.org/pdf/2005.14165
curl -L -o "Training language models to follow instructions with human feedback.pdf" \
                                                              https://arxiv.org/pdf/2203.02155
curl -L -o "LORA- LOW-RANK ADAPTATION OF LARGE LANGUAGE MODELS.pdf" \
                                                              https://arxiv.org/pdf/2106.09685
curl -L -o "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.pdf" \
                                                              https://arxiv.org/pdf/2005.11401
cd ..
```

Filenames are what the model cites, so they are worth keeping readable — these
are the ones that produced the results above. Any set of PDFs works; the eval
set in [`evals/eval_questions.md`](evals/eval_questions.md) is specific to these
six.

All six are the arXiv versions. Publisher copies of the same paper are typeset
differently — swapping one in changes the page count, the chunk count and the
cited page numbers, though not the answers.

### Run it

```bash
python src/ingest.py     # build the vector store (~1 min, a few cents)
python src/query.py      # ask the built-in test questions
python src/evaluate.py   # sweep configurations over the eval set
python src/agent.py      # chain vs. agent, side by side
python src/mcp_server.py # MCP server over stdio, for any MCP client
python src/agent_mcp.py  # the agent with its tools fetched over MCP
python src/multi_agent.py # supervisor + researcher, writer, verifier
```

`ask_papers`, and with it `agent_mcp.py` and `evaluate_mcp.py`, call the API,
so start `uvicorn src.api:app` first.

`ingest.py` deletes and rebuilds the store on every run, so the index on disk
always matches the settings in the file.

### Tests and CI

```bash
pip install -r requirements-dev.txt
ruff check src tests
pytest --cov=src
```

The tests need no OpenAI key, no vector store and no running API. Retrieval
runs against an in-memory Chroma with deterministic fake embeddings, the API
against a fake store and chain, the judges against a fake model that records
its prompt, and the MCP tools against an in-memory server. The same commands
run in [GitHub Actions](.github/workflows/ci.yml) on every push.

| What | Pinned down |
|---|---|
| Retrieval and chain | exact match ranks first; every chunk reaches the prompt with its `[source p.page]` header; `k` is honoured |
| `POST /ask` | sources from retrieval metadata, not the answer text; `k` bounded 1–10; empty retrieval is a 503; a missing store fails at startup |
| Judges | the verdict is computed from the claims; the groundedness judge never sees the expected answer, the correctness judge never sees the context; schema enforced by the provider |
| Ingest | ligatures expanded, hyphenated line breaks rejoined, input untouched, chunk metadata kept |
| Eval harness | question files parse; tool-choice rules; the M3 check from docs/11 rejects the answer that once slipped through |
| MCP | three tools, schemas, structured results, every error path, one real stdio run; the client adapter |
| Multi-agent graph | the path research → write → verify; one revision carrying the flagged claims; every guard, incl. the small-talk loop from the first live run; evidence taken from tool output, not the summary |
| Cost per answer | price lookup by model prefix; cached input discounted; docs/09's measured $0.000200 reproduced |
| MLflow judges | yes / no never read as partial; the rubric is the in-house prompt verbatim; the replayed trace carries the generator's chunk text; verdicts, errors and tokens read back off traces; Databricks needs a workspace path and gets one token per run; silently missing verdicts are listed; docs/13's figures recomputed from the committed runs; the module imports without MLflow installed |
| Agreement and Ragas | the fixed score-to-grade rule; docs/10's published and corrected figures read back from the committed judged reports; each Ragas metric gets only its own inputs (correctness never sees the context); a failing or stuck metric scores NaN instead of holding the run; the module imports without Ragas installed |

Coverage went from 19% (MCP tests only) to 51%, to 55% with docs/15 and 56% with docs/13. The uncovered half is mostly the
`run()`/`main()` code of the scripts that call real models. Measuring that is
the evaluation's job, not a unit test's.

**What CI found before it ran.** Reproducing the workflow in a clean clone
(fresh venv, no `.env`, no `data/`) failed three tests. `query.py`,
`ingest.py` and `evaluate.py` located the repository as "the working directory
if it contains `data/`, otherwise its parent". `data/` is gitignored, so in any
fresh clone every path pointed one level too high. On this machine `data/`
exists, which hid the bug. The root now comes from the file's own location.

## API

```bash
uvicorn src.api:app --reload      # http://127.0.0.1:8000/docs
```

`POST /ask` with `{"question": "...", "k": 4}` returns:

```json
{
  "answer": "BERT's two pre-training tasks are Masked Language Model (Masked LM) and Next Sentence Prediction (NSP) (source: [BERT-...pdf p.4]).",
  "sources": [
    {"document": "BERT-...pdf", "page": "4", "score": 0.6181},
    {"document": "BERT-...pdf", "page": "3", "score": 0.6968}
  ],
  "retrieval_ms": 459,
  "generation_ms": 1464
}
```

**Sources are built from the retrieved chunks' metadata, not parsed out of the
answer.** The eval runs caught the model dropping page numbers and once
inventing the range `p.2-3` by merging two chunks — acceptable in prose, useless
as an API contract. Retrieval already knows which chunks it returned.

Returning the distance score has a use that only became clear once it ran: it
makes a refusal verifiable. A corpus question retrieves at distances around
0.62–0.79, while "what is the capital of Portugal?" retrieves at 1.59–1.75. A
caller can see that nothing relevant was found, rather than having to trust the
wording of the answer.

The store and LLM client are built once in a `lifespan` handler, so a missing
`chroma_db/` fails at startup rather than as a 500 on the first request. `k` is
bounded to 1–10 — it is the one parameter a caller could use to run up the
OpenAI bill.

## What is documented

Each page is one decision, what was measured, and what it ruled out.

| | |
|---|---|
| [01 — Embedding model](docs/01-embedding-model.md) | The variable that mattered most, and got attention last |
| [02 — Chunking and depth](docs/02-chunking-and-depth.md) | Why more context did not fix a bad first hit |
| [03 — MMR rejected](docs/03-mmr-rejected.md) | A negative result on standard advice |
| [04 — Prompt and cleaning](docs/04-prompt-and-cleaning.md) | Three-outcome groundedness; the `fi` ligature bug |
| [05 — Chain vs. agent](docs/05-chain-vs-agent.md) | What retrieval discretion buys, and what it costs |
| [06 — Revised conclusions](docs/06-revised-conclusions.md) | Two reversals, and the current known limitations |
| [07 — Async serving](docs/07-async-serving.md) | Where the concurrency ceiling belongs; why report timings stay sequential |
| [08 — Three providers](docs/08-providers.md) | Swapping the generator without moving the embeddings; what four runs show that one cannot |
| [09 — Tracing](docs/09-tracing.md) | Cost per answer, and why the answer inverts between two models reading identical context |
| [10 — Judging the judge](docs/10-judging-the-judge.md) | Two judges that reward opposite behaviour, and the hand grade that was wrong |
| [11 — MCP](docs/11-mcp.md) | The pipeline as an MCP server; what the transport changes, and what a choice of tools changes |
| [12 — Multi-agent](docs/12-multi-agent.md) | A supervisor and three specialists against one agent with the same tools: what the extra roles buy, and what they cost |
| [13 — MLflow judges](docs/13-mlflow-judges.md) | MLflow's built-in judges and a `make_judge` rubric on the same answers: the harness changes nothing, the built-in prompts do, and the verdicts that move between identical runs |
| [15 — Ragas](docs/15-ragas.md) | Ragas next to the in-house judges on the same answers: where it disagrees with the hand grades and why, and the hand grade it showed to be wrong |

## Layout

```
.
├── data/                 # source PDFs (gitignored, see above)
├── src/
│   ├── ingest.py         # load -> clean -> chunk -> embed -> store
│   ├── query.py          # retrieval preview + retrieve-then-answer chain
│   ├── evaluate.py       # sweep configurations, write a graded report
│   ├── api.py            # FastAPI wrapper: POST /ask
│   ├── agent.py          # LangGraph agent, compared against the chain
│   ├── providers.py      # (provider, model) factory — generator only
│   ├── tracing.py        # optional Langfuse callbacks, off unless configured
│   ├── judge.py          # two judges over a saved report, and their disagreements
│   ├── mcp_server.py     # MCP server: list_papers, search_papers, ask_papers (-> POST /ask)
│   ├── agent_mcp.py      # agent.py's agent as an MCP client, via a thin adapter
│   ├── evaluate_mcp.py   # direct vs. MCP agent: answers, tool choice, latency
│   ├── multi_agent.py    # LangGraph supervisor: researcher, writer, verifier
│   ├── evaluate_multi.py # single vs. multi: correctness, groundedness, latency, cost
│   ├── agreement.py      # one definition of "agrees with the hand grade", for every grader
│   ├── ragas_eval.py     # Ragas on the hand-graded answers (docs/15)
│   ├── mlflow_eval.py    # MLflow judges on replayed traces, local or Databricks (docs/13)
│   └── load_test.py      # concurrency check behind docs/07
├── evals/
│   ├── eval_questions.md # the ten-question set, rubric and expected answers
│   ├── tool_choice_questions.md # out-of-corpus, about-the-corpus, small talk
│   └── results/          # generated reports, one per sweep and per judging
├── tests/                # pytest: retrieval, API, judges, eval rules, MCP
├── .github/workflows/    # CI: ruff and pytest on every push
├── docs/                 # one page per decision, listed above
├── chroma_db/            # vector store (gitignored, rebuildable)
├── ruff.toml             # lint rules, listed explicitly
├── requirements-dev.txt  # + ruff, pytest-cov
├── requirements-ragas.txt  # optional: Ragas (docs/15)
├── requirements-mlflow.txt # optional: MLflow (docs/13)
└── requirements.txt
```

## Corpus

Attention Is All You Need · BERT · Language Models are Few-Shot Learners (GPT-3)
· Training Language Models to Follow Instructions (InstructGPT) · LoRA ·
Retrieval-Augmented Generation (Lewis et al.)

Chosen because the material is widely known: an interviewer can judge whether an
answer is correct without reading the source, and I can judge whether retrieval
found the right passage.

## Licence

MIT.
