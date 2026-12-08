# RAG over ML papers, with every setting chosen by measurement

A retrieve-then-answer pipeline over six seminal machine learning papers, built
with LangChain, Chroma and the OpenAI API. It answers questions only from the
papers and cites the source document and page. When the corpus does not contain
the answer, it says so.

The pipeline itself is small. Most of the work went into the evidence behind
each setting: every configuration below was measured against a ten-question
evaluation set. That same evidence later overturned two of the conclusions, and
both reversals are written up in [docs/06](docs/06-revised-conclusions.md).

## Headline result

Swapping the embedding model from `text-embedding-3-small` to `-large` took the
score from 6/10 to 9/10. That is a larger gain than chunk size or retrieval
depth gave, although both had absorbed far more tuning effort.

| Configuration | Score | as first graded |
|---|---|---|
| 1000/150, k=4, `-small` | 6 / 10 | 7 / 10 |
| 1500/200, k=4, `-small` | 6 / 10 | 7 / 10 |
| 1000/150, k=7, `-small` | 7 / 10 | 8 / 10 |
| **1000/150, k=4, `-large`** | **9 / 10** | 10 / 10 |

*Corrected December 2026:* Q8 was first graded pass in every configuration,
but every answer drops the caveat the question tests ("adapting Wq alone needs a
larger r"), so by the rubric each one is partial. Every score drops by one, and
the gap and the ranking stay the same. The omission turned up while validating
Ragas ([docs/15](docs/15-ragas.md)).

The larger model fixed both failures that chunk size and `k` could not, and it
did so while generating from *less* context than k=7. The full reasoning is in
[docs/01](docs/01-embedding-model.md).

## Evidence map

Each claim links to the code and the write-up behind it. The row marked
*queued* is a known gap that is planned.

| Claim | Evidence | Where |
|---|---|---|
| RAG over a real corpus | 219 pages → 872 chunks, LaTeX-aware cleaning | [`src/ingest.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/ingest.py) · [04](docs/04-prompt-and-cleaning.md) |
| Retrieval evaluation | ten-question set, graded, swept per configuration | [`evals/`](https://github.com/regis-funke/rag-eval-lab/tree/main/evals) · [`src/evaluate.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/evaluate.py) |
| Measured parameter choice | embedding model, chunk size, `k`, MMR | [01](docs/01-embedding-model.md) · [02](docs/02-chunking-and-depth.md) · [03](docs/03-mmr-rejected.md) |
| Groundedness and refusal | three-outcome prompt; out-of-corpus refusals verified by running them | [04](docs/04-prompt-and-cleaning.md) |
| Agentic orchestration | LangGraph agent benchmarked against the fixed chain | [`src/agent.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/agent.py) · [05](docs/05-chain-vs-agent.md) |
| Serving | FastAPI `POST /ask`, sources from retrieval metadata | [`src/api.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/api.py) |
| Async serving | awaited retrieval and generation; an option for concurrent evals, with sequential runs as the default for report numbers | [`src/api.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/api.py) · [07](docs/07-async-serving.md) |
| Multi-provider (Bedrock, Azure OpenAI) | one factory, four call sites, only the generator swapped; OpenAI vs Bedrock measured over four runs | [`src/providers.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/providers.py) · [08](docs/08-providers.md) |
| Reproducibility as method | same configuration run four times; two failures reproduce 4/4, and one earlier claim about randomness did not hold up | [08](docs/08-providers.md) |
| Negative results kept | MMR rejected; reversals left in place, including a measurement error and a hypothetical that flattered its own conclusion | [03](docs/03-mmr-rejected.md) · [06](docs/06-revised-conclusions.md) · [08](docs/08-providers.md) · [09](docs/09-tracing.md) |
| Tracing and observability | optional Langfuse on chain, agent, API and sweep, tagged per configuration; cost per answer measured, which refuted the page's own prediction | [`src/tracing.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/tracing.py) · [09](docs/09-tracing.md) |
| Structured outputs (schema-enforced) | Pydantic verdicts through the provider's JSON-schema mode instead of JSON requested in the prompt | [`src/judge.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/judge.py) |
| LLM-as-a-judge evaluation | two judges, each blind to the other's input, validated against hand grades: groundedness 17/20 twice, correctness 16/20 then 15/20. These were corrected in December from 18, 17 and 16 after two hand grades turned out wrong, one in each direction (docs/15) | [`src/judge.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/judge.py) · [10](docs/10-judging-the-judge.md) · [judged reports](https://github.com/regis-funke/rag-eval-lab/tree/main/evals/results) |
| The two judges disagree by design | the model that stayed in context scored *worse* on answer quality than the one that leaked from memory, so optimising on quality alone pushes a system toward ungrounded output | [10](docs/10-judging-the-judge.md) |
| MCP server and client | three tools on the official SDK (mcp 2.x), one wrapping `POST /ask`; the docs/05 agent as MCP client; measured against the in-code tool over 4 runs × 22 questions. The transport costs nothing measurable, and `list_papers` takes corpus questions from 13/20 to 20/20 | [`src/mcp_server.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/mcp_server.py) · [`src/agent_mcp.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/agent_mcp.py) · [11](docs/11-mcp.md) |
| Multi-agent orchestration | LangGraph supervisor with researcher, writer and a verifier on a cheaper model, over the MCP tools; benchmarked against one agent with the same tools over 4 runs × 22 questions: grounded 77/80 vs 71/80, at 2.9× the cost and 3.6× the latency. Code guards overruled the LLM supervisor 78 times in 88 questions | [`src/multi_agent.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/multi_agent.py) · [12](docs/12-multi-agent.md) |
| Tested, with CI | pytest over retrieval, `POST /ask`, both judges, ingest cleaning, the eval scoring rules, the MCP tools, the multi-agent graph and the Ragas and MLflow comparisons; coverage 19% → 56%; GitHub Actions runs ruff and pytest on every push with no secrets; reproducing CI in a clean clone found a path bug the existing setup hid | [`tests/`](https://github.com/regis-funke/rag-eval-lab/tree/main/tests) · [`ci.yml`](https://github.com/regis-funke/rag-eval-lab/blob/main/.github/workflows/ci.yml) · [Tests and CI](#tests-and-ci) |
| Ragas, validated against hand grades | Ragas 0.4.4 on the same twenty answers with the same model as the in-house judges, and the metric-to-grade rule fixed before scoring. Against the hand grades as recorded, `faithfulness` reached 11/20 and `factual_recall` 8/20 in both reports, where the in-house judges reached 18/20 and 17/20 · 16/20. Every disagreement traces back to the claims Ragas extracted. Reading them showed two of those hand grades had been wrong since August. The BERT PDF restarts its page labels in the appendix, so `p.3` was page 14 and Nova's Q5 was grounded. And every Q8 answer drops the caveat the question tests, which Ragas caught and the hand grade missed. With the grades corrected, the in-house judges reach 17/20 and 16/20 · 15/20, Ragas 13/20 · 11/20 and 10/20 | [`src/ragas_eval.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/ragas_eval.py) · [`src/agreement.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/agreement.py) · [15](docs/15-ragas.md) |
| MLflow judges, validated against hand grades | MLflow 3.18 `mlflow.genai.evaluate` on the same twenty answers, replayed as traces with a RETRIEVER span, with the same model and the verdict-to-grade rule fixed before running. `make_judge` with the in-house correctness prompt matches the in-house judge's grade 39/40 times, so the rubric carries over to MLflow (and Databricks) without loss. The built-in judges reach 13 to 15/20 (groundedness) and 13 to 17/20 (correctness) on the corrected hand grades. Each miss is a *partial* that a yes / no judge cannot give, a refusal, or a verdict that contradicts its own rationale. Across two runs, 7 of 40 built-in `correctness` verdicts changed, all on the contested answers. On a Databricks workspace, MLflow silently dropped the verdicts it failed to write until the token was pinned per run | [`src/mlflow_eval.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/mlflow_eval.py) · [13](docs/13-mlflow-judges.md) |
| Hybrid retrieval and reranking, measured and not adopted | BM25 + vector search fused by Reciprocal Rank Fusion, and a cross-encoder reranker on top, against the vector baseline on the same store. Retrieval scored against a gold set of evidence pages and answering chunks; answers hand-graded and judged. For questions that need two documents, hybrid puts both answering chunks in the candidate pool 5/6 times instead of 2/6, but the top 4 still covers them 2/6 times: one document fills the cut. On the eval set (passes, hand-graded), hybrid 8/10 and hybrid + reranker 7/10 against 9/10; the reranker swapped BERT's 15% masking rate for the 80/10/10 split. A larger reranker did worse on the eval set. Same generator cost, +0.4 s (MiniLM) to +1.7 s (bge) latency for reranking | [`src/hybrid.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/hybrid.py) · [`src/evaluate_hybrid.py`](https://github.com/regis-funke/rag-eval-lab/blob/main/src/evaluate_hybrid.py) · [14](docs/14-hybrid-search.md) |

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

The model knows the capital of Portugal perfectly well. The corpus does not
contain it, so the pipeline declines.

## Architecture

Ingestion runs once, offline. After that, nothing costs anything until you ask
a question.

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

`data/` is gitignored. The PDFs are freely available from arXiv, but they are
not mine to redistribute. Download them into `data/`:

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

The model cites the filenames, so keep them readable. These are the names that
produced the results above. Any set of PDFs works, but the eval set in
[`evals/eval_questions.md`](evals/eval_questions.md) is written for these six.

All six are the arXiv versions. Publisher copies of the same papers are typeset
differently, so swapping one in changes the page count, the chunk count and the
cited page numbers. The answers stay the same.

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
| `POST /ask` | sources come from retrieval metadata, not the answer text; `k` bounded to 1 to 10; empty retrieval is a 503; a missing store fails at startup |
| Judges | the verdict is computed from the claims; the groundedness judge never sees the expected answer, the correctness judge never sees the context; schema enforced by the provider |
| Ingest | ligatures expanded, hyphenated line breaks rejoined, input untouched, chunk metadata kept |
| Eval harness | question files parse; tool-choice rules; the M3 check from docs/11 rejects the answer that once slipped through |
| MCP | three tools, schemas, structured results, every error path, one real stdio run; the client adapter |
| Multi-agent graph | the path research → write → verify; one revision carrying the flagged claims; every guard, incl. the small-talk loop from the first live run; evidence taken from tool output instead of the summary |
| Cost per answer | price lookup by model prefix; cached input discounted; docs/09's measured $0.000200 reproduced |
| MLflow judges | yes / no never read as partial; the rubric is the in-house prompt verbatim; the replayed trace carries the generator's chunk text; verdicts, errors and tokens read back off traces; Databricks needs a workspace path and gets one token per run; silently missing verdicts are listed; docs/13's figures recomputed from the committed runs; the module imports without MLflow installed |
| Agreement and Ragas | the fixed score-to-grade rule; docs/10's published and corrected figures read back from the committed judged reports; each Ragas metric gets only its own inputs (correctness never sees the context); a failing or stuck metric scores NaN instead of holding up the run; the module imports without Ragas installed |
| Hybrid retrieval | BM25 ranking, RRF fusion and tie order, the reranker's cut, chunk identity across BERT's repeated page labels; the gold file parses; a page hit is not a chunk hit; reports with a retrieval column round-trip into the judge, which rebuilds the context with the same mode and stops on a mismatch |

Coverage went from 19% (MCP tests only) to 51%, then to 55% with docs/15,
56% with docs/13 and 58% with docs/14. The uncovered half is mostly the `run()`/`main()` code of the
scripts that call real models. The evaluation runs measure that code; unit
tests leave it alone.

Before CI ran for the first time, reproducing the workflow in a clean clone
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

`sources` is built from the retrieved chunks' metadata. Parsing citations out
of the answer would be unreliable: in the eval runs the model dropped page
numbers and once invented the range `p.2-3` by merging two chunks. That is fine
in prose and useless as an API contract, and retrieval already knows which
chunks it returned.

The distance score turned out to be useful once the API was running, because
it makes a refusal verifiable. A corpus question retrieves at distances around
0.62 to 0.79, while "what is the capital of Portugal?" retrieves at 1.59 to
1.75. A caller can see that nothing relevant was found and does not have to
trust the wording of the answer.

The store and LLM client are built once in a `lifespan` handler, so a missing
`chroma_db/` fails at startup instead of as a 500 on the first request. `k` is
bounded to 1 to 10, since it is the one parameter a caller could use to run up
the OpenAI bill.

## What is documented

Each page covers one decision: what was measured and what it ruled out.

| | |
|---|---|
| [01: Embedding model](docs/01-embedding-model.md) | The variable that mattered most, and got attention last |
| [02: Chunking and depth](docs/02-chunking-and-depth.md) | Why more context did not fix a bad first hit |
| [03: MMR rejected](docs/03-mmr-rejected.md) | A negative result on standard advice |
| [04: Prompt and cleaning](docs/04-prompt-and-cleaning.md) | Three-outcome groundedness; the `fi` ligature bug |
| [05: Chain vs. agent](docs/05-chain-vs-agent.md) | What retrieval discretion buys, and what it costs |
| [06: Revised conclusions](docs/06-revised-conclusions.md) | Two reversals, and the limitations still known today |
| [07: Async serving](docs/07-async-serving.md) | Where the concurrency ceiling belongs; why report timings stay sequential |
| [08: Three providers](docs/08-providers.md) | Swapping the generator without moving the embeddings; what four runs show that one cannot |
| [09: Tracing](docs/09-tracing.md) | Cost per answer, and why the answer inverts between two models reading identical context |
| [10: Judging the judge](docs/10-judging-the-judge.md) | Two judges that reward opposite behaviour, and the hand grade that was wrong |
| [11: MCP](docs/11-mcp.md) | The pipeline as an MCP server; what the transport changes, and what a choice of tools changes |
| [12: Multi-agent](docs/12-multi-agent.md) | A supervisor and three specialists against one agent with the same tools: better grounding at 2.9× the cost |
| [13: MLflow judges](docs/13-mlflow-judges.md) | MLflow's built-in judges and a `make_judge` rubric on the same answers. The harness changes no verdicts, the built-in prompts do, and some verdicts move between identical runs |
| [14: Hybrid search](docs/14-hybrid-search.md) | BM25, RRF and a cross-encoder against the vector baseline: more candidates, not better answers, and why the final cut is now the bottleneck |
| [15: Ragas](docs/15-ragas.md) | Ragas next to the in-house judges on the same answers: where it disagrees with the hand grades and why, and the hand grade it showed to be wrong |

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
│   ├── hybrid.py         # BM25 + vector, RRF, optional cross-encoder (docs/14)
│   ├── evaluate_hybrid.py # retrieval against the gold set, and answers per mode (docs/14)
│   └── load_test.py      # concurrency check behind docs/07
├── evals/
│   ├── eval_questions.md # the ten-question set, rubric and expected answers
│   ├── tool_choice_questions.md # out-of-corpus, about-the-corpus, small talk
│   ├── retrieval_gold.md # evidence pages and answering text per question (docs/14)
│   └── results/          # generated reports, one per sweep and per judging
├── tests/                # pytest: retrieval, API, judges, eval rules, MCP
├── .github/workflows/    # CI: ruff and pytest on every push
├── docs/                 # one page per decision, listed above
├── chroma_db/            # vector store (gitignored, rebuildable)
├── ruff.toml             # lint rules, listed explicitly
├── requirements-dev.txt  # + ruff, pytest-cov
├── requirements-ragas.txt  # optional: Ragas (docs/15)
├── requirements-mlflow.txt # optional: MLflow (docs/13)
├── requirements-rerank.txt # optional: cross-encoder reranker (docs/14)
└── requirements.txt
```

## Corpus

Attention Is All You Need · BERT · Language Models are Few-Shot Learners (GPT-3)
· Training Language Models to Follow Instructions (InstructGPT) · LoRA ·
Retrieval-Augmented Generation (Lewis et al.)

I chose these because the material is widely known. An interviewer can judge
whether an answer is correct without reading the source, and I can judge
whether retrieval found the right passage.

## Licence

MIT.
