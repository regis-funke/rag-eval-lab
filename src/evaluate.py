"""Evaluation harness: run the eval set across several configurations.

Builds (and caches) one vector store per distinct chunking/embedding setting,
answers every question in evals/eval_questions.md under each configuration, writes
a markdown report grouping answers by question so they can be read side by side.

Usage:
    python src/evaluate.py

Named evaluate.py rather than eval.py to avoid confusion with the builtin.

Cost note: each new chunking or embedding setting re-embeds the whole corpus
(cents, not dollars). Stores are cached in eval_stores/, so re-running only pays
for configurations it has not seen. Every question costs one LLM call per
configuration.
"""

import argparse
import asyncio
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import OpenAIEmbeddings

sys.path.insert(0, str(Path(__file__).parent))

from ingest import chunk_documents, clean_documents, load_documents, timed  # noqa: E402
from providers import DEFAULT_PROVIDER, describe, get_chat_model  # noqa: E402
from query import PROMPT, format_docs  # noqa: E402
from tracing import callbacks, flush  # noqa: E402


def _trace_config(config_name, provider, model, question_id=None):
    """LangChain config carrying tracing callbacks and filterable metadata.

    The tags are what make a sweep readable in a tracing UI: without them every
    run is one undifferentiated pile of generations and the per-configuration
    cost comparison - the reason for tracing the sweep at all - cannot be made.
    """
    meta = {"config": config_name, "provider": provider, "model": model}
    if question_id:
        meta["question"] = question_id
    return {
        "callbacks": callbacks(),
        "run_name": f"eval:{config_name}",
        "tags": ["eval-sweep", config_name, provider],
        "metadata": meta,
    }

# From this file, not the working directory. The old test - "cwd has data/,
# else its parent" - picked the wrong folder in any fresh clone, because data/
# is gitignored. Found by reproducing CI in a clean clone (README, "Tests and CI").
REPO_ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_FILE = REPO_ROOT / "evals" / "eval_questions.md"
STORE_CACHE = REPO_ROOT / "eval_stores"
RESULTS_DIR = REPO_ROOT / "evals" / "results"

# Each entry is one configuration to compare. `name` is used as the column
# heading in the report and as the cache key, so keep it short and unique.
#
# Only vary one axis at a time. Comparing 600/k=4 against 1000/k=7 confounds
# granularity with total context volume (k x chunk_size), and the result cannot
# be attributed to either.
#
# `provider` is optional and defaults to OpenAI, so the four configurations
# below are byte-for-byte the comparison they always were.
#
# These four are the sweep of 2026-08-06, kept so the result is reproducible.
# emb-large-1000-k4 won, 9/10 (first graded 10/10; Q8 corrected, docs/15), and is now the default in ingest.py and query.py;
# see the Results section of evals/eval_questions.md.
CONFIGS = [
    {
        "name": "base-1000-k4",
        "chunk_size": 1000,
        "chunk_overlap": 150,
        "embedding": "text-embedding-3-small",
        "k": 4,
        "llm": "gpt-4o-mini",
    },
    {
        "name": "large-1500-k4",
        "chunk_size": 1500,
        "chunk_overlap": 200,
        "embedding": "text-embedding-3-small",
        "k": 4,
        "llm": "gpt-4o-mini",
    },
    {
        "name": "base-1000-k7",
        "chunk_size": 1000,
        "chunk_overlap": 150,
        "embedding": "text-embedding-3-small",
        "k": 7,
        "llm": "gpt-4o-mini",
    },
    {
        "name": "emb-large-1000-k4",
        "chunk_size": 1000,
        "chunk_overlap": 150,
        "embedding": "text-embedding-3-large",
        "k": 4,
        "llm": "gpt-4o-mini",
    },
]

# The generator sweep: same store, same k, same prompt, three providers. Every
# entry keeps the winning retrieval settings, so the only thing that varies is
# who writes the answer - which is what makes a difference here attributable to
# the model rather than to the index.
#
# Model IDs are read from the environment because they are account-specific:
# Bedrock IDs carry a cross-region inference prefix, and the Azure "model" is
# really the deployment name chosen in AI Foundry. Copy them from the consoles.
#
#     python src/evaluate.py --sweep providers
PROVIDER_CONFIGS = [
    {
        "name": "gen-openai",
        "chunk_size": 1000,
        "chunk_overlap": 150,
        "embedding": "text-embedding-3-large",
        "k": 4,
        "provider": "openai",
        "llm": os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
    },
    {
        "name": "gen-bedrock",
        "chunk_size": 1000,
        "chunk_overlap": 150,
        "embedding": "text-embedding-3-large",
        "k": 4,
        "provider": "bedrock",
        "llm": os.environ.get("BEDROCK_CHAT_MODEL", ""),
    },
    {
        "name": "gen-azure",
        "chunk_size": 1000,
        "chunk_overlap": 150,
        "embedding": "text-embedding-3-large",
        "k": 4,
        "provider": "azure",
        "llm": os.environ.get("AZURE_CHAT_DEPLOYMENT", ""),
    },
]

SWEEPS = {"retrieval": CONFIGS, "providers": PROVIDER_CONFIGS}


def load_questions(path=QUESTIONS_FILE):
    """Parse questions out of evals/eval_questions.md.

    The markdown file is the single source of truth. Keeping a second copy of
    the questions in this script would let the two drift apart, which is exactly
    the class of bug that has already bitten this project twice (chunk size
    versus the store on disk).

    Expects headings of the form "## Q3 — ..." followed by a "**Question:**"
    line. Raises rather than silently evaluating a subset.
    """
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"^## (Q\d+)\s*—\s*(.+?)$.*?^\*\*Question:\*\*\s*(.+?)(?=\n\n)",
        re.MULTILINE | re.DOTALL,
    )
    questions = [
        {
            "id": qid,
            "category": category.strip(),
            "text": " ".join(body.split()),  # collapse wrapped lines
        }
        for qid, category, body in pattern.findall(text)
    ]
    if not questions:
        raise ValueError(f"No questions parsed from {path} — check the format.")
    return questions


def get_store(chunk_size, chunk_overlap, embedding, pages):
    """Return a vector store for these settings, building it only if needed.

    Stores are cached by setting, so a sweep that varies only k reuses one store
    and costs nothing extra to embed. `pages` is the cleaned corpus, loaded once
    by the caller and shared across every configuration.
    """
    slug = f"{embedding}_{chunk_size}_{chunk_overlap}".replace("/", "-")
    persist_dir = STORE_CACHE / slug
    embeddings = OpenAIEmbeddings(model=embedding)

    if persist_dir.exists():
        print(f"  store: reusing {slug}")
        return Chroma(persist_directory=str(persist_dir), embedding_function=embeddings)

    chunks = chunk_documents(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    print(f"  store: building {slug} ({len(chunks)} chunks)")
    with timed("  embed"):
        return Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=str(persist_dir),
        )


def answer(
    question, db, k, llm_model, provider=DEFAULT_PROVIDER, config_name="", retriever=None
):
    """Answer one question, returning the answer and the chunks behind it.

    Retrieval is done explicitly rather than inside an LCEL chain so the report
    can show which chunks produced each answer. A wrong answer is only
    diagnosable if the retrieved sources are recorded alongside it.

    Retrieval and generation are timed separately. They scale with different
    things - retrieval with the embedding model and index size, generation with
    how much context k puts in front of the LLM - and a single combined number
    would hide which one a configuration change actually cost.

    `retriever` is a hybrid.Retriever (docs/14). Without one, retrieval is the
    plain similarity search every earlier report used. The token usage of the
    generator call is returned so a caller can price the answer.
    """
    start = time.perf_counter()
    if retriever is None:
        docs = db.similarity_search(question, k=k)
    else:
        docs = retriever.search(question, k)
    retrieval_s = time.perf_counter() - start

    llm = get_chat_model(provider, llm_model, temperature=0)
    chain = PROMPT | llm | StrOutputParser()
    usage = UsageMetadataCallbackHandler()
    config = _trace_config(config_name, provider, llm_model)
    config["callbacks"] = [*config["callbacks"], usage]
    start = time.perf_counter()
    text = chain.invoke(
        {"context": format_docs(docs), "question": question},
        config=config,
    )
    generation_s = time.perf_counter() - start

    sources = [f"{d.metadata['source']} p.{d.metadata['page_label']}" for d in docs]
    return {
        "answer": text,
        "sources": sources,
        "retrieval_s": retrieval_s,
        "generation_s": generation_s,
        # Characters of context sent to the model - the thing k actually buys,
        # and the thing it actually costs.
        "context_chars": sum(len(d.page_content) for d in docs),
        "usage": dict(usage.usage_metadata),
        "docs": docs,
    }


async def answer_async(
    question, db, k, llm_model, provider=DEFAULT_PROVIDER, config_name=""
):
    """Async mirror of answer(): same steps, same timings, awaited I/O.

    Kept as a separate function rather than making answer() async so the
    sequential path stays a plain function call - the report semantics of the
    two paths differ (see run()) and hiding that behind one signature would
    invite mixing them up.
    """
    start = time.perf_counter()
    docs = await db.asimilarity_search(question, k=k)
    retrieval_s = time.perf_counter() - start

    llm = get_chat_model(provider, llm_model, temperature=0)
    chain = PROMPT | llm | StrOutputParser()
    start = time.perf_counter()
    text = await chain.ainvoke(
        {"context": format_docs(docs), "question": question},
        config=_trace_config(config_name, provider, llm_model),
    )
    generation_s = time.perf_counter() - start

    sources = [f"{d.metadata['source']} p.{d.metadata['page_label']}" for d in docs]
    return {
        "answer": text,
        "sources": sources,
        "retrieval_s": retrieval_s,
        "generation_s": generation_s,
        "context_chars": sum(len(d.page_content) for d in docs),
    }


async def _answer_all(questions, db, k, llm_model, concurrency, provider, config_name):
    """Answer one config's questions concurrently, order preserved."""
    sem = asyncio.Semaphore(concurrency)

    async def one(q):
        async with sem:
            return await answer_async(
                q["text"], db, k, llm_model, provider, config_name
            )

    return list(await asyncio.gather(*(one(q) for q in questions)))


def select_configs(configs):
    """Drop configurations whose model ID is unset, and say which and why.

    Filtering happens before the first call, which is the point: a sweep with
    an unset AZURE_CHAT_DEPLOYMENT would otherwise pay for the OpenAI and
    Bedrock columns and then fail on the third. Same principle as the
    credential check in providers.py, applied to the sweep.

    Skipping is deliberate rather than fatal. Provider accounts arrive one at a
    time, and a two-provider comparison is a real result; it just has to be
    reported as a two-provider comparison, which is why the skip is printed
    rather than silent. Below two columns there is nothing to compare, so that
    does stop the run.
    """
    runnable = [c for c in configs if c.get("llm")]
    for c in configs:
        if not c.get("llm"):
            print(f"  skipping {c['name']}: no model ID set for this provider")
    if len(runnable) < 2 and len(configs) > 1:
        raise SystemExit(
            "Fewer than two configurations are runnable - nothing to compare. "
            "Set the missing environment variables (see PROVIDER_CONFIGS)."
        )
    return runnable


def run(configs=CONFIGS, questions=None, concurrency=1):
    """Answer every question under every configuration.

    concurrency=1 (the default) answers sequentially and is what report numbers
    should be produced with: each question's retrieval and generation timings
    then measure that call alone. Higher values run questions within a config
    concurrently under a semaphore - the wall clock drops roughly by the
    concurrency factor, but per-question timings start to include waiting on
    shared rate limits, so they are no longer comparable across runs. Use it to
    iterate cheaply, not to publish latencies.
    """
    questions = questions or load_questions()
    configs = select_configs(configs)
    print(f"{len(questions)} questions x {len(configs)} configs")

    # Load and clean once: identical for every configuration, and re-reading the
    # PDFs per config would dominate the runtime for no reason.
    with timed("load + clean corpus"):
        pages = clean_documents(load_documents())

    results = {}
    for config in configs:
        print(f"\n[{config['name']}]")
        db = get_store(
            config["chunk_size"], config["chunk_overlap"], config["embedding"], pages
        )
        provider = config.get("provider", DEFAULT_PROVIDER)
        with timed(f"  {config['name']} answers"):
            if concurrency == 1:
                results[config["name"]] = [
                    answer(
                        q["text"],
                        db,
                        config["k"],
                        config["llm"],
                        provider,
                        config["name"],
                    )
                    for q in questions
                ]
            else:
                results[config["name"]] = asyncio.run(
                    _answer_all(
                        questions,
                        db,
                        config["k"],
                        config["llm"],
                        concurrency,
                        provider,
                        config["name"],
                    )
                )

    # Traces batch in a background thread, so a sweep that finishes and exits
    # immediately can drop the last of them.
    flush()
    return questions, results


def write_report(questions, results, configs=CONFIGS, results_dir=RESULTS_DIR):
    """Write a markdown report grouped by question.

    Grouped by question, not by configuration: the point is to compare answers
    to the same question, and scrolling between sections to do that defeats the
    purpose. Grades are left blank - they are a judgement call, made by reading.
    """
    results_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    path = results_dir / f"eval_{stamp}.md"

    lines = [f"# Eval run {stamp}", ""]

    # The retrieval column appears only when a configuration sets a mode
    # (docs/14), so earlier sweeps write the table they always wrote. It goes
    # last: judge.parse_report reads the first five cells by position.
    with_mode = any("retrieval" in c for c in configs)
    lines += [
        "## Configurations",
        "",
        "| name | chunk | overlap | embedding | k | generator |"
        + (" retrieval |" if with_mode else ""),
        "|---|---|---|---|---|---|" + ("---|" if with_mode else ""),
    ]
    for c in configs:
        lines.append(
            f"| {c['name']} | {c['chunk_size']} | {c['chunk_overlap']} "
            f"| {c['embedding']} | {c['k']} "
            f"| {describe(c.get('provider', DEFAULT_PROVIDER), c['llm'])} |"
            + (f" {c.get('retrieval', 'vector')} |" if with_mode else "")
        )
    lines.append("")

    # Latency summary. Averages over the whole question set, so a single slow
    # answer does not decide the comparison.
    # Dollars appear only when the caller priced the answers ("usd" on each
    # result, set by evaluate_hybrid.py); the harness itself holds no prices.
    priced = all("usd" in r for c in configs for r in results[c["name"]])
    lines += [
        "## Cost per question (mean)",
        "",
        "| config | retrieval | generation | context chars |"
        + (" generator cost |" if priced else ""),
        "|---|---|---|---|" + ("---|" if priced else ""),
    ]
    for c in configs:
        runs = results[c["name"]]
        n = len(runs)
        lines.append(
            f"| {c['name']} "
            f"| {sum(r['retrieval_s'] for r in runs) / n:.2f}s "
            f"| {sum(r['generation_s'] for r in runs) / n:.2f}s "
            f"| {sum(r['context_chars'] for r in runs) // n:,} |"
            + (f" ${sum(r['usd'] for r in runs) / n:.6f} |" if priced else "")
        )
    lines.append("")

    lines += ["## Grades", "", "| Q | " + " | ".join(c["name"] for c in configs) + " |"]
    lines.append("|---" * (len(configs) + 1) + "|")
    for q in questions:
        lines.append(f"| {q['id']} | " + " | ".join([""] * len(configs)) + " |")
    lines += ["", "_Fill in by reading the answers below: pass / partial / fail._", ""]

    for i, q in enumerate(questions):
        lines += [f"## {q['id']} — {q['category']}", "", f"**{q['text']}**", ""]
        for c in configs:
            r = results[c["name"]][i]
            timing = (
                f"retrieval {r['retrieval_s']:.2f}s · "
                f"generation {r['generation_s']:.2f}s · "
                f"{r['context_chars']:,} chars"
            )
            lines += [f"### {c['name']}", "", f"_{timing}_", "", r["answer"], ""]
            lines += ["<details><summary>retrieved</summary>", ""]
            lines += [f"- {s}" for s in r["sources"]]
            lines += ["", "</details>", ""]

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Questions in flight per config. 1 = sequential, the setting for "
        "report numbers; higher trades timing comparability for wall clock.",
    )
    parser.add_argument(
        "--sweep",
        choices=sorted(SWEEPS),
        default="retrieval",
        help="retrieval: the chunking/embedding/k comparison (default). "
        "providers: same store and k, one column per model provider.",
    )
    args = parser.parse_args()

    # Filtered here rather than only inside run(), so the report is written
    # against exactly the configurations that produced results.
    configs = select_configs(SWEEPS[args.sweep])
    with timed("total"):
        questions, results = run(configs=configs, concurrency=args.concurrency)
        report = write_report(questions, results, configs=configs)
    print(f"\nReport: {report}")
