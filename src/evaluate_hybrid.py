"""Hybrid search and reranking against the vector baseline (docs/14).

    python src/evaluate_hybrid.py --retrieval-only   # no LLM, ~$0.001 of embeddings
    python src/evaluate_hybrid.py                    # plus 30 answers, ~$0.01

Two parts, so retrieval can be judged before any model writes an answer.

**Retrieval.** Every question with gold evidence (evals/retrieval_gold.md: Q1-Q8
and the two-document set X1-X5) is retrieved under every mode. Scored per
question: is every piece of evidence in the top k, is every required document
there, at which rank the first evidence appears, and whether the evidence was
in the candidate pool at all (if it was not, no reranker could have found it).
Writes `hybrid_retrieval_<stamp>.md` and `.json`.

**Answers.** The ten eval questions, answered by gpt-4o-mini under `vector`,
`hybrid` and `hybrid-rerank`, everything else as in the baseline
(text-embedding-3-large, 1000/150, k=4, same prompt). Written as an ordinary
eval report, so it is hand-graded and judged like every report before it:

    python src/judge.py evals/results/eval_<stamp>.md

judge.py rebuilds each answer's context with the same retrieval mode and stops
if it no longer matches what the report recorded.

The store is the cached eval store the hand-graded reports used, not
chroma_db/. See docs/14 for why that matters.
"""

import argparse
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).parent))

from evaluate import (  # noqa: E402
    REPO_ROOT,
    RESULTS_DIR,
    STORE_CACHE,
    answer,
    get_store,
    load_questions,
    write_report,
)
from evaluate_multi import cost_of  # noqa: E402
from hybrid import (  # noqa: E402
    CANDIDATES,
    DIAGNOSTIC_MODES,
    MODES,
    RERANK_MODEL,
    RERANK_N,
    RRF_K,
    BM25Index,
    Retriever,
    cross_encoder,
)
from ingest import timed  # noqa: E402
from tracing import flush  # noqa: E402

GOLD_FILE = REPO_ROOT / "evals" / "retrieval_gold.md"

BASE = {
    "chunk_size": 1000,
    "chunk_overlap": 150,
    "embedding": "text-embedding-3-large",
    "k": 4,
    "llm": "gpt-4o-mini",
}
CONFIGS = [
    {"name": "vector", **BASE, "retrieval": "vector"},
    {"name": "hybrid", **BASE, "retrieval": "hybrid"},
    {"name": "hybrid-rerank", **BASE, "retrieval": "hybrid-rerank"},
]

# Alias -> substring of the chunk's source file name, case-insensitive. The
# substrings match both Attention files (the old eval store has the NeurIPS
# copy, chroma_db/ the arXiv one).
DOCS = {
    "attention": "attention",
    "bert": "bert",
    "gpt3": "few-shot learners",
    "instructgpt": "follow instructions",
    "lora": "lora",
    "rag": "retrieval-augmented",
}


# --------------------------------------------------------------------------- gold


def load_gold(path=GOLD_FILE, questions=None):
    """Parse evals/retrieval_gold.md into {id: {"text", "evidence": [...]}}.

    Q entries take their text from eval_questions.md, so the two files cannot
    disagree about what was asked. X entries carry their own.
    """
    questions = {q["id"]: q["text"] for q in (questions or load_questions())}
    text = Path(path).read_text(encoding="utf-8")
    gold = {}
    for block in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
        m = re.match(r"([QX]\d+)\b", block)
        if not m:
            continue
        qid = m.group(1)
        evidence = []
        for alias, pages, pattern, note in re.findall(
            r"^- (\w+) · ([\d, ]+?)(?: · /(.+?)/(?= — |$))?(?: — (.*))?$", block, re.MULTILINE
        ):
            if alias not in DOCS:
                raise ValueError(f"{qid}: unknown document alias {alias!r}")
            if not pattern:
                raise ValueError(f"{qid}: evidence line for {alias} has no /pattern/")
            evidence.append(
                {
                    "doc": alias,
                    "pages": sorted(int(p) for p in pages.split(",")),
                    "pattern": pattern,
                    "note": note.strip(),
                }
            )
        if not evidence:
            raise ValueError(f"{qid}: no evidence lines parsed")
        q = re.search(r"^\*\*Question:\*\*\s*(.+)$", block, re.MULTILINE)
        question = q.group(1).strip() if q else questions.get(qid)
        if not question:
            raise ValueError(f"{qid}: no question text")
        gold[qid] = {"text": question, "evidence": evidence}
    if not gold:
        raise ValueError(f"No entries parsed from {path}")
    return gold


def doc_alias(doc):
    source = doc.metadata.get("source", "").lower()
    for alias, needle in DOCS.items():
        if needle in source:
            return alias
    return None


def pdf_page(doc):
    """1-based PDF page, the convention of the gold file."""
    return doc.metadata["page"] + 1


def on_page(doc, piece):
    """Page level: the chunk comes from a page that carries the evidence."""
    return doc_alias(doc) == piece["doc"] and pdf_page(doc) in piece["pages"]


def answers(doc, piece):
    """Chunk level: that page, and the chunk itself contains the answering text."""
    return on_page(doc, piece) and re.search(piece["pattern"], doc.page_content, re.I) is not None


def score(docs, evidence, pool=None):
    """Retrieval scores for one question: docs is the top k, best first.

    `all_pages` is what the brief asked for (right document and page in the
    top k); `all_chunks` is the stricter reading (the answering chunk itself).
    Ranks and the candidate pool are scored at chunk level: a page-level hit
    on a chunk that does not answer is not a rank worth reporting.
    """
    pages = [any(on_page(d, piece) for d in docs) for piece in evidence]
    chunks = [any(answers(d, piece) for d in docs) for piece in evidence]
    ranks = [i for i, d in enumerate(docs, 1) if any(answers(d, p) for p in evidence)]
    needed_docs = {p["doc"] for p in evidence}
    got_docs = {doc_alias(d) for d in docs}
    result = {
        "all_pages": all(pages),
        "all_chunks": all(chunks),
        "chunks_found": sum(chunks),
        "evidence_needed": len(evidence),
        "all_docs": needed_docs <= got_docs,
        "first_rank": ranks[0] if ranks else None,
    }
    if pool is not None:
        result["in_pool"] = all(any(answers(d, piece) for d in pool) for piece in evidence)
    return result


def check_gold(db, gold):
    """Every evidence line must match at least one chunk in the store; print
    how many, so a pattern that matches too much is visible too."""
    got = db.get(include=["documents", "metadatas"])
    docs = [Document(page_content=t, metadata=m)
            for t, m in zip(got["documents"], got["metadatas"], strict=True)]
    bad = 0
    for qid, g in gold.items():
        for piece in g["evidence"]:
            hits = [d for d in docs if answers(d, piece)]
            pages = sorted({pdf_page(d) for d in hits})
            print(f"  {qid} {piece['doc']:12} {len(hits)} chunk(s) on pages {pages}")
            bad += not hits
    if bad:
        raise SystemExit(f"{bad} evidence line(s) match no chunk in the store.")


def doc_alias_of(source):
    source = source.lower()
    return next((a for a, needle in DOCS.items() if needle in source), source[:12])


def label(doc):
    return f"{doc.metadata['source']} p.{doc.metadata['page_label']}"


# --------------------------------------------------------------------------- retrieval


def run_retrieval(db, gold, k, modes, repeats=3, rerank_model=RERANK_MODEL):
    """Retrieve every gold question under every mode; score and time it.

    Timed with every one-off cost paid up front (BM25 index, cross-encoder
    load), and repeated: the vector search includes a network call to embed
    the question, whose latency varies far more than BM25 or RRF do. The
    median of `repeats` calls is reported.
    """
    setup = {}
    with timed("BM25 index"):
        start = time.perf_counter()
        bm25 = BM25Index.from_store(db)
        setup["bm25_build_s"] = time.perf_counter() - start
    if any("rerank" in m for m in modes):
        start = time.perf_counter()
        scorer = cross_encoder(rerank_model)
        setup["reranker_load_s"] = time.perf_counter() - start
        scorer("warm-up", ["warm-up"])
    else:
        scorer = None

    retrievers = {m: Retriever(db, m, bm25=bm25, scorer=scorer) for m in modes}
    rows = []
    for qid, g in gold.items():
        for mode, r in retrievers.items():
            times = []
            for _ in range(repeats):
                start = time.perf_counter()
                docs = r.search(g["text"], k)
                times.append(time.perf_counter() - start)
            pool = r.candidates_for(g["text"])
            if mode != "vector":
                pool = pool[: RERANK_N] if "rerank" in mode else pool
            rows.append(
                {
                    "id": qid,
                    "mode": mode,
                    "sources": [label(d) for d in docs],
                    "pdf_pages": [pdf_page(d) for d in docs],
                    "offsets": [d.metadata.get("start_index") for d in docs],
                    "latency_s": statistics.median(times),
                    "pool_size": len(pool),
                    **score(docs, g["evidence"], pool),
                }
            )
        print(f"  {qid}: " + "  ".join(
            f"{row['mode']}={'Y' if row['all_chunks'] else 'n'}"
            for row in rows[-len(modes):]
        ))
    return rows, setup


def summarise(rows, modes, ids):
    """Per mode over a set of question ids."""
    out = {}
    for mode in modes:
        sel = [r for r in rows if r["mode"] == mode and r["id"] in ids]
        n = len(sel)
        out[mode] = {
            "n": n,
            "all_pages": sum(r["all_pages"] for r in sel),
            "all_chunks": sum(r["all_chunks"] for r in sel),
            "all_docs": sum(r["all_docs"] for r in sel),
            "chunks_found": sum(r["chunks_found"] for r in sel),
            "evidence_needed": sum(r["evidence_needed"] for r in sel),
            "in_pool": sum(r["in_pool"] for r in sel),
            "first_rank_1": sum(r["first_rank"] == 1 for r in sel),
            "mrr": sum(1 / r["first_rank"] for r in sel if r["first_rank"]) / n if n else 0,
            "median_latency_s": statistics.median(r["latency_s"] for r in sel) if n else 0,
        }
    return out


def write_retrieval(rows, setup, gold, modes, k, results_dir=RESULTS_DIR, stamp=None,
                    rerank_model=RERANK_MODEL, suffix=""):
    stamp = stamp or datetime.now().strftime("%Y-%m-%d_%H%M")
    results_dir = Path(results_dir)
    results_dir.mkdir(exist_ok=True)
    base = results_dir / f"hybrid_retrieval_{stamp}{'_' + suffix if suffix else ''}"

    sets = {
        "Q1-Q8 (eval set)": [q for q in gold if q.startswith("Q")],
        "two-document questions (Q6, X1-X5)": ["Q6"] + [q for q in gold if q.startswith("X")],
    }
    summary = {name: summarise(rows, modes, ids) for name, ids in sets.items()}

    meta = {
        "k": k,
        "candidates": CANDIDATES,
        "rrf_k": RRF_K,
        "rerank_n": RERANK_N,
        "rerank_model": rerank_model,
        "store": "eval_stores/text-embedding-3-large_1000_150",
        **setup,
    }
    base.with_suffix(".json").write_text(
        json.dumps({"meta": meta, "summary": summary, "rows": rows}, indent=2),
        encoding="utf-8",
    )

    lines = [
        f"# Hybrid retrieval {stamp}",
        "",
        f"k={k} · candidates {CANDIDATES} per retriever · RRF k={RRF_K} · "
        f"rerank top {RERANK_N} with `{rerank_model}` on CPU · "
        f"BM25 index {setup['bm25_build_s']:.2f}s"
        + (f" · reranker load {setup['reranker_load_s']:.1f}s"
           if "reranker_load_s" in setup else ""),
        "",
        "Latency is the median of three calls per question and includes the "
        "network call that embeds the question.",
        "",
    ]
    for name, by_mode in summary.items():
        lines += [
            f"## {name}",
            "",
            "| mode | evidence pages in top k | answering chunks in top k | "
            "evidence pieces found | all documents in top k | "
            "answering chunks in candidate pool | answering chunk at rank 1 | MRR | "
            "median latency |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for mode, s in by_mode.items():
            n = s["n"]
            lines.append(
                f"| {mode} | {s['all_pages']}/{n} | {s['all_chunks']}/{n} | "
                f"{s['chunks_found']}/{s['evidence_needed']} | {s['all_docs']}/{n} | "
                f"{s['in_pool']}/{n} | {s['first_rank_1']}/{n} | {s['mrr']:.2f} | "
                f"{s['median_latency_s'] * 1000:.0f} ms |"
            )
        lines.append("")

    lines += ["## Per question", ""]
    for qid, g in gold.items():
        lines += [f"### {qid}", "", f"**{g['text']}**", ""]
        lines += [
            "Evidence: " + "; ".join(
                f"{p['doc']} pdf p.{', '.join(map(str, p['pages']))}" for p in g["evidence"]
            ),
            "",
            "| mode | answering chunks | first rank | in pool | top k (pdf page@offset) |",
            "|---|---|---|---|---|",
        ]
        for r in rows:
            if r["id"] != qid:
                continue
            top = ", ".join(
                f"{doc_alias_of(src)} {p}@{o}"
                for src, p, o in zip(r["sources"], r["pdf_pages"], r["offsets"], strict=True)
            )
            lines.append(
                f"| {r['mode']} | {r['chunks_found']}/{r['evidence_needed']} | "
                f"{r['first_rank'] or '–'} | {'yes' if r['in_pool'] else 'no'} | {top} |"
            )
        lines.append("")
    base.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    return base.with_suffix(".md"), summary


# --------------------------------------------------------------------------- answers


def run_answers(db, questions, configs=CONFIGS):
    """Answer every question under every mode, sequentially, and price it."""
    bm25 = BM25Index.from_store(db)
    scorer = cross_encoder() if any("rerank" in c["retrieval"] for c in configs) else None
    if scorer:
        scorer("warm-up", ["warm-up"])
    results = {}
    for c in configs:
        retriever = Retriever(db, c["retrieval"], bm25=bm25, scorer=scorer)
        with timed(f"  {c['name']} answers"):
            runs = []
            for q in questions:
                r = answer(q["text"], db, c["k"], c["llm"], config_name=c["name"],
                           retriever=retriever)
                r["usd"], r["tokens"] = cost_of(r["usage"])
                runs.append(r)
            results[c["name"]] = runs
    flush()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--retrieval-only", action="store_true",
                        help="Score retrieval against the gold set; no answers.")
    parser.add_argument("--repeats", type=int, default=3,
                        help="Timed calls per question and mode (median reported).")
    parser.add_argument("--rerank-model", default=RERANK_MODEL,
                        help="Cross-encoder for the retrieval part. The answer "
                        "run always uses hybrid.RERANK_MODEL.")
    parser.add_argument("--suffix", default="", help="Appended to the report names.")
    parser.add_argument("--check-gold", action="store_true",
                        help="Check every gold pattern matches a chunk; nothing else.")
    args = parser.parse_args()

    slug = f"{BASE['embedding']}_{BASE['chunk_size']}_{BASE['chunk_overlap']}"
    if not (STORE_CACHE / slug).exists():
        raise SystemExit(
            f"No cached store {slug}. The baseline was measured on it; building a "
            "new one would compare against a different index."
        )
    db = get_store(BASE["chunk_size"], BASE["chunk_overlap"], BASE["embedding"], None)
    print(f"store: {db._collection.count()} chunks")

    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    gold = load_gold()
    if args.check_gold:
        check_gold(db, gold)
        return
    modes = list(MODES) + list(DIAGNOSTIC_MODES)
    rows, setup = run_retrieval(db, gold, BASE["k"], modes, repeats=args.repeats,
                                rerank_model=args.rerank_model)
    report, summary = write_retrieval(rows, setup, gold, modes, BASE["k"], stamp=stamp,
                                      rerank_model=args.rerank_model, suffix=args.suffix)
    for name, by_mode in summary.items():
        print(name)
        for mode, s in by_mode.items():
            print(f"  {mode:14} pages {s['all_pages']}/{s['n']}  "
                  f"chunks {s['all_chunks']}/{s['n']}  "
                  f"in pool {s['in_pool']}/{s['n']}  MRR {s['mrr']:.2f}")
    print(f"Retrieval report: {report}")
    if args.retrieval_only:
        return

    questions = load_questions()
    results = run_answers(db, questions)
    for c in CONFIGS:
        runs = results[c["name"]]
        print(f"  {c['name']}: ${sum(r['usd'] for r in runs):.4f} for {len(runs)} answers")
    path = write_report(questions, results, configs=CONFIGS)
    print(f"Answer report: {path}  (hand-grade it, then run src/judge.py on it)")


if __name__ == "__main__":
    main()
