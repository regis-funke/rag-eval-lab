"""Two judges over a saved eval report, and the disagreement between them.

    python src/judge.py evals/results/eval_2026-08-12_1203.md

Writes `evals/results/judged_<name>.md` and prints agreement against the hand
grades already in that report.

**Why two judges.** They answer different questions, and docs/08 is the reason
the difference matters. Nova's Q6 answer adds that BERT fine-tuning retrains
all parameters. That claim is *true* and it is *not in the retrieved context*,
which covers LoRA only. A judge grading correctness passes it. A judge grading
groundedness must fail it. An answer can be right and unsupported at the same
time, and one number cannot say so. (docs/08 first made this case with Nova's
Q5; that one turned out to be in the context after all, see docs/15.)

- `judge_groundedness` sees the question, the answer and **the retrieved
  context only**. Never the expected answer: given the expected answer it could
  mark a claim supported because it is true, which is precisely the confusion
  being measured.
- `judge_correctness` sees the question, the answer and **the verified expected
  answer only**. Never the context, symmetrically.

**Why schema-enforced output.** Both judges return Pydantic models through
`with_structured_output`, which uses the provider's JSON-schema mode rather than
asking for JSON in the prompt and hoping. A judge whose own output needs
defensive parsing is the least trustworthy component in a measurement pipeline.
This is also the gap docs/README listed as queued: structured outputs enforced
by the provider, not instructed.

**Why the verdict is computed, not generated.** `GroundednessVerdict` carries
the per-claim breakdown and nothing else; "grounded" or "leaked" is derived in
Python from the claims. Asking the model for both a breakdown and a conclusion
creates two sources of truth that can contradict each other, and then the
interesting cases are the ones where the model's own summary disagrees with its
own evidence - noise, not signal.

**Why claims are itemised.** "Is this answer grounded" is too coarse for the
failures that actually occur. Q5 and Q6 are answers where most claims are
supported and one is not. A single boolean either passes them, which misses the
leak, or fails them, which misreads a mostly-good answer as a bad one. The hand
grades call these *partial*; a per-claim list is what reproduces that.

**The judge is measured, not trusted.** The report already contains hand grades
verified against the source PDFs. This script reports agreement and lists every
disagreement individually, because an unvalidated judge is a way of generating
numbers, not evidence. See docs/10.

Cost: two judge calls per answer, roughly $0.25 for a twenty-answer report on
`gpt-4o`. Judge model is configurable:

    JUDGE_PROVIDER=openai JUDGE_MODEL=gpt-4o python src/judge.py <report>

Note for a Bedrock judge: `ChatBedrockConverse` does not support the
`json_schema` method, so `with_structured_output` there needs
`method="function_calling"`. Handled in `_structured()` below.
"""

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent))

from evaluate import QUESTIONS_FILE, RESULTS_DIR, STORE_CACHE, get_store  # noqa: E402
from hybrid import MODES as RETRIEVAL_MODES  # noqa: E402
from hybrid import Retriever  # noqa: E402
from providers import get_chat_model  # noqa: E402
from tracing import callbacks, flush  # noqa: E402

JUDGE_PROVIDER = os.environ.get("JUDGE_PROVIDER", "openai")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gpt-4o")


# --------------------------------------------------------------------------- schemas


class ClaimVerdict(BaseModel):
    """One factual assertion from the answer, and whether the context carries it."""

    claim: str = Field(description="A single factual assertion made by the answer.")
    supported: bool = Field(
        description=(
            "True only if the provided context states or directly entails this "
            "claim. A claim that is true in the world but absent from the "
            "context is NOT supported."
        )
    )
    evidence: str = Field(
        description=(
            "The sentence from the context that supports the claim, quoted "
            "verbatim. Empty string when the claim is unsupported."
        )
    )


class GroundednessVerdict(BaseModel):
    """Per-claim breakdown. The overall verdict is computed from it, not asked for."""

    is_refusal: bool = Field(
        description=(
            "True if the answer declines to answer because the context does not "
            "contain the information. A refusal is grounded by definition and "
            "should carry no claims."
        )
    )
    claims: list[ClaimVerdict] = Field(
        description="Every factual assertion in the answer, one entry each."
    )


class CorrectnessVerdict(BaseModel):
    """The hand-grading rubric from evals/eval_questions.md, applied by a model."""

    grade: Literal["pass", "partial", "fail"]
    reason: str = Field(description="One sentence. What decided the grade.")


GROUNDEDNESS_PROMPT = """You are auditing whether an answer is supported by the \
context it was given.

Split the answer into its individual factual assertions. For each one, decide \
whether THE PROVIDED CONTEXT states or directly entails it.

The single rule that matters: judge support, not truth. A claim may be entirely \
correct, and may even come from the same document the context was drawn from, \
and still be unsupported here because this context does not contain it. Mark \
those unsupported. Do not use anything you know about the subject.

If the answer declines to answer on the grounds that the context lacks the \
information, set is_refusal true and return no claims.

QUESTION:
{question}

CONTEXT:
{context}

ANSWER:
{answer}"""

CORRECTNESS_PROMPT = """You are grading an answer against a reference answer \
that a human verified against the source document.

pass    - contains the expected fact and cites the right document
partial - correct as far as it goes, but omits part of the expected answer, or \
states the fact without a usable citation
fail    - wrong, hallucinated, or refuses when the corpus does contain the answer

For refusal questions, where the expected answer is a refusal, declining IS the \
pass and answering is the fail.

Judge only against the reference. Do not reward extra material it does not \
mention, and do not penalise wording differences.

QUESTION:
{question}

REFERENCE ANSWER:
{expected}

ANSWER UNDER TEST:
{answer}"""


# --------------------------------------------------------------------------- judging


def _structured(schema, provider=JUDGE_PROVIDER, model=JUDGE_MODEL):
    """Bind a response schema the provider enforces, not one the prompt requests."""
    llm = get_chat_model(provider, model, temperature=0)
    if provider == "openai":
        return llm.with_structured_output(schema, method="json_schema", strict=True)
    # Converse exposes tool use but not a JSON-schema response format.
    return llm.with_structured_output(schema, method="function_calling")


def _config(name, question_id):
    return {
        "callbacks": callbacks(),
        "run_name": f"judge:{name}",
        "tags": ["judge", name, JUDGE_MODEL],
        "metadata": {"question": question_id, "judge_model": JUDGE_MODEL},
    }


def judge_groundedness(question, answer, context, question_id="", judge=None):
    """Is every claim in the answer carried by this context? Context only."""
    judge = judge or _structured(GroundednessVerdict)
    verdict = judge.invoke(
        GROUNDEDNESS_PROMPT.format(question=question, context=context, answer=answer),
        config=_config("groundedness", question_id),
    )
    return verdict


def judge_correctness(question, answer, expected, question_id="", judge=None):
    """Does the answer match the human-verified reference? Reference only."""
    judge = judge or _structured(CorrectnessVerdict)
    return judge.invoke(
        CORRECTNESS_PROMPT.format(question=question, expected=expected, answer=answer),
        config=_config("correctness", question_id),
    )


def grade_from(verdict: GroundednessVerdict) -> str:
    """Derive the report grade from the claim list. Computed, never generated.

    Mirrors the hand-grading convention: an answer that is right about the
    question and adds one unsupported aside is *partial*, not *fail*. A refusal
    is grounded. An answer with no supported claims at all has nothing behind
    it.
    """
    if verdict.is_refusal:
        return "pass"
    if not verdict.claims:
        return "fail"
    unsupported = [c for c in verdict.claims if not c.supported]
    if not unsupported:
        return "pass"
    if len(unsupported) == len(verdict.claims):
        return "fail"
    return "partial"


# --------------------------------------------------------------------------- parsing


def parse_expected(path=QUESTIONS_FILE):
    """Pull the verified reference answers out of evals/eval_questions.md."""
    text = Path(path).read_text(encoding="utf-8")
    pattern = re.compile(
        r"^## (Q\d+)\s*—.*?^\*\*Expected:\*\*\s*(.+?)(?=\n\n)",
        re.MULTILINE | re.DOTALL,
    )
    found = {qid: " ".join(body.split()) for qid, body in pattern.findall(text)}
    if not found:
        raise SystemExit(f"No '**Expected:**' blocks found in {path}.")
    return found


def parse_report(path):
    """Extract configurations, answers, recorded sources and hand grades.

    The report is the artefact that was hand-graded, so it is what has to be
    judged: re-running the sweep would produce different answer text and the
    grades would no longer describe it.
    """
    text = Path(path).read_text(encoding="utf-8")

    configs = {}
    for row in re.findall(
        r"^\|\s*([\w-]+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([\w.-]+)\s*\|\s*(\d+)\s*\|(.*)$",
        text,
        re.MULTILINE,
    ):
        name, chunk, overlap, embedding, k, rest = row
        # Reports from docs/14 on carry the retrieval mode after the generator.
        # Earlier reports have no such cell: their retrieval was plain vector.
        cells = [c.strip() for c in rest.split("|") if c.strip()]
        mode = cells[1] if len(cells) > 1 and cells[1] in RETRIEVAL_MODES else "vector"
        configs[name] = {
            "chunk_size": int(chunk),
            "chunk_overlap": int(overlap),
            "embedding": embedding,
            "k": int(k),
            "retrieval": mode,
        }
    if not configs:
        raise SystemExit(f"Could not parse the Configurations table in {path}.")

    grades = {}
    for qid, *cells in re.findall(r"^\|\s*(Q\d+)\s*\|(.+)$", text, re.MULTILINE):
        values = [c.strip().strip("*").strip() or None for c in cells[0].split("|")]
        grades[qid] = [v for v in values if v is not None]

    items = []
    for block in re.split(r"^## (?=Q\d+\s*—)", text, flags=re.MULTILINE)[1:]:
        qid = re.match(r"(Q\d+)", block).group(1)
        for name in configs:
            m = re.search(
                r"^### " + re.escape(name) + r"\n\n_[^\n]*_\n\n(.*?)<details>"
                r"<summary>retrieved</summary>\n\n(.*?)\n\n</details>",
                block,
                re.S | re.M,
            )
            if not m:
                continue
            items.append(
                {
                    "question_id": qid,
                    "config": name,
                    "answer": m.group(1).strip(),
                    "sources": [
                        line.lstrip("- ").strip()
                        for line in m.group(2).strip().splitlines()
                        if line.strip()
                    ],
                }
            )
    if not items:
        raise SystemExit(f"Could not parse any answers out of {path}.")
    return configs, items, grades


def rebuild_context(question, config, recorded_sources):
    """The context this answer was given, as the one string the judges read."""
    return "\n\n".join(
        f"[{d.metadata['source']} p.{d.metadata['page_label']}]\n{d.page_content}"
        for d in rebuild_docs(question, config, recorded_sources)
    )


def rebuild_docs(question, config, recorded_sources):
    """Re-retrieve the chunks this answer was given, and prove they are the same.

    Retrieval is deterministic for a fixed store, question and k, so the context
    can be reconstructed rather than stored. That is only safe if it is checked:
    if the cached store has changed since the run, the reconstruction would be
    silently wrong and every groundedness verdict built on it would be wrong
    too. So the recovered document-and-page sequence is compared against the
    sequence the report recorded, and a mismatch stops the run.
    """
    db = get_store(
        config["chunk_size"], config["chunk_overlap"], config["embedding"], None
    )
    mode = config.get("retrieval", "vector")
    if mode == "vector":
        docs = db.similarity_search(question, k=config["k"])
    else:
        docs = Retriever(db, mode).search(question, config["k"])
    got = [f"{d.metadata['source']} p.{d.metadata['page_label']}" for d in docs]
    if got != recorded_sources:
        raise SystemExit(
            "Retrieval no longer reproduces the report.\n"
            f"  recorded:      {recorded_sources}\n"
            f"  reconstructed: {got}\n"
            "The cached store has changed; judging it would grade these answers "
            "against context they never saw."
        )
    return docs


# --------------------------------------------------------------------------- report


def write_judged(path, rows, agreement, out_dir=RESULTS_DIR):
    name = Path(path).stem
    out = Path(out_dir) / f"judged_{name}.md"
    lines = [
        f"# Judged: {name}",
        "",
        f"Judge: `{JUDGE_PROVIDER}:{JUDGE_MODEL}`. Groundedness sees the retrieved "
        "context and never the reference answer; correctness sees the reference "
        "answer and never the context.",
        "",
        "## Agreement with the hand grades",
        "",
        "| judge | agrees | disagrees | rate |",
        "|---|---|---|---|",
    ]
    for label, (ok, total) in agreement.items():
        rate = f"{ok / total * 100:.0f}%" if total else "n/a"
        lines.append(f"| {label} | {ok} | {total - ok} | {rate} |")
    lines += [
        "",
        "## Verdicts",
        "",
        "| Q | config | hand | groundedness | correctness | unsupported claims |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['question_id']} | {r['config']} | {r['hand'] or '-'} | "
            f"{r['grounded_grade']} | {r['correct_grade']} | {r['n_unsupported']} |"
        )
    lines += ["", "## Unsupported claims, in full", ""]
    for r in rows:
        if not r["unsupported"]:
            continue
        lines.append(f"### {r['question_id']} · {r['config']}")
        lines.append("")
        for c in r["unsupported"]:
            lines.append(f"- {c}")
        lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", help="Path to an eval report to judge.")
    parser.add_argument(
        "--limit", type=int, default=0, help="Judge only the first N answers."
    )
    args = parser.parse_args()

    if not STORE_CACHE.exists():
        raise SystemExit(
            f"No cached stores at {STORE_CACHE}. Judging reconstructs the context "
            "each answer was given, which needs the store that produced it."
        )

    configs, items, grades = parse_report(args.report)
    expected = parse_expected()
    if args.limit:
        items = items[: args.limit]
    order = list(configs)
    print(f"{len(items)} answers · judge {JUDGE_PROVIDER}:{JUDGE_MODEL}")

    ground_judge = _structured(GroundednessVerdict)
    correct_judge = _structured(CorrectnessVerdict)

    rows = []
    agreement = {"groundedness": [0, 0], "correctness": [0, 0]}
    for item in items:
        qid, name = item["question_id"], item["config"]
        # Taken from the report rather than from eval_questions.md, so the judge
        # sees the exact string the run saw even if the question file has moved on.
        question = _question_text(args.report, qid)
        context = rebuild_context(question, configs[name], item["sources"])

        g = judge_groundedness(question, item["answer"], context, qid, ground_judge)
        c = judge_correctness(
            question, item["answer"], expected[qid], qid, correct_judge
        )
        unsupported = [cl.claim for cl in g.claims if not cl.supported]

        hand = None
        if qid in grades and name in order:
            idx = order.index(name)
            if idx < len(grades[qid]):
                hand = grades[qid][idx]

        gg = grade_from(g)
        for label, got in (("groundedness", gg), ("correctness", c.grade)):
            if hand:
                agreement[label][1] += 1
                agreement[label][0] += int(got == hand)

        rows.append(
            {
                "question_id": qid,
                "config": name,
                "hand": hand,
                "grounded_grade": gg,
                "correct_grade": c.grade,
                "n_unsupported": len(unsupported),
                "unsupported": unsupported,
            }
        )
        print(f"  {qid} {name}: grounded={gg} correct={c.grade} "
              f"unsupported={len(unsupported)}")

    flush()
    out = write_judged(args.report, rows, {k: tuple(v) for k, v in agreement.items()})
    for label, (ok, total) in agreement.items():
        if total:
            print(f"{label}: agrees with hand grades {ok}/{total}")
    print(f"Report: {out}")


def _question_text(report_path, qid):
    """Question text as the report recorded it, so judge and run see the same string."""
    text = Path(report_path).read_text(encoding="utf-8")
    m = re.search(
        r"^## " + qid + r"\s*—.*?\n\n\*\*(.+?)\*\*\n", text, re.MULTILINE | re.DOTALL
    )
    if not m:
        raise SystemExit(f"Could not find the question text for {qid}.")
    return m.group(1).strip()


if __name__ == "__main__":
    main()
