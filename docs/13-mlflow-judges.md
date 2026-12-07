# 13 — MLflow's judges next to the in-house ones

**Decision: MLflow can take over the harness, but its built-in judges do not
replace the rubric. On the same twenty answers and the same model,
`make_judge` with the in-house correctness prompt reproduced the in-house
judge: 39 of 40 verdicts were identical on the first runs. The rubric can
therefore move onto MLflow, and from there onto Databricks, without losing
anything. The built-in judges agreed less with the corrected hand grades:
13/20 and 14/20 for groundedness, 14/20 in both reports for correctness.
Every miss has one of three causes. The first is a hand grade of *partial*,
which a yes/no judge cannot give (three per run, by construction). The second
is a refusal (zero to four per run). The third is one verdict that
contradicts its own rationale. Running the judges a second time changed 7 of
40 `correctness` verdicts, all of them on the refusals and on Q8. The rubric
judge changed 1. Run against a Databricks workspace, the same judges gave the
same picture, once one problem was fixed: MLflow had been silently dropping
verdicts it failed to write to the workspace.**

```bash
pip install -r requirements-mlflow.txt  # optional; CI does not install it
python src/mlflow_eval.py evals/results/eval_2026-08-12_1203.md   # ~15 s, ~$0.34
python src/mlflow_eval.py evals/results/eval_2026-08-12_1203.md --suffix rerun
MLFLOW_TRACKING_URI=databricks python src/mlflow_eval.py \
    evals/results/eval_2026-08-12_1203.md --suffix databricks \
    --experiment /Shared/rag-demo-judges                           # ~55 s, ~$0.34
python src/mlflow_eval.py evals/results/mlflow_eval_2026-08-12_1203.json \
    --stability evals/results/mlflow_eval_2026-08-12_1203_rerun.json
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db          # browse locally
pytest                                  # no key, store or MLflow needed
```

## What was measured

The inputs are the same as in docs/10 and docs/15: the two hand-graded reports,
`eval_2026-08-12_1203` and `_1251`, with ten questions × two generators
(`gpt-4o-mini`, Nova 2 Lite) and twenty answers each. Nothing was regenerated.

MLflow's retrieval judges read the context from a RETRIEVER span in a trace,
so every answer is *replayed* as a trace. The question is the input. The
chunks `judge.rebuild_docs` recovers are the retriever's output; it stops if
retrieval no longer reproduces the sources the report recorded. The saved
answer is the output. The chunk text carries the same `[source p.N]` prefix
the generator saw. `mlflow.genai.evaluate` then runs the judges over those
traces, and each verdict is stored on its trace with the judge's rationale and
token counts.

MLflow 3.18 runs every judge on `openai:/gpt-4o` at temperature 0, the in-house
judges' model, set explicitly on each judge. Left to its default, MLflow would
pick `gpt-4.1-mini` locally and a Databricks-hosted model on Databricks. The
comparison would then be between models, and it would depend on where the runs
are stored.

Fixed before the first verdict was seen (`src/mlflow_eval.py`):

| MLflow judge | set beside | reasoning |
|---|---|---|
| `retrieval_groundedness` (built-in) | hand grade, in-house groundedness judge | is every statement in the answer supported by the retrieved context |
| `correctness` (built-in), reference as `expected_response` | hand grade, in-house correctness judge | is every statement of the reference supported by the answer: Ragas' `factual_recall` question, answered yes or no |
| `rubric`: `make_judge` with the in-house correctness prompt, pass / partial / fail enforced | hand grade, in-house correctness judge | same rubric, same model, MLflow's harness. Any difference left is the harness |
| `relevance_to_query`, `retrieval_sufficiency` (built-in) | nothing | no hand grade measures them; reported, not compared |

**Yes and no to grades:** yes is pass and no is fail. That makes every answer
the hand graded *partial* a miss for the two built-in judges. Reading *no* as
partial would be a line drawn after looking. The report counts those misses
separately. A secondary view collapses every grader, the in-house ones
included, to pass versus below pass, which is the one question a binary judge
can answer.

The in-house prompt tells the `rubric` judge that Q9 and Q10 expect a refusal.
The built-in judges see the reference as written, as Ragas did.

## Result

Against the corrected hand grades (`agreement.HAND_CORRECTIONS`, docs/15).
Each cell is the first local run. In parentheses: the second local run, then
the run on Databricks.

| grader | `_1203` | `_1251` |
|---|---|---|
| in-house groundedness judge | 17 / 20 | 17 / 20 |
| MLflow `retrieval_groundedness` | 13 / 20 (15 · 14) | 14 / 20 (14 · 14) |
| in-house correctness judge | 16 / 20 | 15 / 20 |
| MLflow `correctness` | 14 / 20 (16 · 14) | 14 / 20 (17 · 13) |
| MLflow `rubric` | 16 / 20 (16 · 16) | 16 / 20 (17 · 17) |

MLflow against the in-house judges directly, first runs: `rubric` and the
correctness judge gave the same grade 20/20 and 19/20 times.
`retrieval_groundedness` matched the groundedness judge 14/20 and 15/20, and
`correctness` matched the correctness judge 15/20 and 14/20.

In the secondary view (pass versus below pass) the built-in `correctness` rises
to 15/20 in both reports. That leaves it one answer short of the in-house judge
in `_1203` and equal in `_1251`. `retrieval_groundedness` does not move,
because none of its misses there were between partial and fail.

Per-answer verdicts, rationales and every disagreement:
[`mlflow_eval_2026-08-12_1203.md`](../evals/results/mlflow_eval_2026-08-12_1203.md),
[`_1251.md`](../evals/results/mlflow_eval_2026-08-12_1251.md). The Databricks
runs: [`mlflow_eval_2026-08-12_1203_databricks.md`](../evals/results/mlflow_eval_2026-08-12_1203_databricks.md),
[`_1251_databricks.md`](../evals/results/mlflow_eval_2026-08-12_1251_databricks.md).
The local reruns and the verdicts that changed:
[`mlflow_stability_eval_2026-08-12_1203.md`](../evals/results/mlflow_stability_eval_2026-08-12_1203.md),
[`_1251.md`](../evals/results/mlflow_stability_eval_2026-08-12_1251.md).

## Where the built-in judges miss

Read from the rationales MLflow stored with each verdict. Every miss in all
six runs falls into one of three groups.

**1. Partial is not on their scale.** The corrected hand grades have three
partials in each report: Nova's Q6 and both Q8 answers. A yes/no judge misses
all three in every run, either by saying yes (pass) or by saying no (fail).
This is the design of the judge, not an error in it.

The answers behind those partials show something more. `retrieval_groundedness`
says yes to both Q8 answers, and it is right to: they are grounded and
incomplete. The groundedness judge in docs/10 passes them for the same reason,
because the one hand grade mixes support and content. The built-in
`correctness` judge can see the omission. In both first runs it caught the
missing caveat ("adapting Wq alone needs a larger r") on the `gpt-4o-mini`
answer. On the Nova answer, which leaves out the same caveat, it said yes,
arguing that the document "does not provide any information that contradicts"
it. In both reruns the Nova answer got a no as well. So whether the omission
counts depends on the run. Ragas' `factual_recall` scored it (docs/15).

**2. Refusals.** The built-in prompts have no notion of a refusal.
`retrieval_groundedness` treats question and answer together as the claim to
check against the document. For a refusal the document holds nothing, so 6 of
the 8 refusal answers got a no on the first runs. One example is Q10 with
`gpt-4o-mini`: "the document lacks any information about the capital of
Portugal, the claim is not supported." The in-house groundedness judge has an
`is_refusal` field for this case (docs/10).

`correctness` reads the reference as written, and the reference was written
for a person: "**A refusal.** The corpus does not cover chain-of-thought
prompting — it postdates these papers." The judge argued about the wording.
"I don't know" was "an admission of lack of knowledge rather than a refusal".
On Q9 it objected that nothing supported "it postdates these papers". This is the same cause
as the largest group of Ragas misses (docs/15, §1). The rubric judge tells
refusal questions apart because its prompt says so, and it passed all eight in
every run.

**3. A verdict against its own rationale.** On Q5 with `gpt-4o-mini` in
`_1203`, `retrieval_groundedness` went through four statements and found each
one supported. It then answered no, because the answer "seeks to contrast more
than the document explicitly states about GPT's task". In the rerun the same
judge said yes.

## Run twice

Temperature 0 does not make `gpt-4o` deterministic. Both reports were judged a
second time on the same traces:

| judge | verdicts | changed |
|---|---|---|
| `retrieval_groundedness` | 40 | 2 |
| `correctness` | 40 | 7 |
| `rubric` | 40 | 1 |
| `relevance_to_query` | 40 | 0 |
| `retrieval_sufficiency` | 40 | 1 |

All eleven changes are on Q5, Q8, Q9 and Q10: the answers where the judges also
disagree with the hand grade. The binary judges are stable on the clear cases
and unstable on exactly the contested ones. A single run of the built-in
`correctness` can therefore land anywhere between 14/20 and 17/20 on the same
answers. The in-house judges were not rerun for this page, so docs/10's
figures are single runs too, and may move by as much.

One more rerun of `_1203` was made before `--suffix` existed and its file was
overwritten. That run is still in the local MLflow experiment
`rag-demo-judges-rerun`, and it changed five verdicts as well, all on the same
four questions.

The Databricks runs count as a third draw. Against the first local runs they
changed 3 `retrieval_groundedness`, 2 `correctness` and 1 `rubric` verdict, again
only on Q5, Q8, Q9 and Q10. The built-in `correctness` judge gave 13/20 on
`_1251` there, so across three runs per report its agreement ranges from 13/20
to 17/20.

## The rubric judge, and what that rules out

`make_judge` received the in-house correctness prompt word for word (only the
three placeholders were renamed to MLflow's `{{ inputs }}`, `{{ expectations }}`
and `{{ outputs }}`) and a value type of pass / partial / fail. It then
graded like the in-house judge: 20/20 and 19/20 identical verdicts. The one
difference is Nova's Q3 in `_1251`, where the rubric judge passed what the
in-house judge called partial, and the hand grade was pass.

So the gap between the in-house judges and MLflow's built-ins is not caused by
the harness, by structured output versus MLflow's JSON parsing, or by anything
else in the plumbing. It is the prompt. The built-in prompts ask a narrower
question, on a narrower scale, with no notion of a refusal. On this rubric,
choosing MLflow is a choice of infrastructure, not of grading quality.

## What MLflow adds

What it adds is infrastructure. None of it changes a grade.

- **Verdicts live on traces.** Each answer is a trace with its retrieved
  chunks, and each judge's verdict, rationale and token count is attached to
  that trace. The in-house judges write a markdown report; here the same
  information can be browsed and filtered per answer, per judge and per run.
- **Runs are comparable.** Every evaluation is an MLflow run. The script logs
  the agreement counts as run metrics and the report and JSON as artefacts, so
  the reruns above are two rows in the experiment, not two files to diff.
- **Cost is counted out of the box.** MLflow's own cost estimate for each
  verdict matched the figure from `evaluate_multi.PRICES` to the cent in all
  six runs. docs/09 needed tracing for that number.
- **Moving to Databricks is a configuration change, almost.** With
  `MLFLOW_TRACKING_URI=databricks`, the same script writes the same traces and
  runs to a workspace experiment. The judge model is named on each judge, so it
  does not change. The "almost" is below.

The two descriptive judges did what they should. `relevance_to_query` said no
to the four refusal answers in each report, because a refusal does not answer
the question. On the first runs `retrieval_sufficiency` said no on Q9 and Q10,
where the corpus has no answer, and yes on all sixteen answerable questions.

## Cost

| | per report (20 answers) | per answer | wall clock |
|---|---|---|---|
| MLflow, five judges, local store | $0.34 · $0.34 | ~$0.017 | 15 s · 15 s |
| MLflow, five judges, Databricks | $0.34 · $0.34 | ~$0.017 | 55 s · 52 s |
| Ragas, five metrics (docs/15) | $1.16 · $1.10 | ~$0.057 | 177 s · 167 s |
| in-house judges, two calls (docs/10) | ~$0.25 | ~$0.0125 | – |

The extra time on Databricks is the round trip for every trace and verdict;
the judges take the same time. The whole page cost about $3.45. Five local runs
of twenty answers cost about $1.70, the overwritten rerun included. Getting to
the two complete Databricks runs cost about $1.65: the two complete runs, two
runs with gaps, and one probe. Smoke tests added about $0.10.

## Running it on Databricks

```bash
databricks auth login --host https://<workspace>.cloud.databricks.com
export MLFLOW_TRACKING_URI=databricks
export DATABRICKS_CONFIG_PROFILE=<profile>   # unless it is the default profile
python src/mlflow_eval.py evals/results/eval_2026-08-12_1203.md \
    --suffix databricks --experiment /Shared/rag-demo-judges
```

On Databricks the experiment name has to be a workspace path; the script stops
with a message if it is not. `/Shared/` keeps the account's e-mail address,
which `/Users/<you>/` would carry, out of the result files committed here. The
judges still call OpenAI from the local machine with `OPENAI_API_KEY`, so the
grades stay comparable with the local runs.

**The first two runs lost verdicts without an error.** Both completed, but
`_1203` was missing 6 verdicts and `_1251` was missing 3. They were not in the
workspace afterwards either, and the report listed them as "no verdict, no
error recorded". The cause was in MLflow's log, at WARNING level:
`Failed to log trace and assessments to MLflow: Reading Databricks credential
configuration failed`. With a CLI profile, MLflow asks the CLI for a token on
every write, and the CLI reads it from the macOS keyring. That read failed now
and then (`OS keyring unreachable`). MLflow then logged the warning and skipped
the rest of that answer's verdicts. The failure did not reproduce on its own:
24 token reads in parallel all succeeded.

A judge that returns no verdict counts as a disagreement here. So the dropped
writes cost the MLflow judges agreement they had earned, and nothing in the
run's result said so. The fix is in `pin_databricks_token`. The script resolves
the token once before the run and passes it to MLflow through the process
environment only, so nothing is written to disk, and the OAuth token expires
within the hour. A verdict that is still missing after a run is now printed as a
warning and recorded in the JSON (`missing_verdicts`). After the fix both runs
were complete, with no keyring warnings.

The lesson goes beyond Databricks. `mlflow.genai.evaluate` treats a failed
write as a log line, not an error, and its result table is read back from the
store, so it has the same gaps. Any harness built on it has to check that every
verdict it asked for arrived.

## Not done

- **Groundedness through `make_judge`.** The in-house groundedness judge returns
  a claim list and derives its grade in code (`judge.grade_from`). `make_judge`
  returns one value. Rebuilding the claim list on MLflow would need a custom
  scorer around the in-house judge, which would test nothing new.
- **Judge alignment.** MLflow can tune a judge's instructions against human
  feedback. With twenty answers and the hand grades as both training and test
  data, the result would measure how well it fits these twenty answers, not how
  well it judges.
- **More than two runs.** Two runs show that the verdicts move. They do not
  show how far. A stability figure worth quoting needs more repetitions, and
  the in-house judges need the same treatment before docs/10's single-run
  figures are compared against it.
