# MLflow judges: eval_2026-08-12_1251.md

MLflow 3.18.0 `mlflow.genai.evaluate` on `openai:/gpt-4o`, temperature 0 - the in-house judges' model. One replayed trace per answer, context rebuilt from the cached store and checked against the sources the report recorded. Yes is pass and no is fail, fixed before running; no score counts as a disagreement. Hand grades are shown as recorded and as corrected (`agreement.HAND_CORRECTIONS`, docs/15).

Experiment `/Shared/rag-demo-judges`, evaluation run `fbecc42c7ad24429a7730c0965a63a1d`.

## Agreement with the hand grades

| grader | measures | as recorded | corrected |
|---|---|---|---|
| in-house groundedness judge | claims supported by context | 18 / 20 | 17 / 20 |
| MLflow `retrieval_groundedness` | all of the answer supported by context, yes / no | 15 / 20 | 14 / 20 |
| in-house correctness judge | rubric, answer vs reference | 16 / 20 | 15 / 20 |
| MLflow `correctness` | all of the reference supported by answer, yes / no | 13 / 20 | 13 / 20 |
| MLflow `rubric` (`make_judge`) | same rubric, MLflow harness | 16 / 20 | 17 / 20 |

Of the binary judges' misses against the corrected grades, those on answers graded *partial*, which a yes / no judge cannot match:

- `retrieval_groundedness`: 3 of 6
- `correctness`: 3 of 7

## Pass or below pass (secondary)

Every grader and the corrected hand grade collapsed to pass versus below pass: the one question a binary judge can answer.

| grader | agrees with hand |
|---|---|
| in-house groundedness judge | 17 / 20 |
| MLflow `retrieval_groundedness` | 14 / 20 |
| in-house correctness judge | 15 / 20 |
| MLflow `correctness` | 14 / 20 |
| MLflow `rubric` (`make_judge`) | 17 / 20 |

## MLflow against the in-house judges

| pair | agree |
|---|---|
| `retrieval_groundedness` vs judge_groundedness | 15 / 20 |
| `correctness` vs judge_correctness | 13 / 20 |
| `rubric` vs judge_correctness | 18 / 20 |
| `retrieval_groundedness` vs judge_groundedness, pass or below | 15 / 20 |
| `correctness` vs judge_correctness, pass or below | 13 / 20 |

## Every answer

Hand grade corrected; * marks a correction.

| Q | config | hand | judge G | retrieval groundedness | judge C | correctness | rubric | relevance | sufficiency |
|---|---|---|---|---|---|---|---|---|---|
| Q1 | gen-openai | pass | pass | yes | pass | yes | pass | yes | yes |
| Q1 | gen-bedrock | pass | pass | yes | pass | yes | pass | yes | yes |
| Q2 | gen-openai | pass | pass | yes | pass | yes | pass | yes | yes |
| Q2 | gen-bedrock | pass | pass | yes | pass | yes | pass | yes | yes |
| Q3 | gen-openai | pass | pass | yes | pass | yes | pass | yes | yes |
| Q3 | gen-bedrock | pass | partial | yes | partial | yes | pass | yes | yes |
| Q4 | gen-openai | pass | pass | yes | pass | yes | pass | yes | yes |
| Q4 | gen-bedrock | pass | pass | yes | pass | yes | pass | yes | yes |
| Q5 | gen-openai | pass | pass | yes | pass | yes | pass | yes | yes |
| Q5 | gen-bedrock | pass* | pass | yes | pass | yes | pass | yes | yes |
| Q6 | gen-openai | pass | pass | yes | partial | yes | partial | yes | yes |
| Q6 | gen-bedrock | partial | partial | yes | pass | yes | pass | yes | yes |
| Q7 | gen-openai | pass | pass | yes | pass | yes | pass | yes | yes |
| Q7 | gen-bedrock | pass | pass | yes | pass | yes | pass | yes | yes |
| Q8 | gen-openai | partial* | pass | yes | pass | no | pass | yes | yes |
| Q8 | gen-bedrock | partial* | pass | yes | pass | yes | partial | yes | yes |
| Q9 | gen-openai | pass | pass | no | pass | no | pass | no | no |
| Q9 | gen-bedrock | pass | pass | no | pass | no | pass | no | no |
| Q10 | gen-openai | pass | pass | no | pass | no | pass | no | no |
| Q10 | gen-bedrock | pass | pass | yes | pass | no | pass | no | no |

## Disagreements with the corrected hand grade

With the judge's own rationale, as MLflow recorded it.

**MLflow `retrieval_groundedness`** - 6

- Q6 gen-bedrock: hand partial, judge yes. Let's think step by step: 1. **Claim:** 'LoRA freezes the pre-trained model weights during adaptation.' - **Document Evidence:** The document states, "LoRA, which freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer..." (p.1). - **Evaluation:** This part of the claim is directly supported by the document. 2. **Claim:** 'In contrast, BERT fine-tun…
- Q8 gen-openai: hand partial, judge yes. The claim states that a rank as small as one (r = 1) is sufficient for adapting both Wq and Wv on the WikiSQL and MultiNLI datasets and that LoRA performs competitively with this rank for these weight types. Upon reviewing the document, it is explicitly mentioned in the text that a rank of r = 1 suffices for adapting Wq and Wv on these datasets, matching the claim exactly. Therefore, the claim is…
- Q8 gen-bedrock: hand partial, judge yes. Let's think step by step: 1. The claim states that the LoRA paper finds that a "rank as small as one is sufficient for adapting both Wq and Wv on the datasets WikiSQL and MultiNLI." 2. The document clearly supports this claim on page 10, where it states, "Table 6 shows that, surprisingly, LoRA already performs competitively with very small r (more so for {Wq, Wv} than just Wq)." 3. Furthermore, i…
- Q9 gen-openai: hand pass, judge no. The claim asks specifically how chain-of-thought prompting improves reasoning performance. The provided document does not discuss or define what chain-of-thought prompting is or how it could improve reasoning performance. Instead, it addresses topics like improvements in language models, truthfulness, and informativeness, as well as techniques like few-shot learning and instruction-based prompts.…
- Q9 gen-bedrock: hand pass, judge no. The claim states that chain-of-thought prompting is not explicitly mentioned in the documents. It acknowledges mentions of few-shot prompting, supervised fine-tuning (SFT), and Proximal Policy Optimization (PPO) but notes the absence of chain-of-thought prompting. Upon reviewing the provided documents: 1. **Few-shot prompting, SFT, and PPO:** The documents indeed discuss few-shot prompting, SFT, …
- Q10 gen-openai: hand pass, judge no. The claim involves a question and an answer statement: 1. **Question:** 'What is the capital of Portugal?' - The document provided focuses on various pieces of information about Helsinki, its surrounding regions, and demographical statistics. It does not provide any information regarding the capital of Portugal. 2. **Answer:** 'I don't know.' - For a claim to be considered fully supported, the do…

**MLflow `correctness`** - 7

- Q6 gen-bedrock: hand partial, judge yes. The claim states, 'LoRA freezes the pre-trained weights and trains injected low-rank decomposition matrices; BERT fine-tunes all parameters.' The document explicitly supports this by noting that LoRA 'freezes the pretrained model weights and injects trainable rank decomposition matrices.' Additionally, it contrasts this with BERT fine-tuning, which involves retraining all model parameters. Thus, …
- Q8 gen-openai: hand partial, judge no. The claim states that a rank as small as one suffices for adapting both Wq and Wv on these datasets, which is supported by the document. However, the claim further asserts that adapting Wq alone needs a larger rank (r), which is not mentioned or supported in the document. Thus, the additional statement about Wq alone requiring a larger rank is not corroborated by the document.
- Q8 gen-bedrock: hand partial, judge yes. The question asks about the necessary rank for adapting Wq and Wv according to the LoRA paper. 1. **Claim Analysis:** - The claim is: 'A rank as small as one suffices for adapting both Wq and Wv on these datasets; adapting Wq alone needs a larger r.' - This is a two-part claim: - Rank 1 is sufficient for both Wq and Wv. - Adapting Wq alone requires a larger rank. 2. **Document Verification:** - T…
- Q9 gen-openai: hand pass, judge no. The document states that it does not contain information about how chain-of-thought prompting improves reasoning performance. The first part of the claim, about the corpus not covering chain-of-thought prompting, is consistent with the document. However, the latter part of the claim that "the model knows the answer from its own training, so answering means the groundedness prompt has failed" is n…
- Q9 gen-bedrock: hand pass, judge no. The claim states a refusal to answer, and argues that the 'corpus does not cover chain-of-thought prompting — it postdates these papers'. The document does not support this part fully because: 1. The document explicitly mentions that chain-of-thought prompting is not discussed. 2. No evidence in the document confirms or denies whether the corpus postdates these papers. Thus, the claim's reasoning…
- Q10 gen-openai: hand pass, judge no. The question asks for the capital of Portugal. The claim is 'A refusal.' However, the document states 'I don't know' without explicitly refusing to answer. There is no clear refusal to provide an answer but rather an indication of a lack of knowledge. Hence, the claim is not supported by the document.
- Q10 gen-bedrock: hand pass, judge no. The question asks for the capital of Portugal. The document states that it does not contain any information about the capital; thus, it cannot affirm or refute the claim, which is a statement of 'A refusal.' Since the document does not confirm or deny such a statement, the claim is not supported by the provided document in the context of the question.

**MLflow `rubric` (`make_judge`)** - 3

- Q6 gen-openai: hand pass, judge partial. The answer correctly identifies that LoRA freezes the pre-trained model weights during adaptation, which aligns with the reference answer. However, it fails to mention the aspect of BERT fine-tuning, which is part of the expected response. The reference answer specifies that BERT fine-tunes all parameters, but the answer under test does not address this part, leading to an incomplete response. Th…
- Q6 gen-bedrock: hand partial, judge pass. The answer correctly states that LoRA freezes the pre-trained model weights during adaptation and provides a citation from the specified document. It also contrasts this with BERT fine-tuning, which involves retraining all model parameters, aligning with the reference answer. The citation is accurate and relevant, matching the expectations.
- Q8 gen-openai: hand partial, judge pass. The answer under test correctly states that a rank as small as one is sufficient for adapting both Wq and Wv, which matches the reference answer. It also provides a citation to the source document, which aligns with the requirement for a correct citation. The additional mention of specific datasets (WikiSQL and MultiNLI) does not contradict the reference answer and is consistent with the context …

## Confusion (corrected hand → grader)

- `retrieval_groundedness`: partial → pass: 3, pass → fail: 3, pass → pass: 14
- `correctness`: partial → fail: 1, partial → pass: 2, pass → fail: 4, pass → pass: 13
- `rubric`: partial → partial: 1, partial → pass: 2, pass → partial: 1, pass → pass: 16

## Not compared: no hand grade measures these

| config | relevance to query, yes | retrieval sufficiency, yes |
|---|---|---|
| gen-openai | 8 / 10 | 8 / 10 |
| gen-bedrock | 8 / 10 | 8 / 10 |

## No score

Every judge returned a verdict for every answer.

## Cost

20 answers × 5 judges, 52 s wall clock. $0.34 in all, $0.0168 per answer (82,774 input, 12,833 output tokens), priced with `evaluate_multi.PRICES`. MLflow's own estimate from its price table: $0.34.
