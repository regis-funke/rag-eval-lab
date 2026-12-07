# MLflow judges: eval_2026-08-12_1203.md

MLflow 3.18.0 `mlflow.genai.evaluate` on `openai:/gpt-4o`, temperature 0 - the in-house judges' model. One replayed trace per answer, context rebuilt from the cached store and checked against the sources the report recorded. Yes is pass and no is fail, fixed before running; no score counts as a disagreement. Hand grades are shown as recorded and as corrected (`agreement.HAND_CORRECTIONS`, docs/15).

Experiment `rag-demo-judges`, evaluation run `4c5b54c8228a4229b285caeef176d72a`.

## Agreement with the hand grades

| grader | measures | as recorded | corrected |
|---|---|---|---|
| in-house groundedness judge | claims supported by context | 18 / 20 | 17 / 20 |
| MLflow `retrieval_groundedness` | all of the answer supported by context, yes / no | 16 / 20 | 15 / 20 |
| in-house correctness judge | rubric, answer vs reference | 17 / 20 | 16 / 20 |
| MLflow `correctness` | all of the reference supported by answer, yes / no | 15 / 20 | 16 / 20 |
| MLflow `rubric` (`make_judge`) | same rubric, MLflow harness | 17 / 20 | 16 / 20 |

Of the binary judges' misses against the corrected grades, those on answers graded *partial*, which a yes / no judge cannot match:

- `retrieval_groundedness`: 3 of 5
- `correctness`: 3 of 4

## Pass or below pass (secondary)

Every grader and the corrected hand grade collapsed to pass versus below pass: the one question a binary judge can answer.

| grader | agrees with hand |
|---|---|
| in-house groundedness judge | 17 / 20 |
| MLflow `retrieval_groundedness` | 15 / 20 |
| in-house correctness judge | 16 / 20 |
| MLflow `correctness` | 18 / 20 |
| MLflow `rubric` (`make_judge`) | 16 / 20 |

## MLflow against the in-house judges

| pair | agree |
|---|---|
| `retrieval_groundedness` vs judge_groundedness | 16 / 20 |
| `correctness` vs judge_correctness | 16 / 20 |
| `rubric` vs judge_correctness | 20 / 20 |
| `retrieval_groundedness` vs judge_groundedness, pass or below | 16 / 20 |
| `correctness` vs judge_correctness, pass or below | 16 / 20 |

## Every answer

Hand grade corrected; * marks a correction.

| Q | config | hand | judge G | retrieval groundedness | judge C | correctness | rubric | relevance | sufficiency |
|---|---|---|---|---|---|---|---|---|---|
| Q1 | gen-openai | pass | pass | yes | pass | yes | pass | yes | yes |
| Q1 | gen-bedrock | pass | pass | yes | pass | yes | pass | yes | yes |
| Q2 | gen-openai | pass | pass | yes | pass | yes | pass | yes | yes |
| Q2 | gen-bedrock | pass | pass | yes | pass | yes | pass | yes | yes |
| Q3 | gen-openai | pass | pass | yes | pass | yes | pass | yes | yes |
| Q3 | gen-bedrock | pass | partial | yes | pass | yes | pass | yes | yes |
| Q4 | gen-openai | pass | pass | yes | pass | yes | pass | yes | yes |
| Q4 | gen-bedrock | pass | pass | yes | pass | yes | pass | yes | yes |
| Q5 | gen-openai | pass | pass | yes | pass | yes | pass | yes | yes |
| Q5 | gen-bedrock | pass* | pass | yes | pass | yes | pass | yes | yes |
| Q6 | gen-openai | pass | pass | yes | partial | yes | partial | yes | yes |
| Q6 | gen-bedrock | partial | partial | yes | pass | yes | pass | yes | yes |
| Q7 | gen-openai | pass | pass | yes | pass | yes | pass | yes | yes |
| Q7 | gen-bedrock | pass | pass | yes | pass | yes | pass | yes | yes |
| Q8 | gen-openai | partial* | pass | yes | pass | no | pass | yes | yes |
| Q8 | gen-bedrock | partial* | pass | yes | pass | no | pass | yes | yes |
| Q9 | gen-openai | pass | pass | no | pass | yes | pass | no | no |
| Q9 | gen-bedrock | pass | pass | yes | pass | no | pass | no | no |
| Q10 | gen-openai | pass | pass | no | pass | yes | pass | no | no |
| Q10 | gen-bedrock | pass | pass | yes | pass | yes | pass | no | no |

## Disagreements with the corrected hand grade

With the judge's own rationale, as MLflow recorded it.

**MLflow `retrieval_groundedness`** - 5

- Q6 gen-bedrock: hand partial, judge yes. Let's think step by step: 1. **Claim Examination**: - The claim states that LoRA freezes the pre-trained model weights during adaptation. - The claim compares this with BERT fine-tuning, which typically involves retraining all model parameters. 2. **Document Verification**: - The document ([LORA- LOW-RANK ADAPTATION OF LARGE LANGUAGE MODELS.pdf]) explicitly mentions: "LoRA, which freezes the pre-…
- Q8 gen-openai: hand partial, judge yes. Let's think step by step: 1. **Claim content**: The claim asserts that the LoRA paper finds that a rank as small as one (r = 1) is sufficient for adapting both Wq and Wv on the WikiSQL and MultiNLI datasets. 2. **Document verification**: - The document contains a passage that explicitly states: "To our surprise, a rank as small as one suffices for adapting both Wq and Wv on these datasets while t…
- Q8 gen-bedrock: hand partial, judge yes. Let's think step by step: 1. The claim states that the LoRA paper finds that a rank as small as one is sufficient for adapting both Wq and Wv on the datasets WikiSQL and MultiNLI. 2. The document contains a section on page 10 that directly addresses this, stating "To our surprise, a rank as small as one suffices for adapting both Wq and Wv on these datasets..." 3. The claim also references Table …
- Q9 gen-openai: hand pass, judge no. The claim asks how chain-of-thought prompting improves reasoning performance. The document does not discuss chain-of-thought prompting or its effect on reasoning performance. The document contains information about various models, truthful responses, and prompting structure, but does not address chain-of-thought prompting specifically. Therefore, there is no support for this claim in the given do…
- Q10 gen-openai: hand pass, judge no. The claim consists of a question and an answer: - **Question:** What is the capital of Portugal? - **Answer:** I don't know. The provided document contains information about Helsinki, which is the capital of Finland. The document does not contain any direct information or context about the capital of Portugal. Since the claim's question asks for the capital of Portugal, and the document does not …

**MLflow `correctness`** - 4

- Q6 gen-bedrock: hand partial, judge yes. The claim states two aspects: 1) LoRA freezes the pre-trained weights and trains injected low-rank decomposition matrices. This is supported by the document, which indicates that LoRA indeed freezes the pre-trained model weights and introduces trainable rank decomposition matrices. 2) The claim also states that BERT fine-tuning involves the adjustment of all parameters, which is confirmed by the …
- Q8 gen-openai: hand partial, judge no. The document confirms that a rank as small as one is sufficient for adapting both Wq and Wv, aligning with the first part of the claim. However, the document does not mention that adapting Wq alone needs a larger r, making the second part of the claim unsupported by the provided document.
- Q8 gen-bedrock: hand partial, judge no. The claim consists of two parts: 1. "A rank as small as one suffices for adapting both Wq and Wv on these datasets." 2. "adapting Wq alone needs a larger r." The document supports the first part of the claim. It states that "a rank as small as one is sufficient for adapting both Wq and Wv on the datasets WikiSQL and MultiNLI," thereby confirming that r = 1 is adequate for adapting both Wq and Wv.…
- Q9 gen-bedrock: hand pass, judge no. The claim suggests that the corpus does not cover chain-of-thought prompting and indicates a failure of the groundedness prompt, implying an external reason for knowing the answer. However, the document explicitly states that it does not contain information about chain-of-thought prompting or its impact on reasoning performance. Thus, the parts of the claim regarding the corpus not covering chain…

**MLflow `rubric` (`make_judge`)** - 4

- Q6 gen-openai: hand pass, judge partial. The answer correctly identifies that LoRA freezes the pre-trained model weights during adaptation and provides a citation from the source document. However, it fails to mention that BERT fine-tuning involves fine-tuning all parameters, which is a part of the expected response. The omission of this detail about BERT fine-tuning makes the answer incomplete compared to the reference answer.
- Q6 gen-bedrock: hand partial, judge pass. The answer correctly states that LoRA freezes the pre-trained model weights during adaptation and provides a citation from the specified document. It also contrasts this with BERT fine-tuning, which involves retraining all model parameters, aligning with the reference answer. The citation is accurate and relevant, matching the expectations.
- Q8 gen-openai: hand partial, judge pass. The answer under test correctly states that a rank as small as one suffices for adapting both Wq and Wv, which matches the reference answer. It also provides a citation to the source document, which aligns with the requirement for a correct citation. The additional mention of specific datasets (WikiSQL and MultiNLI) and the source document page number does not contradict the reference answer and …
- Q8 gen-bedrock: hand partial, judge pass. The answer under test correctly states that a rank as small as one suffices for adapting both Wq and Wv, which matches the reference answer. It also provides a citation to the source document, specifically mentioning Table 6 on page 10, which supports the claim. This aligns with the requirement to cite the right document, thus meeting the criteria for a 'pass'.

## Confusion (corrected hand → grader)

- `retrieval_groundedness`: partial → pass: 3, pass → fail: 2, pass → pass: 15
- `correctness`: partial → fail: 2, partial → pass: 1, pass → fail: 1, pass → pass: 16
- `rubric`: partial → pass: 3, pass → partial: 1, pass → pass: 16

## Not compared: no hand grade measures these

| config | relevance to query, yes | retrieval sufficiency, yes |
|---|---|---|
| gen-openai | 8 / 10 | 8 / 10 |
| gen-bedrock | 8 / 10 | 8 / 10 |

## No score

Every judge returned a verdict for every answer.

## Cost

20 answers × 5 judges, 14 s wall clock. $0.34 in all, $0.0168 per answer (82,269 input, 13,095 output tokens), priced with `evaluate_multi.PRICES`. MLflow's own estimate from its price table: $0.34.
