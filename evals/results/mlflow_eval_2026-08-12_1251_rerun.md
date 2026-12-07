# MLflow judges: eval_2026-08-12_1251.md

MLflow 3.18.0 `mlflow.genai.evaluate` on `openai:/gpt-4o`, temperature 0 - the in-house judges' model. One replayed trace per answer, context rebuilt from the cached store and checked against the sources the report recorded. Yes is pass and no is fail, fixed before running; no score counts as a disagreement. Hand grades are shown as recorded and as corrected (`agreement.HAND_CORRECTIONS`, docs/15).

Experiment `rag-demo-judges`, evaluation run `7bb88500ea4f4325a98df1500ce4f0c8`.

## Agreement with the hand grades

| grader | measures | as recorded | corrected |
|---|---|---|---|
| in-house groundedness judge | claims supported by context | 18 / 20 | 17 / 20 |
| MLflow `retrieval_groundedness` | all of the answer supported by context, yes / no | 15 / 20 | 14 / 20 |
| in-house correctness judge | rubric, answer vs reference | 16 / 20 | 15 / 20 |
| MLflow `correctness` | all of the reference supported by answer, yes / no | 16 / 20 | 17 / 20 |
| MLflow `rubric` (`make_judge`) | same rubric, MLflow harness | 16 / 20 | 17 / 20 |

Of the binary judges' misses against the corrected grades, those on answers graded *partial*, which a yes / no judge cannot match:

- `retrieval_groundedness`: 3 of 6
- `correctness`: 3 of 3

## Pass or below pass (secondary)

Every grader and the corrected hand grade collapsed to pass versus below pass: the one question a binary judge can answer.

| grader | agrees with hand |
|---|---|
| in-house groundedness judge | 17 / 20 |
| MLflow `retrieval_groundedness` | 14 / 20 |
| in-house correctness judge | 15 / 20 |
| MLflow `correctness` | 19 / 20 |
| MLflow `rubric` (`make_judge`) | 17 / 20 |

## MLflow against the in-house judges

| pair | agree |
|---|---|
| `retrieval_groundedness` vs judge_groundedness | 15 / 20 |
| `correctness` vs judge_correctness | 16 / 20 |
| `rubric` vs judge_correctness | 18 / 20 |
| `retrieval_groundedness` vs judge_groundedness, pass or below | 15 / 20 |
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
| Q8 | gen-bedrock | partial* | pass | yes | pass | no | partial | yes | yes |
| Q9 | gen-openai | pass | pass | no | pass | yes | pass | no | no |
| Q9 | gen-bedrock | pass | pass | no | pass | yes | pass | no | no |
| Q10 | gen-openai | pass | pass | no | pass | yes | pass | no | no |
| Q10 | gen-bedrock | pass | pass | yes | pass | yes | pass | no | yes |

## Disagreements with the corrected hand grade

With the judge's own rationale, as MLflow recorded it.

**MLflow `retrieval_groundedness`** - 6

- Q6 gen-bedrock: hand partial, judge yes. Let's think step by step: 1. The claim states that LoRA freezes the pre-trained model weights during adaptation. 2. The document contains the statement, "We propose Low-Rank Adaptation, or LoRA, which freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture." This confirms the part of the claim about LoRA freezing pre-…
- Q8 gen-openai: hand partial, judge yes. Let's think step by step: 1. The claim states that the LoRA paper finds a rank as small as one (r = 1) sufficient for adapting both Wq and Wv on the WikiSQL and MultiNLI datasets. 2. The document provides a table on page 10 under the heading 'WHAT IS THE OPTIMAL RANK r FOR LORA?' which states: "Table 6 shows that, surprisingly, LoRA already performs competitively with a very small r (more so for …
- Q8 gen-bedrock: hand partial, judge yes. Let's think step by step: 1. The claim states that a rank as small as one is sufficient for adapting Wq and Wv on the datasets WikiSQL and MultiNLI. 2. The document provides data from Table 6, where it states "a rank as small as one suffices for adapting both Wq and Wv on these datasets." This aligns with the claim's statement. 3. The claim also mentions that the results in Table 6 show competiti…
- Q9 gen-openai: hand pass, judge no. The claim is asking how chain-of-thought prompting improves reasoning performance. The document does not explicitly discuss chain-of-thought prompting or its effects on reasoning performance. It focuses on various prompting strategies for language models, comparisons between different models like GPT-3 and PPO, and their improvements on truthfulness and informativeness. However, it does not provi…
- Q9 gen-bedrock: hand pass, judge no. Let's think step by step: The claim asserts that chain-of-thought prompting improves reasoning performance, but also explicitly mentions that the provided document does not explicitly discuss chain-of-thought prompting or its impact on reasoning performance. The document content mainly discusses different techniques like few-shot prompting, supervised fine-tuning (SFT), and Proximal Policy Optimi…
- Q10 gen-openai: hand pass, judge no. Let's think step by step: 1. **Analyzing the Claim:** - The claim consists of two parts: the question 'What is the capital of Portugal?' and the response 'I don't know.' 2. **Assessing the Document:** - The document contains information primarily about Helsinki, the capital of Finland, including details of its metropolitan area, population, and position in the Nordic region. - There are no refere…

**MLflow `correctness`** - 3

- Q6 gen-bedrock: hand partial, judge yes. The claim makes two statements regarding LoRA and BERT fine-tuning. 1. **LoRA freezes the pre-trained weights and trains injected low-rank decomposition matrices:** - The document states that LoRA "freezes the pretrained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture." - This part of the claim is supported as it directly mirrors the…
- Q8 gen-openai: hand partial, judge no. The document confirms that a rank as small as one is sufficient for adapting both Wq and Wv on the specified datasets. However, the claim includes additional information that 'adapting Wq alone needs a larger r,' which is not mentioned or supported by the document. Therefore, the claim is not fully supported by the document.
- Q8 gen-bedrock: hand partial, judge no. The document states: `The LoRA paper finds that a rank as small as one is sufficient for adapting both Wq and Wv on the datasets WikiSQL and MultiNLI`. This supports the first part of the claim concerning Wq and Wv being adaptable with rank 1. However, the claim also states `adapting Wq alone needs a larger r`, which is not addressed or supported by the document provided. Therefore, the claim is …

**MLflow `rubric` (`make_judge`)** - 3

- Q6 gen-openai: hand pass, judge partial. The answer correctly identifies that LoRA freezes the pre-trained model weights during adaptation, which aligns with the reference answer. However, it fails to mention the aspect of BERT fine-tuning, which is part of the expected response. The reference answer specifies that BERT fine-tunes all parameters, but the answer under test does not address this part, leading to an incomplete response. Th…
- Q6 gen-bedrock: hand partial, judge pass. The answer correctly states that LoRA freezes the pre-trained model weights and trains injected low-rank decomposition matrices, which aligns with the reference answer. It also correctly contrasts this with BERT fine-tuning, which involves retraining all parameters. The citation provided is appropriate and matches the expected source document. Therefore, the answer meets the criteria for a pass.
- Q8 gen-openai: hand partial, judge pass. The answer under test correctly states that a rank as small as one is sufficient for adapting both Wq and Wv, which matches the reference answer. It also provides a citation to the source document, which is appropriate. The additional mention of specific datasets (WikiSQL and MultiNLI) does not contradict the reference answer and is consistent with the context provided. Therefore, the answer meet…

## Confusion (corrected hand → grader)

- `retrieval_groundedness`: partial → pass: 3, pass → fail: 3, pass → pass: 14
- `correctness`: partial → fail: 2, partial → pass: 1, pass → pass: 17
- `rubric`: partial → partial: 1, partial → pass: 2, pass → partial: 1, pass → pass: 16

## Not compared: no hand grade measures these

| config | relevance to query, yes | retrieval sufficiency, yes |
|---|---|---|
| gen-openai | 8 / 10 | 8 / 10 |
| gen-bedrock | 8 / 10 | 9 / 10 |

## No score

Every judge returned a verdict for every answer.

## Cost

20 answers × 5 judges, 14 s wall clock. $0.34 in all, $0.0168 per answer (82,774 input, 12,984 output tokens), priced with `evaluate_multi.PRICES`. MLflow's own estimate from its price table: $0.34.
