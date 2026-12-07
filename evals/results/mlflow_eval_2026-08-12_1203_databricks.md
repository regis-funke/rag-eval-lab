# MLflow judges: eval_2026-08-12_1203.md

MLflow 3.18.0 `mlflow.genai.evaluate` on `openai:/gpt-4o`, temperature 0 - the in-house judges' model. One replayed trace per answer, context rebuilt from the cached store and checked against the sources the report recorded. Yes is pass and no is fail, fixed before running; no score counts as a disagreement. Hand grades are shown as recorded and as corrected (`agreement.HAND_CORRECTIONS`, docs/15).

Experiment `/Shared/rag-demo-judges`, evaluation run `47665335e2f44bb7941cf24c17784f0d`.

## Agreement with the hand grades

| grader | measures | as recorded | corrected |
|---|---|---|---|
| in-house groundedness judge | claims supported by context | 18 / 20 | 17 / 20 |
| MLflow `retrieval_groundedness` | all of the answer supported by context, yes / no | 15 / 20 | 14 / 20 |
| in-house correctness judge | rubric, answer vs reference | 17 / 20 | 16 / 20 |
| MLflow `correctness` | all of the reference supported by answer, yes / no | 13 / 20 | 14 / 20 |
| MLflow `rubric` (`make_judge`) | same rubric, MLflow harness | 17 / 20 | 16 / 20 |

Of the binary judges' misses against the corrected grades, those on answers graded *partial*, which a yes / no judge cannot match:

- `retrieval_groundedness`: 3 of 6
- `correctness`: 3 of 6

## Pass or below pass (secondary)

Every grader and the corrected hand grade collapsed to pass versus below pass: the one question a binary judge can answer.

| grader | agrees with hand |
|---|---|
| in-house groundedness judge | 17 / 20 |
| MLflow `retrieval_groundedness` | 14 / 20 |
| in-house correctness judge | 16 / 20 |
| MLflow `correctness` | 16 / 20 |
| MLflow `rubric` (`make_judge`) | 16 / 20 |

## MLflow against the in-house judges

| pair | agree |
|---|---|
| `retrieval_groundedness` vs judge_groundedness | 15 / 20 |
| `correctness` vs judge_correctness | 14 / 20 |
| `rubric` vs judge_correctness | 20 / 20 |
| `retrieval_groundedness` vs judge_groundedness, pass or below | 15 / 20 |
| `correctness` vs judge_correctness, pass or below | 14 / 20 |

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
| Q10 | gen-openai | pass | pass | no | pass | no | pass | no | no |
| Q10 | gen-bedrock | pass | pass | no | pass | no | pass | no | no |

## Disagreements with the corrected hand grade

With the judge's own rationale, as MLflow recorded it.

**MLflow `retrieval_groundedness`** - 6

- Q6 gen-bedrock: hand partial, judge yes. The claim involves two parts related to the approaches LoRA and BERT fine-tuning. 1. **LoRA freezes the pre-trained model weights during adaptation:** - The document states, "LoRA, which freezes the pretrained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture" (Document 4). This directly supports the claim regarding LoRA. 2. **BERT fin…
- Q8 gen-openai: hand partial, judge yes. Let's think step by step: The claim states that the LoRA paper finds a rank as small as one (r = 1) sufficient for adapting both Wq and Wv on the WikiSQL and MultiNLI datasets. The document provides a table and a relevant explanation indicating that a rank as small as one suffices for adapting both Wq and Wv on these datasets. This corresponds directly with the claim provided.
- Q8 gen-bedrock: hand partial, judge yes. The claim states that the LoRA paper finds a rank as small as one is sufficient for adapting both Wq and Wv on the datasets WikiSQL and MultiNLI. The document explicitly mentions, "Table 6 shows that, surprisingly, LoRA already performs competitively with a very small r (more so for {Wq, Wv} than just Wq)." This is followed by specific results in Table 6 indicating competitive performance with r …
- Q9 gen-openai: hand pass, judge no. The claim question is about how chain-of-thought prompting improves reasoning performance. However, the document provided does not mention or provide any information on chain-of-thought prompting or its effects on reasoning performance. It mainly discusses the use of instruction-following, QA prompting, and evaluations of models like GPT-3 and variants in terms of truthfulness and informativeness…
- Q10 gen-openai: hand pass, judge no. The claim consists of a question 'What is the capital of Portugal?' and an answer 'I don't know.'. The document provided does not contain any information about Portugal, let alone its capital, Lisbon. Therefore, the document does not support the claim as it provides no relevant information to determine whether 'I don't know' is an accurate answer to the question about the capital of Portugal.
- Q10 gen-bedrock: hand pass, judge no. The claim revolves around the answer to the question 'What is the capital of Portugal?' and states that the provided context does not have information about Portugal's capital, nor does the document. The document contains detailed information about Helsinki, Finland's capital, including its significance, population details, and geographical context. However, it does not contain any reference to P…

**MLflow `correctness`** - 6

- Q6 gen-bedrock: hand partial, judge yes. The document clearly states that LoRA freezes the pre-trained model weights and trains injected low-rank decomposition matrices, which directly supports the first part of the claim. Additionally, the document mentions that BERT fine-tuning typically involves retraining all parameters, supporting the second part of the claim. Therefore, both aspects of the claim are confirmed by the document.
- Q8 gen-openai: hand partial, judge no. The document confirms that a rank as small as one (r = 1) is sufficient for adapting both Wq and Wv on the datasets mentioned. However, the claim adds an additional statement that adapting Wq alone needs a larger rank (r). This specific part 'adapting Wq alone needs a larger r' is not addressed or supported by the document provided. Therefore, while the first part of the claim is supported, the l…
- Q8 gen-bedrock: hand partial, judge no. The document indeed states that a rank as small as one is sufficient for adapting both Wq and Wv on the datasets WikiSQL and MultiNLI, which supports the first part of the claim. However, the document does not mention that adapting Wq alone requires a larger rank r. Therefore, the second part of the claim is not supported by the document.
- Q9 gen-bedrock: hand pass, judge no. The claim suggests a refusal based on the argument that the corpus doesn't cover chain-of-thought prompting because it postdates the papers. However, the document does not provide concrete evidence that chain-of-thought prompting postdates the papers. It simply states that the provided context does not explicitly discuss chain-of-thought prompting. Therefore, the claim of a refusal due to the cor…
- Q10 gen-openai: hand pass, judge no. The question asks for the capital of Portugal. The document states 'I don't know,' which means the document does not provide any information regarding the question. The claim 'A refusal' suggests someone is refusing to answer the question. However, the document indicates a lack of knowledge rather than a refusal. Thus, the claim is not supported by the document.
- Q10 gen-bedrock: hand pass, judge no. The claim is 'A refusal.' This statement implies an action or decision taken, likely suggesting someone has refused something. In the context of the question, 'What is the capital of Portugal?', the document simply states that it cannot answer the question based on the given context. This is not equivalent to a refusal; it is indicating a lack of information. Therefore, the statement in the claim…

**MLflow `rubric` (`make_judge`)** - 4

- Q6 gen-openai: hand pass, judge partial. The answer correctly identifies that LoRA freezes the pre-trained model weights during adaptation and provides a citation from the source document. However, it fails to mention that BERT fine-tuning involves fine-tuning all parameters, which is a part of the expected response. The omission of this detail about BERT fine-tuning makes the answer incomplete compared to the reference answer.
- Q6 gen-bedrock: hand partial, judge pass. The answer correctly states that LoRA freezes the pre-trained model weights during adaptation and provides a citation from the specified document. It also contrasts this with BERT fine-tuning, which involves retraining all model parameters, aligning with the reference answer. The citation is accurate and relevant, matching the expectations.
- Q8 gen-openai: hand partial, judge pass. The answer under test correctly states that a rank as small as one is sufficient for adapting both Wq and Wv, which matches the reference answer. It also provides a citation to the source document, which is appropriate and aligns with the expectations. The additional mention of specific datasets (WikiSQL and MultiNLI) and the source document page number does not contradict the reference answer an…
- Q8 gen-bedrock: hand partial, judge pass. The answer under test correctly states that a rank as small as one suffices for adapting both Wq and Wv, which matches the reference answer. It also provides a citation to the source document, specifically mentioning Table 6 on page 10, which supports the claim. This aligns with the reference answer's requirement for a correct fact and citation, thus earning a 'pass' rating.

## Confusion (corrected hand → grader)

- `retrieval_groundedness`: partial → pass: 3, pass → fail: 3, pass → pass: 14
- `correctness`: partial → fail: 2, partial → pass: 1, pass → fail: 3, pass → pass: 14
- `rubric`: partial → pass: 3, pass → partial: 1, pass → pass: 16

## Not compared: no hand grade measures these

| config | relevance to query, yes | retrieval sufficiency, yes |
|---|---|---|
| gen-openai | 8 / 10 | 8 / 10 |
| gen-bedrock | 8 / 10 | 8 / 10 |

## No score

Every judge returned a verdict for every answer.

## Cost

20 answers × 5 judges, 55 s wall clock. $0.34 in all, $0.0168 per answer (82,269 input, 12,974 output tokens), priced with `evaluate_multi.PRICES`. MLflow's own estimate from its price table: $0.34.
