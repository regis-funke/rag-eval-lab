# MLflow judges, run twice: eval_2026-08-12_1203.md

Runs `16dee7320aeb460f9760f3cedc921acb` and `4c5b54c8228a4229b285caeef176d72a`: same traces, same judges, `openai:/gpt-4o` at temperature 0.

| judge | verdicts | changed |
|---|---|---|
| `retrieval_groundedness` | 20 | 2 |
| `correctness` | 20 | 3 |
| `rubric` | 20 | 0 |
| `relevance_to_query` | 20 | 0 |
| `retrieval_sufficiency` | 20 | 0 |

| Q | config | judge | first | second |
|---|---|---|---|---|
| Q10 | gen-bedrock | `correctness` | no | yes |
| Q10 | gen-openai | `correctness` | no | yes |
| Q9 | gen-bedrock | `retrieval_groundedness` | no | yes |
| Q8 | gen-bedrock | `correctness` | yes | no |
| Q5 | gen-openai | `retrieval_groundedness` | no | yes |
