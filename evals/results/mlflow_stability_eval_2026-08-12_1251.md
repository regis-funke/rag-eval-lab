# MLflow judges, run twice: eval_2026-08-12_1251.md

Runs `570ba1addd16456b831b0920d6c3f6cb` and `7bb88500ea4f4325a98df1500ce4f0c8`: same traces, same judges, `openai:/gpt-4o` at temperature 0.

| judge | verdicts | changed |
|---|---|---|
| `retrieval_groundedness` | 20 | 0 |
| `correctness` | 20 | 4 |
| `rubric` | 20 | 1 |
| `relevance_to_query` | 20 | 0 |
| `retrieval_sufficiency` | 20 | 1 |

| Q | config | judge | first | second |
|---|---|---|---|---|
| Q10 | gen-bedrock | `correctness` | no | yes |
| Q10 | gen-bedrock | `retrieval_sufficiency` | no | yes |
| Q10 | gen-openai | `correctness` | no | yes |
| Q9 | gen-openai | `correctness` | no | yes |
| Q8 | gen-bedrock | `correctness` | yes | no |
| Q8 | gen-bedrock | `rubric` | pass | partial |
