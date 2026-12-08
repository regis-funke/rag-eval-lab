# Hybrid retrieval 2026-12-08_1204

k=4 · candidates 20 per retriever · RRF k=60 · rerank top 20 with `BAAI/bge-reranker-base` on CPU · BM25 index 0.12s · reranker load 2.3s

Latency is the median of three calls per question and includes the network call that embeds the question.

## Q1-Q8 (eval set)

| mode | evidence pages in top k | answering chunks in top k | evidence pieces found | all documents in top k | answering chunks in candidate pool | answering chunk at rank 1 | MRR | median latency |
|---|---|---|---|---|---|---|---|---|
| vector | 7/8 | 7/8 | 9/10 | 7/8 | 7/8 | 5/8 | 0.74 | 229 ms |
| hybrid | 7/8 | 7/8 | 9/10 | 7/8 | 8/8 | 5/8 | 0.76 | 226 ms |
| hybrid-rerank | 6/8 | 4/8 | 6/10 | 7/8 | 8/8 | 5/8 | 0.69 | 1928 ms |
| vector-rerank | 6/8 | 4/8 | 6/10 | 7/8 | 7/8 | 5/8 | 0.69 | 2106 ms |

## two-document questions (Q6, X1-X5)

| mode | evidence pages in top k | answering chunks in top k | evidence pieces found | all documents in top k | answering chunks in candidate pool | answering chunk at rank 1 | MRR | median latency |
|---|---|---|---|---|---|---|---|---|
| vector | 2/6 | 2/6 | 6/12 | 2/6 | 2/6 | 2/6 | 0.46 | 222 ms |
| hybrid | 2/6 | 2/6 | 7/12 | 3/6 | 5/6 | 1/6 | 0.46 | 224 ms |
| hybrid-rerank | 2/6 | 2/6 | 8/12 | 4/6 | 4/6 | 6/6 | 1.00 | 1835 ms |
| vector-rerank | 2/6 | 2/6 | 6/12 | 3/6 | 2/6 | 4/6 | 0.67 | 2114 ms |

## Per question

### Q1

**What is the maximum path length in a self-attention layer?**

Evidence: attention pdf p.6

| mode | answering chunks | first rank | in pool | top k (pdf page@offset) |
|---|---|---|---|---|
| vector | 1/1 | 1 | yes | attention 6@2703, attention 7@0, attention 6@0, attention 6@1800 |
| hybrid | 1/1 | 1 | yes | attention 6@2703, attention 6@0, attention 7@0, attention 6@1800 |
| hybrid-rerank | 1/1 | 1 | yes | attention 6@0, attention 6@1800, attention 4@855, attention 6@2703 |
| vector-rerank | 1/1 | 1 | yes | attention 6@0, attention 6@1800, attention 4@855, attention 6@2703 |

### Q2

**Why are the dot products scaled by 1/√dk in scaled dot-product attention?**

Evidence: attention pdf p.4

| mode | answering chunks | first rank | in pool | top k (pdf page@offset) |
|---|---|---|---|---|
| vector | 1/1 | 3 | yes | attention 4@0, attention 4@1706, attention 4@855, attention 3@885 |
| hybrid | 1/1 | 4 | yes | attention 4@0, attention 4@1706, attention 3@885, attention 4@855 |
| hybrid-rerank | 1/1 | 1 | yes | attention 4@855, attention 4@0, attention 4@1706, attention 3@885 |
| vector-rerank | 1/1 | 1 | yes | attention 4@855, attention 4@0, attention 4@1706, attention 3@885 |

### Q3

**What are BERT's two pre-training tasks?**

Evidence: bert pdf p.1, 2, 3, 4, 13

| mode | answering chunks | first rank | in pool | top k (pdf page@offset) |
|---|---|---|---|---|
| vector | 1/1 | 3 | yes | bert 4@765, bert 4@1576, bert 3@0, bert 5@1599 |
| hybrid | 1/1 | 3 | yes | bert 4@765, bert 3@883, bert 3@0, bert 14@826 |
| hybrid-rerank | 0/1 | – | yes | bert 5@0, bert 14@1673, bert 12@2461, bert 1@790 |
| vector-rerank | 0/1 | – | yes | bert 5@0, bert 14@1673, bert 12@2461, bert 1@790 |

### Q4

**What proportion of tokens does BERT mask during pre-training?**

Evidence: bert pdf p.4

| mode | answering chunks | first rank | in pool | top k (pdf page@offset) |
|---|---|---|---|---|
| vector | 1/1 | 1 | yes | bert 4@2383, bert 16@2438, bert 12@3244, bert 4@1576 |
| hybrid | 1/1 | 1 | yes | bert 4@2383, bert 16@2438, bert 12@2461, bert 16@842 |
| hybrid-rerank | 0/1 | – | yes | bert 12@2461, bert 16@842, bert 3@0, bert 16@0 |
| vector-rerank | 0/1 | – | yes | bert 12@2461, bert 16@842, bert 3@0, bert 16@0 |

### Q5

**How does BERT's pre-training objective differ from GPT's?**

Evidence: bert pdf p.13, 14; bert pdf p.1, 2, 3, 4, 13

| mode | answering chunks | first rank | in pool | top k (pdf page@offset) |
|---|---|---|---|---|
| vector | 2/2 | 1 | yes | bert 14@826, bert 3@0, bert 2@0, bert 13@0 |
| hybrid | 2/2 | 1 | yes | bert 1@3324, bert 2@0, bert 14@826, bert 13@0 |
| hybrid-rerank | 1/2 | 2 | yes | bert 14@1673, bert 14@826, bert 1@790, bert 5@1599 |
| vector-rerank | 1/2 | 2 | yes | bert 14@1673, bert 14@826, bert 1@790, bert 14@0 |

### Q6

**Which approach freezes the pre-trained model weights during adaptation, LoRA or BERT fine-tuning?**

Evidence: lora pdf p.1, 2, 4; bert pdf p.3, 9

| mode | answering chunks | first rank | in pool | top k (pdf page@offset) |
|---|---|---|---|---|
| vector | 1/2 | 4 | no | lora 1@854, lora 4@2485, lora 5@0, lora 1@0 |
| hybrid | 1/2 | 2 | yes | lora 4@2485, lora 2@0, lora 1@0, lora 12@2527 |
| hybrid-rerank | 1/2 | 1 | yes | lora 2@860, lora 2@0, lora 1@0, lora 4@2485 |
| vector-rerank | 1/2 | 1 | no | lora 2@860, lora 2@0, lora 1@0, lora 4@2485 |

### Q7

**By how much does LoRA reduce trainable parameters and GPU memory compared with fine-tuning GPT-3 175B with Adam?**

Evidence: lora pdf p.1

| mode | answering chunks | first rank | in pool | top k (pdf page@offset) |
|---|---|---|---|---|
| vector | 1/1 | 1 | yes | lora 1@854, lora 5@1833, lora 8@855, lora 2@860 |
| hybrid | 1/1 | 1 | yes | lora 1@854, lora 5@935, lora 5@3555, lora 5@1833 |
| hybrid-rerank | 1/1 | 1 | yes | lora 1@854, lora 5@935, lora 8@0, lora 5@3555 |
| vector-rerank | 1/1 | 1 | yes | lora 1@854, lora 5@935, lora 8@0, lora 5@3555 |

### Q8

**What rank does the LoRA paper find sufficient for adapting Wq and Wv?**

Evidence: lora pdf p.10

| mode | answering chunks | first rank | in pool | top k (pdf page@offset) |
|---|---|---|---|---|
| vector | 1/1 | 1 | yes | lora 10@1719, lora 10@2574, lora 10@889, lora 26@866 |
| hybrid | 1/1 | 1 | yes | lora 10@1719, lora 10@889, lora 10@2574, lora 26@866 |
| hybrid-rerank | 1/1 | 1 | yes | lora 10@1719, lora 10@889, lora 2@860, lora 10@2574 |
| vector-rerank | 1/1 | 1 | yes | lora 10@1719, lora 10@889, lora 2@860, lora 10@2574 |

### X1

**How many layers does the Transformer encoder stack have, and how many layers does BERT-base have?**

Evidence: attention pdf p.2; bert pdf p.3

| mode | answering chunks | first rank | in pool | top k (pdf page@offset) |
|---|---|---|---|---|
| vector | 2/2 | 1 | yes | bert 3@2497, attention 3@0, attention 2@3524, attention 6@0 |
| hybrid | 2/2 | 2 | yes | attention 3@0, attention 2@3524, gpt3 8@782, bert 3@2497 |
| hybrid-rerank | 2/2 | 1 | yes | attention 2@3524, attention 3@0, bert 3@2497, bert 13@0 |
| vector-rerank | 2/2 | 1 | yes | attention 2@3524, attention 3@0, bert 3@2497, bert 13@0 |

### X2

**What text corpora was BERT pre-trained on, and which dataset makes up the largest share of GPT-3's training mix?**

Evidence: bert pdf p.5, 14; gpt3 pdf p.8, 9

| mode | answering chunks | first rank | in pool | top k (pdf page@offset) |
|---|---|---|---|---|
| vector | 2/2 | 1 | yes | gpt3 9@0, bert 14@826, gpt3 8@3300, bert 5@833 |
| hybrid | 2/2 | 1 | yes | bert 14@826, lora 9@0, gpt3 8@2489, gpt3 9@0 |
| hybrid-rerank | 2/2 | 1 | yes | bert 14@826, gpt3 14@1683, gpt3 9@0, bert 14@0 |
| vector-rerank | 2/2 | 1 | yes | bert 14@826, gpt3 1@1773, gpt3 14@1683, gpt3 9@0 |

### X3

**Which Adam β1 and β2 values do the Transformer paper and the InstructGPT paper use?**

Evidence: attention pdf p.7; instructgpt pdf p.40

| mode | answering chunks | first rank | in pool | top k (pdf page@offset) |
|---|---|---|---|---|
| vector | 0/2 | – | no | bert 3@2497, gpt3 43@1735, bert 14@0, lora 6@2538 |
| hybrid | 1/2 | 4 | no | bert 13@1591, gpt3 43@1735, bert 3@2497, attention 7@1637 |
| hybrid-rerank | 1/2 | 1 | no | attention 7@1637, gpt3 43@1735, bert 13@1591, instructgpt 26@1767 |
| vector-rerank | 0/2 | – | no | gpt3 43@1735, bert 13@1591, bert 14@0, bert 3@2497 |

### X4

**Which model does RAG use as its generator, and which model does InstructGPT fine-tune?**

Evidence: rag pdf p.3, 18; instructgpt pdf p.1, 8

| mode | answering chunks | first rank | in pool | top k (pdf page@offset) |
|---|---|---|---|---|
| vector | 0/2 | – | no | rag 2@3484, rag 3@0, rag 2@4458, rag 1@925 |
| hybrid | 0/2 | – | yes | rag 4@0, rag 1@925, rag 3@897, instructgpt 2@2617 |
| hybrid-rerank | 1/2 | 1 | no | instructgpt 1@920, instructgpt 2@2617, instructgpt 3@1678, rag 2@1694 |
| vector-rerank | 0/2 | – | no | instructgpt 2@2617, instructgpt 4@868, instructgpt 3@1678, rag 2@1694 |

### X5

**What fraction of tokens does BERT mask, and what rank does LoRA find sufficient for adapting Wq and Wv?**

Evidence: bert pdf p.4; lora pdf p.10

| mode | answering chunks | first rank | in pool | top k (pdf page@offset) |
|---|---|---|---|---|
| vector | 1/2 | 2 | no | lora 1@854, lora 10@1719, lora 10@0, lora 10@889 |
| hybrid | 1/2 | 2 | yes | lora 10@889, lora 10@1719, lora 10@0, lora 4@2485 |
| hybrid-rerank | 1/2 | 1 | yes | lora 10@1719, lora 10@889, lora 2@860, lora 10@2574 |
| vector-rerank | 1/2 | 1 | no | lora 10@1719, lora 10@889, lora 2@860, lora 10@2574 |
