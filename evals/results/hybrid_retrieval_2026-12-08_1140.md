# Hybrid retrieval 2026-12-08_1140

k=4 · candidates 20 per retriever · RRF k=60 · rerank top 20 with `cross-encoder/ms-marco-MiniLM-L-6-v2` on CPU · BM25 index 0.09s · reranker load 12.9s

Latency is the median of three calls per question and includes the network call that embeds the question.

## Q1-Q8 (eval set)

| mode | all evidence in top k | all documents in top k | evidence in candidate pool | evidence at rank 1 | MRR | median latency |
|---|---|---|---|---|---|---|
| vector | 7/8 | 7/8 | 7/8 | 7/8 | 0.94 | 218 ms |
| hybrid | 7/8 | 7/8 | 8/8 | 7/8 | 0.94 | 225 ms |
| hybrid-rerank | 6/8 | 7/8 | 8/8 | 6/8 | 0.81 | 569 ms |
| vector-rerank | 6/8 | 7/8 | 7/8 | 6/8 | 0.81 | 566 ms |

## two-document questions (Q6, X1-X5)

| mode | all evidence in top k | all documents in top k | evidence in candidate pool | evidence at rank 1 | MRR | median latency |
|---|---|---|---|---|---|---|
| vector | 2/6 | 2/6 | 2/6 | 2/6 | 0.58 | 213 ms |
| hybrid | 2/6 | 3/6 | 5/6 | 3/6 | 0.68 | 214 ms |
| hybrid-rerank | 1/6 | 4/6 | 5/6 | 3/6 | 0.67 | 585 ms |
| vector-rerank | 1/6 | 3/6 | 2/6 | 3/6 | 0.58 | 646 ms |

## Per question

### Q1

**What is the maximum path length in a self-attention layer?**

Evidence: attention pdf p.6

| mode | evidence | first rank | in pool | top k (pdf pages) |
|---|---|---|---|---|
| vector | 1/1 | 1 | yes | attention-is-all-y… 6, attention-is-all-y… 7, attention-is-all-y… 6, attention-is-all-y… 6 |
| hybrid | 1/1 | 1 | yes | attention-is-all-y… 6, attention-is-all-y… 6, attention-is-all-y… 7, attention-is-all-y… 6 |
| hybrid-rerank | 1/1 | 1 | yes | attention-is-all-y… 6, attention-is-all-y… 6, attention-is-all-y… 6, attention-is-all-y… 7 |
| vector-rerank | 1/1 | 1 | yes | attention-is-all-y… 6, attention-is-all-y… 6, attention-is-all-y… 6, attention-is-all-y… 7 |

### Q2

**Why are the dot products scaled by 1/√dk in scaled dot-product attention?**

Evidence: attention pdf p.4

| mode | evidence | first rank | in pool | top k (pdf pages) |
|---|---|---|---|---|
| vector | 1/1 | 1 | yes | attention-is-all-y… 4, attention-is-all-y… 4, attention-is-all-y… 4, attention-is-all-y… 3 |
| hybrid | 1/1 | 1 | yes | attention-is-all-y… 4, attention-is-all-y… 4, attention-is-all-y… 3, attention-is-all-y… 4 |
| hybrid-rerank | 1/1 | 1 | yes | attention-is-all-y… 4, attention-is-all-y… 4, attention-is-all-y… 3, attention-is-all-y… 4 |
| vector-rerank | 1/1 | 1 | yes | attention-is-all-y… 4, attention-is-all-y… 4, attention-is-all-y… 3, attention-is-all-y… 4 |

### Q3

**What are BERT's two pre-training tasks?**

Evidence: bert pdf p.2, 3, 4, 13

| mode | evidence | first rank | in pool | top k (pdf pages) |
|---|---|---|---|---|
| vector | 1/1 | 1 | yes | BERT- Pre-training… 4, BERT- Pre-training… 4, BERT- Pre-training… 3, BERT- Pre-training… 5 |
| hybrid | 1/1 | 1 | yes | BERT- Pre-training… 4, BERT- Pre-training… 3, BERT- Pre-training… 3, BERT- Pre-training… 14 |
| hybrid-rerank | 1/1 | 2 | yes | BERT- Pre-training… 14, BERT- Pre-training… 3, BERT- Pre-training… 5, BERT- Pre-training… 14 |
| vector-rerank | 1/1 | 2 | yes | BERT- Pre-training… 14, BERT- Pre-training… 3, BERT- Pre-training… 5, BERT- Pre-training… 14 |

### Q4

**What proportion of tokens does BERT mask during pre-training?**

Evidence: bert pdf p.4

| mode | evidence | first rank | in pool | top k (pdf pages) |
|---|---|---|---|---|
| vector | 1/1 | 1 | yes | BERT- Pre-training… 4, BERT- Pre-training… 16, BERT- Pre-training… 12, BERT- Pre-training… 4 |
| hybrid | 1/1 | 1 | yes | BERT- Pre-training… 4, BERT- Pre-training… 16, BERT- Pre-training… 12, BERT- Pre-training… 16 |
| hybrid-rerank | 0/1 | – | yes | BERT- Pre-training… 16, BERT- Pre-training… 16, BERT- Pre-training… 12, BERT- Pre-training… 1 |
| vector-rerank | 0/1 | – | yes | BERT- Pre-training… 16, BERT- Pre-training… 16, BERT- Pre-training… 12, BERT- Pre-training… 1 |

### Q5

**How does BERT's pre-training objective differ from GPT's?**

Evidence: bert pdf p.13, 14; bert pdf p.2, 3, 4, 13

| mode | evidence | first rank | in pool | top k (pdf pages) |
|---|---|---|---|---|
| vector | 2/2 | 1 | yes | BERT- Pre-training… 14, BERT- Pre-training… 3, BERT- Pre-training… 2, BERT- Pre-training… 13 |
| hybrid | 2/2 | 2 | yes | BERT- Pre-training… 1, BERT- Pre-training… 2, BERT- Pre-training… 14, BERT- Pre-training… 13 |
| hybrid-rerank | 2/2 | 1 | yes | BERT- Pre-training… 14, BERT- Pre-training… 14, BERT- Pre-training… 2, BERT- Pre-training… 3 |
| vector-rerank | 2/2 | 1 | yes | BERT- Pre-training… 14, BERT- Pre-training… 14, BERT- Pre-training… 2, BERT- Pre-training… 14 |

### Q6

**Which approach freezes the pre-trained model weights during adaptation, LoRA or BERT fine-tuning?**

Evidence: lora pdf p.2, 4; bert pdf p.3, 9

| mode | evidence | first rank | in pool | top k (pdf pages) |
|---|---|---|---|---|
| vector | 1/2 | 2 | no | LORA- LOW-RANK ADA… 1, LORA- LOW-RANK ADA… 4, LORA- LOW-RANK ADA… 5, LORA- LOW-RANK ADA… 1 |
| hybrid | 1/2 | 1 | yes | LORA- LOW-RANK ADA… 4, LORA- LOW-RANK ADA… 2, LORA- LOW-RANK ADA… 1, LORA- LOW-RANK ADA… 12 |
| hybrid-rerank | 1/2 | 1 | yes | LORA- LOW-RANK ADA… 2, LORA- LOW-RANK ADA… 5, LORA- LOW-RANK ADA… 4, LORA- LOW-RANK ADA… 2 |
| vector-rerank | 1/2 | 1 | no | LORA- LOW-RANK ADA… 2, LORA- LOW-RANK ADA… 5, LORA- LOW-RANK ADA… 4, LORA- LOW-RANK ADA… 2 |

### Q7

**By how much does LoRA reduce trainable parameters and GPU memory compared with fine-tuning GPT-3 175B with Adam?**

Evidence: lora pdf p.1

| mode | evidence | first rank | in pool | top k (pdf pages) |
|---|---|---|---|---|
| vector | 1/1 | 1 | yes | LORA- LOW-RANK ADA… 1, LORA- LOW-RANK ADA… 5, LORA- LOW-RANK ADA… 8, LORA- LOW-RANK ADA… 2 |
| hybrid | 1/1 | 1 | yes | LORA- LOW-RANK ADA… 1, LORA- LOW-RANK ADA… 5, LORA- LOW-RANK ADA… 5, LORA- LOW-RANK ADA… 5 |
| hybrid-rerank | 1/1 | 1 | yes | LORA- LOW-RANK ADA… 1, LORA- LOW-RANK ADA… 5, LORA- LOW-RANK ADA… 8, LORA- LOW-RANK ADA… 5 |
| vector-rerank | 1/1 | 1 | yes | LORA- LOW-RANK ADA… 1, LORA- LOW-RANK ADA… 5, LORA- LOW-RANK ADA… 8, LORA- LOW-RANK ADA… 5 |

### Q8

**What rank does the LoRA paper find sufficient for adapting Wq and Wv?**

Evidence: lora pdf p.10

| mode | evidence | first rank | in pool | top k (pdf pages) |
|---|---|---|---|---|
| vector | 1/1 | 1 | yes | LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 26 |
| hybrid | 1/1 | 1 | yes | LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 26 |
| hybrid-rerank | 1/1 | 1 | yes | LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 4 |
| vector-rerank | 1/1 | 1 | yes | LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 4 |

### X1

**How many layers does the Transformer encoder stack have, and how many layers does BERT-base have?**

Evidence: attention pdf p.2; bert pdf p.3

| mode | evidence | first rank | in pool | top k (pdf pages) |
|---|---|---|---|---|
| vector | 2/2 | 1 | yes | BERT- Pre-training… 3, attention-is-all-y… 3, attention-is-all-y… 2, attention-is-all-y… 6 |
| hybrid | 2/2 | 2 | yes | attention-is-all-y… 3, attention-is-all-y… 2, Language Models ar… 8, BERT- Pre-training… 3 |
| hybrid-rerank | 2/2 | 2 | yes | attention-is-all-y… 3, attention-is-all-y… 2, BERT- Pre-training… 8, BERT- Pre-training… 3 |
| vector-rerank | 2/2 | 2 | yes | attention-is-all-y… 3, attention-is-all-y… 2, BERT- Pre-training… 8, BERT- Pre-training… 3 |

### X2

**What text corpora was BERT pre-trained on, and which dataset makes up the largest share of GPT-3's training mix?**

Evidence: bert pdf p.5, 14; gpt3 pdf p.8, 9

| mode | evidence | first rank | in pool | top k (pdf pages) |
|---|---|---|---|---|
| vector | 2/2 | 1 | yes | Language Models ar… 9, BERT- Pre-training… 14, Language Models ar… 8, BERT- Pre-training… 5 |
| hybrid | 2/2 | 1 | yes | BERT- Pre-training… 14, LORA- LOW-RANK ADA… 9, Language Models ar… 8, Language Models ar… 9 |
| hybrid-rerank | 1/2 | 1 | yes | BERT- Pre-training… 14, LORA- LOW-RANK ADA… 9, Language Models ar… 14, BERT- Pre-training… 14 |
| vector-rerank | 1/2 | 1 | yes | BERT- Pre-training… 14, LORA- LOW-RANK ADA… 9, Language Models ar… 14, Language Models ar… 1 |

### X3

**Which Adam β1 and β2 values do the Transformer paper and the InstructGPT paper use?**

Evidence: attention pdf p.7; instructgpt pdf p.40

| mode | evidence | first rank | in pool | top k (pdf pages) |
|---|---|---|---|---|
| vector | 0/2 | – | no | BERT- Pre-training… 3, Language Models ar… 43, BERT- Pre-training… 14, LORA- LOW-RANK ADA… 6 |
| hybrid | 1/2 | 4 | no | BERT- Pre-training… 13, Language Models ar… 43, BERT- Pre-training… 3, attention-is-all-y… 7 |
| hybrid-rerank | 0/2 | – | no | Language Models ar… 43, Training language … 26, Training language … 9, Training language … 6 |
| vector-rerank | 0/2 | – | no | Language Models ar… 43, BERT- Pre-training… 13, attention-is-all-y… 8, BERT- Pre-training… 3 |

### X4

**Which model does RAG use as its generator, and which model does InstructGPT fine-tune?**

Evidence: rag pdf p.3, 18; instructgpt pdf p.1, 8

| mode | evidence | first rank | in pool | top k (pdf pages) |
|---|---|---|---|---|
| vector | 1/2 | 2 | no | Retrieval-Augmente… 2, Retrieval-Augmente… 3, Retrieval-Augmente… 2, Retrieval-Augmente… 1 |
| hybrid | 1/2 | 3 | yes | Retrieval-Augmente… 4, Retrieval-Augmente… 1, Retrieval-Augmente… 3, Training language … 2 |
| hybrid-rerank | 1/2 | 2 | yes | Retrieval-Augmente… 1, Training language … 1, Retrieval-Augmente… 2, Retrieval-Augmente… 2 |
| vector-rerank | 0/2 | – | no | Retrieval-Augmente… 1, Retrieval-Augmente… 2, Retrieval-Augmente… 2, Retrieval-Augmente… 4 |

### X5

**What fraction of tokens does BERT mask, and what rank does LoRA find sufficient for adapting Wq and Wv?**

Evidence: bert pdf p.4; lora pdf p.10

| mode | evidence | first rank | in pool | top k (pdf pages) |
|---|---|---|---|---|
| vector | 1/2 | 2 | no | LORA- LOW-RANK ADA… 1, LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 10 |
| hybrid | 1/2 | 1 | yes | LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 4 |
| hybrid-rerank | 1/2 | 1 | yes | LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 10, BERT- Pre-training… 16 |
| vector-rerank | 1/2 | 1 | no | LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 10, LORA- LOW-RANK ADA… 10, BERT- Pre-training… 16 |
