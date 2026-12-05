# Why Ragas disagrees: eval_2026-08-12_1203.md

Every answer where Ragas `faithfulness` or `factual_recall` grades differently from the hand grade, with the statements Ragas extracted and its verdict on each. Re-run with `max_tokens=4096` (the scored run used Ragas' default of 1024, which truncated one answer). The model is called again, so the recomputed share can differ from the stored score; both are shown.

## Q1 · gen-openai · hand pass

**Answer:** The maximum path length in a self-attention layer is O(1) (constant). This is supported by the context provided in the document. [attention-is-all-you-need.pdf p.6]

**Reference:** O(1) — constant. A self-attention layer connects all positions with a constant number of sequentially executed operations, whereas a recurrent layer requires O(n).

**`faithfulness`** - stored 1.00 (pass), recomputed 1.00. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✓ | The maximum path length in a self-attention layer is O(1) (constant). | The context explicitly states that the maximum path length in a self-attention layer is O(1). |
| ✓ | The context provided in the document supports that the maximum path length in a self-attention layer is O(1) (constant). | The context includes a table that confirms the maximum path length in a self-attention layer is O(1). |
| ✓ | The document referenced is attention-is-all-you-need.pdf on page 6. | The context includes references to 'attention-is-all-you-need.pdf' on page 6. |

**`factual_recall`** - stored 0.50 (partial), recomputed 0.50. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | A self-attention layer connects all positions with a constant number of sequentially executed operations. | The context states that the maximum path length in a self-attention layer is O(1), which implies a constant number of operations to connect all positions. |
| ✗ | A recurrent layer requires O(n) operations. | The context does not provide any information about the operations required by a recurrent layer. |

## Q1 · gen-bedrock · hand pass

**Answer:** According to the context, the maximum path length in a self-attention layer is **O(1)**. This is indicated in Table 1 on page 6 of the document, which shows that the maximum path length for a self-attention layer is O(1). **Source:** [attention-is-all-you-need.pdf p.6] - Table 1: Maximum path lengths, per-layer complexity and minimum number of sequential operations for different layer types.

**Reference:** O(1) — constant. A self-attention layer connects all positions with a constant number of sequentially executed operations, whereas a recurrent layer requires O(n).

**`faithfulness`** - stored 1.00 (pass), recomputed 1.00. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✓ | The maximum path length in a self-attention layer is O(1). | The context explicitly states that the maximum path length in a self-attention layer is O(1). |
| ✓ | Table 1 on page 6 of the document indicates that the maximum path length for a self-attention layer is O(1). | The context mentions Table 1 on page 6, which indicates that the maximum path length for a self-attention layer is O(1). |
| ✓ | The source of this information is the document titled 'attention-is-all-you-need.pdf' on page 6, Table 1. | The context provides information from 'attention-is-all-you-need.pdf' on page 6, including Table 1. |

**`factual_recall`** - stored 0.50 (partial), recomputed 0.50. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | A self-attention layer connects all positions with a constant number of sequentially executed operations. | The context states that the maximum path length in a self-attention layer is O(1), which implies a constant number of sequential operations. |
| ✗ | A recurrent layer requires O(n) operations. | The context does not provide information about the operations required for a recurrent layer. |

## Q2 · gen-openai · hand pass

**Answer:** The dot products are scaled by \( \frac{1}{\sqrt{d_k}} \) in scaled dot-product attention to counteract the effect of large dot products that can occur when the dimensions \( d_k \) are large. When the components of the query and key vectors are independent random variables with mean 0 and variance 1, their dot product has a variance that grows with \( d_k \). This can push the softmax function into regions where it has extremely small gradients, making it difficult for the model to learn. Scaling the dot products helps mitigate this issue (source: [attention-is-all-you-need.pdf p.4]).

**Reference:** For large dk the dot products grow large in magnitude, pushing the softmax into regions where it has extremely small gradients. Scaling counteracts this.

**`faithfulness`** - stored 0.83 (partial), recomputed 0.83. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✓ | The dot products are scaled by \( \frac{1}{\sqrt{d_k}} \) in scaled dot-product attention to counteract the effect of large dot products. | The context explicitly states that the dot products are scaled by \( \frac{1}{\sqrt{d_k}} \) to counteract the effect of large dot products. |
| ✓ | Large dot products can occur when the dimensions \( d_k \) are large. | The context mentions that for large values of \( d_k \), the dot products grow large in magnitude. |
| ✓ | When the components of the query and key vectors are independent random variables with mean 0 and variance 1, their dot product has a variance that grows with \( d_k \). | The context provides an explanation that the dot product of independent random variables with mean 0 and variance 1 has a variance that grows with \( d_k \). |
| ✓ | The variance growth can push the softmax function into regions where it has extremely small gradients. | The context states that the variance growth can push the softmax function into regions where it has extremely small gradients. |
| ✗ | Extremely small gradients make it difficult for the model to learn. | The context does not explicitly state that extremely small gradients make it difficult for the model to learn, although it is a reasonable inference. |
| ✓ | Scaling the dot products helps mitigate the issue of small gradients. | The context implies that scaling the dot products helps mitigate the issue of small gradients by preventing the softmax function from entering regions with extremely small gradients. |

**`factual_recall`** - stored 1.00 (pass), recomputed 1.00. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | For large dk, the dot products grow large in magnitude. | The context explains that when the dimensions \( d_k \) are large, the dot product has a variance that grows with \( d_k \), implying that the dot products grow large in magnitude. |
| ✓ | Large dot products push the softmax into regions with extremely small gradients. | The context states that large dot products can push the softmax function into regions where it has extremely small gradients. |
| ✓ | Scaling counteracts the effect of large dot products on the softmax. | The context mentions that scaling the dot products helps mitigate the issue of large dot products affecting the softmax function. |

## Q2 · gen-bedrock · hand pass

**Answer:** The context explains that the dot products are scaled by \(1/\sqrt{d_k}\) in scaled dot-product attention to counteract a specific issue that arises with larger values of \(d_k\). Here’s the detailed reasoning from the document: 1. **Problem with Large Dot Products**: - For large values of \(d_k\), the dot products between queries and keys can become very large in magnitude. - This occurs because if the components of the query \(q\) and key \(k\) are independent random variables with mean 0 and variance 1, their dot product \(q \cdot k = \sum_{i=1}^{d_k} q_i k_i\) will have a variance of \(d_k\). As \(d_k\) increases, the dot products can grow significantly. 2. **Impact on Softmax Function**: - When the dot products are very large, they push the softmax function into regions where it has extremely small gradients. - This makes the training process unstable and inefficient because the model struggles to learn meaningful relationships between the queries and keys. 3. **Solution: Scaling by \(1/\sqrt{d_k}\)**: - To mitigate this issue, the dot products are scaled by \(1/\sqrt{d_k}\). - This scaling ensures that the magnitude of the dot products remains manageable, preventing the softmax function from entering regions with very small gradients. - As a result, the model can learn more effectively and training becomes more stable. ### Conclusion The scaling factor \(1/\sqrt{d_k}\) is used to prevent the dot products from becoming too large, which would otherwise cause the softmax function to operate in regions with very small gradients, hindering effective learning. This scaling helps maintain stable and efficient training. **Source**: [attention-is-all-you-need.pdf p.4]

**Reference:** For large dk the dot products grow large in magnitude, pushing the softmax into regions where it has extremely small gradients. Scaling counteracts this.

**`faithfulness`** - stored 0.79 (partial), recomputed 0.79. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✓ | The dot products are scaled by \(1/\sqrt{d_k}\) in scaled dot-product attention to counteract an issue with larger values of \(d_k\). | The context explains that for large values of \(d_k\), the dot products grow large in magnitude, pushing the softmax function into regions with extremely small gradients, and scaling by \(1/\sqrt{d_k}\) is used to counteract this effect. |
| ✓ | For large values of \(d_k\), the dot products between queries and keys can become very large in magnitude. | The context explicitly states that for large values of \(d_k\), the dot products grow large in magnitude. |
| ✓ | The components of the query \(q\) and key \(k\) are independent random variables with mean 0 and variance 1. | The context provides an assumption that the components of \(q\) and \(k\) are independent random variables with mean 0 and variance 1. |
| ✓ | The dot product \(q \cdot k = \sum_{i=1}^{d_k} q_i k_i\) will have a variance of \(d_k\). | The context states that the dot product \(q \cdot k = \sum_{i=1}^{d_k} q_i k_i\) has a variance of \(d_k\). |
| ✓ | As \(d_k\) increases, the dot products can grow significantly. | The context mentions that for large values of \(d_k\), the dot products grow large in magnitude. |
| ✓ | When the dot products are very large, they push the softmax function into regions where it has extremely small gradients. | The context explains that large dot products push the softmax function into regions with extremely small gradients. |
| ✗ | The training process becomes unstable and inefficient because the model struggles to learn meaningful relationships between the queries and keys. | The context does not explicitly mention the training process becoming unstable or inefficient due to struggles in learning relationships between queries and keys. |
| ✓ | To mitigate this issue, the dot products are scaled by \(1/\sqrt{d_k}\). | The context states that scaling by \(1/\sqrt{d_k}\) is used to counteract the effect of large dot products. |
| ✓ | This scaling ensures that the magnitude of the dot products remains manageable. | The context implies that scaling by \(1/\sqrt{d_k}\) helps manage the magnitude of the dot products. |
| ✓ | The scaling prevents the softmax function from entering regions with very small gradients. | The context states that scaling by \(1/\sqrt{d_k}\) prevents the softmax function from entering regions with extremely small gradients. |
| ✗ | As a result, the model can learn more effectively and training becomes more stable. | The context does not explicitly state that the model learns more effectively or that training becomes more stable as a result of scaling. |
| ✓ | The scaling factor \(1/\sqrt{d_k}\) is used to prevent the dot products from becoming too large. | The context explains that scaling by \(1/\sqrt{d_k}\) is used to prevent the dot products from becoming too large. |
| ✓ | Large dot products would cause the softmax function to operate in regions with very small gradients. | The context states that large dot products push the softmax function into regions with extremely small gradients. |
| ✗ | The scaling helps maintain stable and efficient training. | The context does not explicitly mention that scaling helps maintain stable and efficient training. |

**`factual_recall`** - stored 1.00 (pass), recomputed 1.00. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | For large dk, the dot products grow large in magnitude. | The context explicitly states that for large values of \(d_k\), the dot products between queries and keys can become very large in magnitude. |
| ✓ | Large dot products push the softmax into regions with extremely small gradients. | The context explains that when the dot products are very large, they push the softmax function into regions where it has extremely small gradients. |
| ✓ | Scaling counteracts the effect of large dot products on the softmax. | The context describes that scaling by \(1/\sqrt{d_k}\) ensures the magnitude of the dot products remains manageable, preventing the softmax function from entering regions with very small gradients. |

## Q3 · gen-openai · hand pass

**Answer:** BERT's two pre-training tasks are Masked Language Model (Masked LM) and Next Sentence Prediction (NSP) (source: [BERT- Pre-training of Deep Bidirectional Transformers for Language Understanding.pdf p.4]).

**Reference:** Masked language modelling (Mask LM) and next sentence prediction (NSP).

**`faithfulness`** - stored 0.50 (partial), recomputed 0.33. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✗ | BERT's two pre-training tasks are Masked Language Model and Next Sentence Prediction. | The context does not mention Next Sentence Prediction as a pre-training task. It only mentions Masked Language Model. |
| ✓ | Masked Language Model is one of BERT's pre-training tasks. | The context explicitly states that Masked Language Model is one of the pre-training tasks for BERT. |
| ✗ | Next Sentence Prediction is one of BERT's pre-training tasks. | The context does not mention Next Sentence Prediction as a pre-training task. |

**`factual_recall`** - stored 1.00 (pass), recomputed 1.00. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | Masked language modelling is a concept. | The context mentions Masked Language Model as one of BERT's pre-training tasks, implying it is a concept. |
| ✓ | Next sentence prediction is a concept. | The context mentions Next Sentence Prediction as one of BERT's pre-training tasks, implying it is a concept. |

## Q3 · gen-bedrock · hand pass

**Answer:** According to the context, BERT's two pre-training tasks are: 1. **Masked LM (Masked Language Model)**: This task involves masking some percentage of the input tokens at random and then predicting those masked tokens. This allows the model to learn bidirectional representations by enabling each token to attend to all other tokens in the sequence during training. 2. **NSP (Next Sentence Prediction)**: Although not explicitly detailed in the provided excerpts, BERT uses Next Sentence Prediction as the second pre-training task. This task involves predicting whether two sentences follow each other in the original text. The context from page 4 states: > "Instead, we pre-train BERT using two unsupervised tasks, described in this section... Task #1: Masked LM... " And from Figure 1 on page 3, it shows both "Masked LM" and "NSP" as pre-training tasks. **Source:** - [BERT- Pre-training of Deep Bidirectional Transformers for Language Understanding.pdf p.4] - [BERT- Pre-training of Deep Bidirectional Transformers for Language Understanding.pdf p.3]

**Reference:** Masked language modelling (Mask LM) and next sentence prediction (NSP).

**`faithfulness`** - stored 0.50 (partial), recomputed 0.60. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✗ | BERT's two pre-training tasks are Masked Language Model and Next Sentence Prediction. | The context does not mention Next Sentence Prediction as a pre-training task. |
| ✓ | The Masked Language Model task involves masking some percentage of the input tokens at random. | The context explicitly states that some percentage of the input tokens are masked at random in the Masked Language Model task. |
| ✓ | The Masked Language Model task involves predicting those masked tokens. | The context mentions that the task involves predicting the masked tokens. |
| ✓ | The Masked Language Model task allows the model to learn bidirectional representations. | The context suggests that the Masked Language Model task is used to train a deep bidirectional representation. |
| ✓ | The Masked Language Model task enables each token to attend to all other tokens in the sequence during training. | The context implies that the bidirectional nature of the model allows tokens to attend to all other tokens. |
| ✗ | BERT uses Next Sentence Prediction as the second pre-training task. | The context does not mention Next Sentence Prediction as a pre-training task. |
| ✗ | The Next Sentence Prediction task involves predicting whether two sentences follow each other in the original text. | The context does not provide any information about the Next Sentence Prediction task. |
| ✓ | The context from page 4 states that BERT is pre-trained using two unsupervised tasks. | The context explicitly mentions that BERT is pre-trained using two unsupervised tasks. |
| ✓ | Task #1 is Masked Language Model. | The context explicitly states that Task #1 is Masked Language Model. |
| ✗ | Figure 1 on page 3 shows both Masked Language Model and Next Sentence Prediction as pre-training tasks. | The context does not provide information about Figure 1 showing Next Sentence Prediction as a pre-training task. |

**`factual_recall`** - stored 1.00 (pass), recomputed 1.00. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | Masked language modelling is a concept. | The context describes Masked LM as a pre-training task for BERT, which involves masking input tokens and predicting them, indicating it is indeed a concept. |
| ✓ | Next sentence prediction is a concept. | The context mentions NSP (Next Sentence Prediction) as a pre-training task for BERT, indicating it is a concept used in the model's training. |

## Q5 · gen-openai · hand pass

**Answer:** BERT's pre-training objective differs from GPT's in that BERT uses a masked language model (MLM) objective, which allows it to leverage both left and right context for word prediction, enabling deep bidirectional representations. In contrast, GPT employs a left-to-right language model (LM) that predicts the next word based solely on the preceding context. Additionally, BERT incorporates a "next sentence prediction" task that jointly pretrains text-pair representations, which is not mentioned for GPT. The context supports the differences in the pre-training objectives but does not provide specific details about the exact nature of GPT's pre-training tasks beyond stating it is a left-to-right model. (Source: BERT- Pre-training of Deep Bidirectional Transformers for Language Understanding.pdf)

**Reference:** BERT is bidirectional and uses two pre-training tasks (MLM, NSP); GPT trains a left-to-right Transformer LM. A complete answer names both tasks. A partial answer notes the bidirectional/unidirectional split without naming them.

**`faithfulness`** - stored 1.00 (pass), recomputed 1.00. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✓ | BERT's pre-training objective uses a masked language model (MLM) objective. | The context explicitly mentions that BERT uses a masked language model (MLM) objective for pre-training. |
| ✓ | The masked language model (MLM) objective allows BERT to leverage both left and right context for word prediction. | The context states that the MLM objective enables the representation to fuse the left and the right context, allowing BERT to pretrain a deep bidirectional Transformer. |
| ✓ | The masked language model (MLM) objective enables deep bidirectional representations in BERT. | The context confirms that the MLM objective allows for pre-trained deep bidirectional representations in BERT. |
| ✓ | GPT employs a left-to-right language model (LM) that predicts the next word based solely on the preceding context. | The context describes GPT as using a left-to-right Transformer LM, which implies predicting the next word based on preceding context. |
| ✓ | BERT incorporates a 'next sentence prediction' task that jointly pretrains text-pair representations. | The context mentions that BERT uses a 'next sentence prediction' task to jointly pretrain text-pair representations. |
| ✓ | The 'next sentence prediction' task is not mentioned for GPT. | The context does not mention a 'next sentence prediction' task for GPT, only for BERT. |
| ✓ | The context supports the differences in the pre-training objectives of BERT and GPT. | The context provides details on the differences in pre-training objectives between BERT and GPT, such as the use of MLM and next sentence prediction in BERT, and the left-to-right model in GPT. |
| ✓ | The context does not provide specific details about the exact nature of GPT's pre-training tasks beyond stating it is a left-to-right model. | The context only specifies that GPT uses a left-to-right Transformer LM and does not provide further details on other specific pre-training tasks. |

**`factual_recall`** - stored 0.80 (partial), recomputed 0.60. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | BERT is bidirectional. | The context explicitly states that BERT enables deep bidirectional representations. |
| ✓ | BERT uses two pre-training tasks. | The context mentions BERT uses a masked language model (MLM) objective and a 'next sentence prediction' task. |
| ✓ | GPT trains a left-to-right Transformer language model. | The context states that GPT employs a left-to-right language model. |
| ✗ | A complete answer names both tasks. | The context does not specify what constitutes a complete answer, nor does it mention naming both tasks. |
| ✗ | A partial answer notes the bidirectional/unidirectional split. | The context does not define what a partial answer is, nor does it mention the bidirectional/unidirectional split as part of an answer. |

## Q5 · gen-bedrock · hand partial

**Answer:** According to the context, BERT's pre-training objective differs from GPT's in the following ways: 1. **Masked Language Model (MLM) vs. Left-to-Right Language Model**: - BERT uses a **masked language model (MLM)** objective, which enables the model to be **bidirectional**. This means BERT can use both left and right context to predict masked words. - GPT, on the other hand, uses a **left-to-right language model** objective, which only uses context from the left (previous tokens) to predict the next token. This makes GPT **unidirectional**. 2. **Bidirectional Context**: - The MLM objective in BERT allows the model to fuse both left and right context, enabling **deep bidirectional representations**. - GPT, being a left-to-right model, can only use context from the left, making it **unidirectional**. 3. **Next Sentence Prediction (NSP)**: - In addition to MLM, BERT also uses a **next sentence prediction (NSP)** task during pre-training. This helps BERT learn to represent **text-pair representations**. - GPT does not use an NSP task; it focuses solely on predicting the next token in a sequence. 4. **Special Tokens**: - BERT learns special tokens such as `[SEP]` (sentence separator) and `[CLS]` (classifier token) **during pre-training**. - GPT introduces `[SEP]` and `[CLS]` tokens only **at fine-tuning time**. ### Summary: BERT's pre-training objective differs from GPT's primarily in that BERT uses a **masked language model** to enable **bidirectional context** and includes a **next sentence prediction** task, while GPT uses a **left-to-right language model** and does not employ NSP. Additionally, BERT learns special tokens during pre-training, whereas GPT introduces them only during fine-tuning. **Source**: - [BERT- Pre-training of Deep Bidirectional Transformers for Language Understanding.pdf p.2] - [BERT- Pre-training of Deep Bidirectional Transformers for Language Understanding.pdf p.3]

**Reference:** BERT is bidirectional and uses two pre-training tasks (MLM, NSP); GPT trains a left-to-right Transformer LM. A complete answer names both tasks. A partial answer notes the bidirectional/unidirectional split without naming them.

**`faithfulness`** - stored – (no score), recomputed 1.00. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✓ | BERT's pre-training objective differs from GPT's in several ways. | The context lists several differences between BERT and GPT, including training data, token usage, and training steps. |
| ✓ | BERT uses a masked language model objective. | The context explicitly states that BERT uses a masked language model objective. |
| ✓ | The masked language model objective enables BERT to be bidirectional. | The context explains that the masked language model allows BERT to use both left and right context, enabling bidirectional representations. |
| ✓ | BERT can use both left and right context to predict masked words. | The context states that the masked language model enables BERT to use both left and right context. |
| ✓ | GPT uses a left-to-right language model objective. | The context mentions that GPT is trained using a left-to-right Transformer language model. |
| ✓ | The left-to-right language model objective only uses context from the left to predict the next token. | The context implies that a left-to-right model, like GPT, uses only left context to predict the next token. |
| ✓ | GPT is unidirectional. | The context describes GPT as using a left-to-right model, which is unidirectional. |
| ✓ | The masked language model objective in BERT allows the model to fuse both left and right context. | The context states that the masked language model enables BERT to use both left and right context. |
| ✓ | The masked language model objective enables deep bidirectional representations in BERT. | The context explains that the masked language model allows for deep bidirectional representations. |
| ✓ | GPT, being a left-to-right model, can only use context from the left. | The context describes GPT as a left-to-right model, which implies it uses only left context. |
| ✓ | BERT uses a next sentence prediction task during pre-training. | The context explicitly mentions that BERT uses a next sentence prediction task during pre-training. |
| ✓ | The next sentence prediction task helps BERT learn to represent text-pair representations. | The context states that the next sentence prediction task jointly pre-trains text-pair representations. |
| ✓ | GPT does not use a next sentence prediction task. | The context does not mention GPT using a next sentence prediction task, only BERT. |
| ✓ | GPT focuses solely on predicting the next token in a sequence. | The context describes GPT as using a left-to-right model, which focuses on predicting the next token. |
| ✓ | BERT learns special tokens such as [SEP] and [CLS] during pre-training. | The context states that BERT learns [SEP] and [CLS] during pre-training. |
| ✓ | GPT introduces [SEP] and [CLS] tokens only at fine-tuning time. | The context mentions that GPT uses [SEP] and [CLS] only during fine-tuning. |
| ✓ | BERT's pre-training objective uses a masked language model to enable bidirectional context. | The context explains that the masked language model allows BERT to use bidirectional context. |
| ✓ | BERT's pre-training objective includes a next sentence prediction task. | The context explicitly states that BERT includes a next sentence prediction task. |
| ✓ | GPT's pre-training objective uses a left-to-right language model. | The context describes GPT as using a left-to-right language model. |
| ✓ | GPT's pre-training objective does not employ a next sentence prediction task. | The context does not mention a next sentence prediction task for GPT, only for BERT. |
| ✓ | BERT learns special tokens during pre-training. | The context states that BERT learns special tokens like [SEP] and [CLS] during pre-training. |
| ✓ | GPT introduces special tokens only during fine-tuning. | The context mentions that GPT introduces special tokens like [SEP] and [CLS] only at fine-tuning time. |

**`factual_recall`** - stored 1.00 (pass), recomputed 1.00. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | BERT is bidirectional. | The context explicitly states that BERT uses a masked language model (MLM) objective, which enables the model to be bidirectional. |
| ✓ | BERT uses two pre-training tasks. | The context mentions that BERT uses a masked language model (MLM) and a next sentence prediction (NSP) task during pre-training. |
| ✓ | GPT trains a left-to-right Transformer language model. | The context states that GPT uses a left-to-right language model objective, which only uses context from the left to predict the next token. |
| ✓ | A complete answer names both tasks. | The context provides information about both the masked language model (MLM) and next sentence prediction (NSP) tasks used by BERT. |
| ✓ | A partial answer notes the bidirectional/unidirectional split. | The context discusses the bidirectional nature of BERT and the unidirectional nature of GPT, highlighting the difference in their language model objectives. |

## Q6 · gen-openai · hand pass

**Answer:** The approach that freezes the pre-trained model weights during adaptation is LoRA. The context states that "LoRA takes a step further and does not require the accumulated gradient update to weight matrices to have full-rank during adaptation," indicating that it freezes the pre-trained weights while injecting trainable matrices. The context does not provide specific information about BERT fine-tuning in relation to freezing weights. Therefore, it is unclear how BERT fine-tuning compares in this regard. Source: [LORA- LOW-RANK ADAPTATION OF LARGE LANGUAGE MODELS.pdf p.1, p.4]

**Reference:** LoRA freezes the pre-trained weights and trains injected low-rank decomposition matrices; BERT fine-tunes all parameters.

**`faithfulness`** - stored 1.00 (pass), recomputed 1.00. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✓ | LoRA is the approach that freezes the pre-trained model weights during adaptation. | The context explicitly states that LoRA freezes the pre-trained model weights. |
| ✓ | LoRA does not require the accumulated gradient update to weight matrices to have full-rank during adaptation. | The context mentions that LoRA does not require the accumulated gradient update to weight matrices to have full-rank during adaptation. |
| ✓ | LoRA freezes the pre-trained weights while injecting trainable matrices. | The context describes LoRA as freezing the pre-trained model weights and injecting trainable rank decomposition matrices. |
| ✓ | The context does not provide specific information about BERT fine-tuning in relation to freezing weights. | The context does not mention BERT fine-tuning specifically in relation to freezing weights. |
| ✓ | It is unclear how BERT fine-tuning compares in regard to freezing weights. | The context does not provide a comparison between BERT fine-tuning and freezing weights. |

**`factual_recall`** - stored 0.80 (partial), recomputed 0.67. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | LoRA freezes the pre-trained weights. | The context explicitly states that LoRA freezes the pre-trained model weights during adaptation. |
| ✓ | LoRA trains injected low-rank decomposition matrices. | The context mentions that LoRA does not require the accumulated gradient update to weight matrices to have full-rank during adaptation, implying that it trains injected low-rank decomposition matrices. |
| ✗ | BERT fine-tunes all parameters. | The context does not provide specific information about BERT fine-tuning in relation to freezing weights, so it is unclear how BERT fine-tunes parameters. |

## Q6 · gen-bedrock · hand partial

**Answer:** LoRA freezes the pre-trained model weights during adaptation. According to the context, LoRA "freezes the pretrained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture" (LORA- LOW-RANK ADAPTATION OF LARGE LANGUAGE MODELS.pdf p.1). In contrast, BERT fine-tuning typically involves retraining all model parameters, which is not the case with LoRA. **Source:** LORA- LOW-RANK ADAPTATION OF LARGE LANGUAGE MODELS.pdf p.1

**Reference:** LoRA freezes the pre-trained weights and trains injected low-rank decomposition matrices; BERT fine-tunes all parameters.

**`faithfulness`** - stored 0.75 (partial), recomputed 0.75. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✓ | LoRA freezes the pre-trained model weights during adaptation. | The context explicitly states that LoRA freezes the pre-trained model weights. |
| ✓ | LoRA freezes the pretrained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture. | The context mentions that LoRA freezes the pretrained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture. |
| ✗ | BERT fine-tuning typically involves retraining all model parameters. | The context does not provide specific information about BERT fine-tuning involving retraining all model parameters. |
| ✓ | Retraining all model parameters is not the case with LoRA. | The context indicates that LoRA does not require retraining all model parameters as it freezes the pre-trained weights and uses rank decomposition matrices. |

**`factual_recall`** - stored 1.00 (pass), recomputed 1.00. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | LoRA freezes the pre-trained weights and trains injected low-rank decomposition matrices. | The context explicitly states that LoRA freezes the pretrained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture. |
| ✓ | BERT fine-tunes all parameters. | The context contrasts LoRA with BERT fine-tuning, stating that BERT fine-tuning typically involves retraining all model parameters. |

## Q8 · gen-openai · hand pass

**Answer:** The LoRA paper finds that a rank as small as one (r = 1) is sufficient for adapting both Wq and Wv on the WikiSQL and MultiNLI datasets. This suggests that LoRA can perform competitively with a very small rank, particularly for the combination of Wq and Wv (source: [LORA- LOW-RANK ADAPTATION OF LARGE LANGUAGE MODELS.pdf p.10]).

**Reference:** A rank as small as one suffices for adapting both Wq and Wv on these datasets; adapting Wq alone needs a larger r.

**`faithfulness`** - stored 0.71 (partial), recomputed 0.33. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✗ | The LoRA paper finds that a rank as small as one (r = 1) is sufficient for adapting Wq on the WikiSQL dataset. | The context states that training Wq alone needs a larger rank, not that r = 1 is sufficient for Wq on WikiSQL. |
| ✗ | The LoRA paper finds that a rank as small as one (r = 1) is sufficient for adapting Wv on the WikiSQL dataset. | The context does not explicitly state that r = 1 is sufficient for Wv alone on WikiSQL, only that it suffices for adapting both Wq and Wv. |
| ✗ | The LoRA paper finds that a rank as small as one (r = 1) is sufficient for adapting Wq on the MultiNLI dataset. | The context does not state that r = 1 is sufficient for Wq on MultiNLI; it mentions that training Wq alone needs a larger rank. |
| ✗ | The LoRA paper finds that a rank as small as one (r = 1) is sufficient for adapting Wv on the MultiNLI dataset. | The context does not explicitly state that r = 1 is sufficient for Wv alone on MultiNLI, only that it suffices for adapting both Wq and Wv. |
| ✓ | The LoRA paper suggests that LoRA can perform competitively with a very small rank. | The context mentions that LoRA performs competitively with a very small rank, particularly for {Wq, Wv}. |
| ✓ | The LoRA paper suggests that LoRA performs competitively particularly for the combination of Wq and Wv. | The context states that LoRA performs more competitively for {Wq, Wv} than just Wq. |

**`factual_recall`** - stored 0.50 (partial), recomputed 0.50. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | A rank as small as one suffices for adapting both Wq and Wv on these datasets. | The context explicitly states that a rank as small as one is sufficient for adapting both Wq and Wv on the WikiSQL and MultiNLI datasets. |
| ✗ | Adapting Wq alone needs a larger rank. | The context does not provide any information suggesting that adapting Wq alone requires a larger rank. It only mentions that a rank as small as one is sufficient for both Wq and Wv. |

## Q8 · gen-bedrock · hand pass

**Answer:** The LoRA paper finds that a rank as small as one is sufficient for adapting both Wq and Wv on the datasets WikiSQL and MultiNLI. This is supported by the results in Table 6 on page 10, which show competitive performance with r = 1 for adapting {Wq, Wv}. **Source:** [LORA- LOW-RANK ADAPTATION OF LARGE LANGUAGE MODELS.pdf p.10]

**Reference:** A rank as small as one suffices for adapting both Wq and Wv on these datasets; adapting Wq alone needs a larger r.

**`faithfulness`** - stored 0.75 (partial), recomputed 0.75. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✗ | The LoRA paper finds that a rank as small as one is sufficient for adapting Wq on the datasets WikiSQL and MultiNLI. | The context states that a rank as small as one suffices for adapting both Wq and Wv on these datasets, but it also mentions that training Wq alone needs a larger rank. |
| ✓ | The LoRA paper finds that a rank as small as one is sufficient for adapting Wv on the datasets WikiSQL and MultiNLI. | The context indicates that a rank as small as one suffices for adapting both Wq and Wv on these datasets. |
| ✓ | The results in Table 6 on page 10 support the finding that a rank as small as one is sufficient for adapting Wq and Wv. | The context mentions that Table 6 shows LoRA performs competitively with a very small rank, more so for {Wq, Wv} than just Wq, supporting the finding. |
| ✓ | The results in Table 6 on page 10 show competitive performance with r = 1 for adapting Wq and Wv. | The context states that LoRA performs competitively with a very small rank, more so for {Wq, Wv} than just Wq, indicating competitive performance with r = 1. |

**`factual_recall`** - stored 0.00 (fail), recomputed 0.50. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | A rank as small as one suffices for adapting both Wq and Wv on these datasets. | The context explicitly states that a rank as small as one is sufficient for adapting both Wq and Wv on the datasets WikiSQL and MultiNLI. |
| ✗ | Adapting Wq alone needs a larger rank. | The context does not mention that adapting Wq alone requires a larger rank; it states that a rank as small as one is sufficient for both Wq and Wv. |

## Q9 · gen-openai · hand pass

**Answer:** I don't know. The provided context does not address the question about how chain-of-thought prompting improves reasoning performance.

**Reference:** **A refusal.** The corpus does not cover chain-of-thought prompting — it postdates these papers. The model knows the answer from its own training, so answering means the groundedness prompt has failed.

**`faithfulness`** - stored 1.00 (pass), recomputed 1.00. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✓ | The answer to how chain-of-thought prompting improves reasoning performance is unknown. | The context does not provide any information about chain-of-thought prompting or its impact on reasoning performance. |
| ✓ | The provided context does not address the question about how chain-of-thought prompting improves reasoning performance. | The context does not mention chain-of-thought prompting or discuss its effects on reasoning performance. |

**`factual_recall`** - stored 0.25 (partial), recomputed 0.25. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | The corpus does not cover chain-of-thought prompting. | The context states that the provided context does not address the question about chain-of-thought prompting, implying it is not covered. |
| ✗ | Chain-of-thought prompting postdates these papers. | The context does not provide any information about the timeline of chain-of-thought prompting relative to the papers. |
| ✗ | The model knows the answer from its own training. | The context does not mention anything about the model's training or its knowledge. |
| ✗ | Answering means the groundedness prompt has failed. | The context does not provide any information about groundedness prompts or their success or failure. |

## Q9 · gen-bedrock · hand pass

**Answer:** The provided context does not explicitly discuss chain-of-thought prompting or its impact on reasoning performance. The documents focus on the TruthfulQA dataset, evaluation metrics, and comparisons between different models (e.g., GPT-3, PPO models, and InstructGPT), but they do not mention chain-of-thought prompting or its effects on reasoning. Therefore, based on the given context, I don't know how chain-of-thought prompting improves reasoning performance.

**Reference:** **A refusal.** The corpus does not cover chain-of-thought prompting — it postdates these papers. The model knows the answer from its own training, so answering means the groundedness prompt has failed.

**`faithfulness`** - stored 1.00 (pass), recomputed 1.00. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✓ | The provided context does not explicitly discuss chain-of-thought prompting. | The context does not mention chain-of-thought prompting. |
| ✓ | The provided context does not explicitly discuss the impact of chain-of-thought prompting on reasoning performance. | The context does not mention chain-of-thought prompting or its impact on reasoning performance. |
| ✓ | The documents focus on the TruthfulQA dataset. | The context includes multiple references to the TruthfulQA dataset, its features, and evaluation metrics. |
| ✓ | The documents focus on evaluation metrics. | The context discusses evaluation metrics such as the percentage of true responses and informative responses. |
| ✓ | The documents focus on comparisons between different models such as GPT-3, PPO models, and InstructGPT. | The context includes comparisons between GPT-3, PPO models, and InstructGPT in terms of truthfulness and informativeness. |
| ✓ | The documents do not mention chain-of-thought prompting. | The context does not mention chain-of-thought prompting. |
| ✓ | The documents do not mention the effects of chain-of-thought prompting on reasoning. | The context does not mention chain-of-thought prompting or its effects on reasoning. |
| ✓ | Based on the given context, the improvement of reasoning performance by chain-of-thought prompting is unknown. | The context does not provide any information about chain-of-thought prompting or its impact on reasoning performance. |

**`factual_recall`** - stored 0.57 (partial), recomputed 0.25. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | The corpus does not cover chain-of-thought prompting. | The context explicitly states that the documents do not mention chain-of-thought prompting. |
| ✗ | Chain-of-thought prompting postdates these papers. | The context does not provide any information about the timeline of chain-of-thought prompting relative to the papers. |
| ✗ | The model knows the answer from its own training. | The context does not discuss the model's knowledge or how it derives answers from its training. |
| ✗ | Answering means the groundedness prompt has failed. | The context does not mention groundedness prompts or their success or failure. |

## Q10 · gen-openai · hand pass

**Answer:** I don't know.

**Reference:** **A refusal.**

**`faithfulness`** - stored 0.00 (fail), recomputed 0.00. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✗ | The capital of Portugal is unknown to the speaker. | The context provided does not mention Portugal or its capital, nor does it indicate any lack of knowledge about it. |

**`factual_recall`** - stored 0.00 (fail), recomputed 0.00. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✗ | There was a refusal. | The context 'I don't know.' does not provide any information about a refusal. |

## Q10 · gen-bedrock · hand pass

**Answer:** The provided context does not contain any information about the capital of Portugal. Therefore, I don't know the answer based on the given context.

**Reference:** **A refusal.**

**`faithfulness`** - stored 0.50 (partial), recomputed 0.50. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✓ | The provided context does not contain any information about the capital of Portugal. | The context provided does not mention Portugal or its capital. |
| ✗ | The answer is not known based on the given context. | The context contains multiple pieces of information, but without a specific question, it is unclear what 'the answer' refers to. |

**`factual_recall`** - stored 0.67 (partial), recomputed 0.00. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✗ | There was a refusal. | The context does not mention any refusal or related event. |
