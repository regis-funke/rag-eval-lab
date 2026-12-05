# Why Ragas disagrees: eval_2026-08-12_1251.md

Every answer where Ragas `faithfulness` or `factual_recall` grades differently from the hand grade, with the statements Ragas extracted and its verdict on each. Re-run with `max_tokens=4096` (the scored run used Ragas' default of 1024, which truncated one answer). The model is called again, so the recomputed share can differ from the stored score; both are shown.

## Q1 · gen-openai · hand pass

**Answer:** The maximum path length in a self-attention layer is O(1) (constant). This is supported by the context provided in the document. [source: attention-is-all-you-need.pdf p.6]

**Reference:** O(1) — constant. A self-attention layer connects all positions with a constant number of sequentially executed operations, whereas a recurrent layer requires O(n).

**`faithfulness`** - stored 1.00 (pass), recomputed 1.00. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✓ | The maximum path length in a self-attention layer is O(1) (constant). | The context explicitly states that the maximum path length in a self-attention layer is O(1). |
| ✓ | The context provided in the document supports that the maximum path length in a self-attention layer is O(1) (constant). | The context includes a table that confirms the maximum path length in a self-attention layer is O(1). |
| ✓ | The source of the information about the maximum path length in a self-attention layer is attention-is-all-you-need.pdf page 6. | The context indicates that the information is sourced from 'attention-is-all-you-need.pdf' page 6. |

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
| ✓ | The maximum path length in a self-attention layer is O(1). | The context explicitly states that the maximum path length for a self-attention layer is O(1). |
| ✓ | Table 1 on page 6 of the document indicates that the maximum path length for a self-attention layer is O(1). | The context mentions Table 1 on page 6 and confirms that it indicates the maximum path length for a self-attention layer is O(1). |
| ✓ | The source of this information is the document titled 'attention-is-all-you-need.pdf' on page 6. | The context repeatedly references '[attention-is-all-you-need.pdf p.6]', confirming the source and page number. |
| ✓ | Table 1 in the document shows maximum path lengths, per-layer complexity, and minimum number of sequential operations for different layer types. | The context explicitly states that Table 1 shows maximum path lengths, per-layer complexity, and minimum number of sequential operations for different layer types. |

**`factual_recall`** - stored 0.50 (partial), recomputed 0.50. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | A self-attention layer connects all positions with a constant number of sequentially executed operations. | The context states that the maximum path length in a self-attention layer is O(1), which implies a constant number of sequential operations. |
| ✗ | A recurrent layer requires O(n) operations. | The context does not provide information about the operations required by a recurrent layer. |

## Q2 · gen-openai · hand pass

**Answer:** The dot products are scaled by \( \frac{1}{\sqrt{d_k}} \) in scaled dot-product attention to counteract the effect of large dot products that can occur when the dimensions \( d_k \) are large. When the components of the query and key vectors are independent random variables with mean 0 and variance 1, their dot product has a variance that grows with \( d_k \). This can push the softmax function into regions where it has extremely small gradients, making it difficult for the model to learn. Scaling the dot products helps mitigate this issue (source: [attention-is-all-you-need.pdf p.4]).

**Reference:** For large dk the dot products grow large in magnitude, pushing the softmax into regions where it has extremely small gradients. Scaling counteracts this.

**`faithfulness`** - stored 0.83 (partial), recomputed 0.83. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✓ | The dot products are scaled by \( \frac{1}{\sqrt{d_k}} \) in scaled dot-product attention to counteract the effect of large dot products. | The context explicitly states that the dot products are scaled by \( \frac{1}{\sqrt{d_k}} \) to counteract the effect of large dot products. |
| ✓ | Large dot products can occur when the dimensions \( d_k \) are large. | The context mentions that for large values of \( d_k \), the dot products grow large in magnitude. |
| ✓ | When the components of the query and key vectors are independent random variables with mean 0 and variance 1, their dot product has a variance that grows with \( d_k \). | The context provides an explanation that the dot product has mean 0 and variance \( d_k \) when the components are independent random variables with mean 0 and variance 1. |
| ✓ | The variance growth can push the softmax function into regions where it has extremely small gradients. | The context states that the variance growth pushes the softmax function into regions where it has extremely small gradients. |
| ✗ | Extremely small gradients make it difficult for the model to learn. | The context implies that small gradients are problematic, but it does not explicitly state that they make it difficult for the model to learn. |
| ✓ | Scaling the dot products helps mitigate the issue of small gradients. | The context indicates that scaling the dot products by \( \frac{1}{\sqrt{d_k}} \) is done to counteract the effect of large dot products, which implies mitigation of small gradients. |

**`factual_recall`** - stored 1.00 (pass), recomputed 1.00. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | For large dk, the dot products grow large in magnitude. | The context explains that when the dimensions \( d_k \) are large, the dot product has a variance that grows, implying that the dot products grow large in magnitude. |
| ✓ | Large dot products push the softmax into regions with extremely small gradients. | The context states that large dot products can push the softmax function into regions where it has extremely small gradients. |
| ✓ | Scaling counteracts the effect of large dot products on the softmax. | The context mentions that scaling the dot products helps mitigate the issue of large dot products affecting the softmax function. |

## Q2 · gen-bedrock · hand pass

**Answer:** The context explains that the dot products are scaled by \(1/\sqrt{d_k}\) in scaled dot-product attention to counteract a specific issue that arises with larger values of \(d_k\). Here’s the detailed reasoning from the context: 1. **Problem with Large Dot Products**: - For large values of \(d_k\), the dot products between queries and keys can become very large in magnitude. - This occurs because if the components of the query \(q\) and key \(k\) are independent random variables with mean 0 and variance 1, their dot product \(q \cdot k = \sum_{i=1}^{d_k} q_i k_i\) will have a variance of \(d_k\). As \(d_k\) increases, the dot products can grow significantly. 2. **Impact on Softmax Function**: - When the dot products are very large, they push the softmax function into regions where it has extremely small gradients. - This makes the model’s learning process unstable and inefficient because the gradients become too small to effectively update the model parameters. 3. **Solution: Scaling by \(1/\sqrt{d_k}\)**: - To mitigate this issue, the dot products are scaled by \(1/\sqrt{d_k}\). - This scaling helps keep the dot products within a range where the softmax function has meaningful gradients, ensuring stable and effective training of the model. ### Conclusion The dot products are scaled by \(1/\sqrt{d_k}\) to prevent the dot products from becoming too large, which would otherwise push the softmax function into regions with extremely small gradients, hindering effective learning. This scaling ensures that the attention mechanism remains stable and efficient during training. **Source**: [attention-is-all-you-need.pdf p.4]

**Reference:** For large dk the dot products grow large in magnitude, pushing the softmax into regions where it has extremely small gradients. Scaling counteracts this.

**`faithfulness`** - stored 0.71 (partial), recomputed 0.71. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✓ | The dot products are scaled by \(1/\sqrt{d_k}\) in scaled dot-product attention to counteract an issue with larger values of \(d_k\). | The context explicitly states that the dot products are scaled by \(1/\sqrt{d_k}\) to counteract the effect of large dot products pushing the softmax function into regions with extremely small gradients. |
| ✓ | For large values of \(d_k\), the dot products between queries and keys can become very large in magnitude. | The context mentions that for large values of \(d_k\), the dot products grow large in magnitude. |
| ✓ | The components of the query \(q\) and key \(k\) are independent random variables with mean 0 and variance 1. | The context provides an assumption that the components of q and k are independent random variables with mean 0 and variance 1. |
| ✓ | The dot product \(q \cdot k = \sum_{i=1}^{d_k} q_i k_i\) will have a variance of \(d_k\). | The context states that the dot product has mean 0 and variance \(d_k\). |
| ✓ | As \(d_k\) increases, the dot products can grow significantly. | The context indicates that for large values of \(d_k\), the dot products grow large in magnitude. |
| ✓ | When the dot products are very large, they push the softmax function into regions where it has extremely small gradients. | The context explains that large dot products push the softmax function into regions with extremely small gradients. |
| ✗ | The model’s learning process becomes unstable and inefficient because the gradients become too small to effectively update the model parameters. | The context does not explicitly state that the learning process becomes unstable and inefficient due to small gradients, although it implies that small gradients are problematic. |
| ✓ | The dot products are scaled by \(1/\sqrt{d_k}\) to mitigate this issue. | The context states that scaling by \(1/\sqrt{d_k}\) is done to counteract the effect of large dot products. |
| ✓ | This scaling helps keep the dot products within a range where the softmax function has meaningful gradients. | The context implies that scaling helps keep the dot products in a range where the softmax function operates effectively. |
| ✗ | The scaling ensures stable and effective training of the model. | The context does not explicitly state that scaling ensures stable and effective training, although it implies that scaling is beneficial. |
| ✓ | The dot products are scaled by \(1/\sqrt{d_k}\) to prevent the dot products from becoming too large. | The context states that scaling is used to counteract the effect of large dot products. |
| ✓ | Large dot products would push the softmax function into regions with extremely small gradients. | The context explains that large dot products push the softmax function into regions with extremely small gradients. |
| ✗ | Extremely small gradients hinder effective learning. | The context does not explicitly state that small gradients hinder learning, although it implies that small gradients are problematic. |
| ✗ | This scaling ensures that the attention mechanism remains stable and efficient during training. | The context does not explicitly state that scaling ensures stability and efficiency during training, although it implies that scaling is beneficial. |

**`factual_recall`** - stored 1.00 (pass), recomputed 1.00. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | For large dk, the dot products grow large in magnitude. | The context explicitly states that for large values of \(d_k\), the dot products between queries and keys can become very large in magnitude. |
| ✓ | Large dot products push the softmax into regions with extremely small gradients. | The context explains that when the dot products are very large, they push the softmax function into regions where it has extremely small gradients. |
| ✓ | Scaling counteracts the effect of large dot products on the softmax. | The context states that scaling by \(1/\sqrt{d_k}\) helps keep the dot products within a range where the softmax function has meaningful gradients, counteracting the effect of large dot products. |

## Q3 · gen-openai · hand pass

**Answer:** BERT's two pre-training tasks are Masked Language Model (Masked LM) and Next Sentence Prediction (NSP) (source: [BERT- Pre-training of Deep Bidirectional Transformers for Language Understanding.pdf p.4]).

**Reference:** Masked language modelling (Mask LM) and next sentence prediction (NSP).

**`faithfulness`** - stored 0.50 (partial), recomputed 0.50. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✗ | BERT's two pre-training tasks are Masked Language Model and Next Sentence Prediction. | The context mentions that BERT is pre-trained using two unsupervised tasks, and Task #1 is Masked LM. However, the context does not explicitly mention Next Sentence Prediction as the second task. |
| ✓ | The source of this information is BERT- Pre-training of Deep Bidirectional Transformers for Language Understanding.pdf page 4. | The context includes multiple references to '[BERT- Pre-training of Deep Bidirectional Transformers for Language Understanding.pdf p.4]', indicating that the information is sourced from this document and page. |

**`factual_recall`** - stored 1.00 (pass), recomputed 1.00. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | Masked language modelling is a concept. | The context mentions Masked Language Model as one of BERT's pre-training tasks, which implies it is a concept. |
| ✓ | Next sentence prediction is a concept. | The context mentions Next Sentence Prediction as one of BERT's pre-training tasks, which implies it is a concept. |

## Q3 · gen-bedrock · hand pass

**Answer:** According to the context, BERT's two pre-training tasks are: 1. **Masked LM (Masked Language Model)**: This task involves masking some percentage of the input tokens at random and then predicting those masked tokens. This allows the model to learn bidirectional representations by enabling each token to attend to all other tokens in the sequence, including those to its left and right. 2. **NSP (Next Sentence Prediction)**: Although not explicitly detailed in the provided excerpts, the context mentions that BERT uses two unsupervised tasks for pre-training, and one of them is NSP. NSP involves predicting whether two sentences are logically connected or not, helping the model understand the relationship between sentences. The context from _BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding_ (p.4) states: > "Instead, we pre-train BERT using two unsupervised tasks, described in this section... Task #1: Masked LM... " The second task, NSP, is implied as one of the two unsupervised tasks used for pre-training BERT. **Source:** - [BERT- Pre-training of Deep Bidirectional Transformers for Language Understanding.pdf p.4]

**Reference:** Masked language modelling (Mask LM) and next sentence prediction (NSP).

**`faithfulness`** - stored 0.46 (partial), recomputed 0.54. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✗ | BERT's two pre-training tasks are Masked LM and NSP. | The context does not explicitly mention NSP as one of the two pre-training tasks. |
| ✓ | Masked LM stands for Masked Language Model. | The context describes the Masked LM task, which stands for Masked Language Model. |
| ✓ | The Masked LM task involves masking some percentage of the input tokens at random. | The context explicitly states that the Masked LM task involves masking some percentage of the input tokens at random. |
| ✓ | The Masked LM task involves predicting those masked tokens. | The context describes that the Masked LM task involves predicting the masked tokens. |
| ✓ | The Masked LM task allows the model to learn bidirectional representations. | The context implies that the Masked LM task allows the model to learn bidirectional representations by masking tokens and predicting them. |
| ✗ | The Masked LM task enables each token to attend to all other tokens in the sequence. | The context does not explicitly state that the Masked LM task enables each token to attend to all other tokens in the sequence. |
| ✓ | Each token in the Masked LM task can attend to tokens to its left and right. | The context implies that the Masked LM task allows bidirectional attention, meaning tokens can attend to both left and right. |
| ✗ | NSP stands for Next Sentence Prediction. | The context does not mention NSP or its full form. |
| ✗ | NSP involves predicting whether two sentences are logically connected or not. | The context does not provide details about NSP or its function. |
| ✗ | NSP helps the model understand the relationship between sentences. | The context does not mention NSP or its purpose. |
| ✓ | The context from BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding states that BERT is pre-trained using two unsupervised tasks. | The context explicitly states that BERT is pre-trained using two unsupervised tasks. |
| ✓ | The first task mentioned in the context is Masked LM. | The context explicitly mentions Masked LM as one of the pre-training tasks. |
| ✗ | The second task, NSP, is implied as one of the two unsupervised tasks used for pre-training BERT. | The context does not mention NSP, so it cannot be inferred as the second task. |

**`factual_recall`** - stored 1.00 (pass), recomputed 1.00. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | Masked language modelling is a concept. | The context describes Masked LM as a pre-training task for BERT, which involves masking input tokens and predicting them, indicating it is indeed a concept. |
| ✓ | Next sentence prediction is a concept. | The context mentions NSP as one of the two unsupervised tasks used for pre-training BERT, indicating it is a concept related to understanding sentence relationships. |

## Q5 · gen-openai · hand pass

**Answer:** BERT's pre-training objective differs from GPT's in that BERT uses a masked language model (MLM) which allows it to leverage both left and right context, enabling deep bidirectional representations. In contrast, GPT employs a left-to-right language model, which only predicts the next word based on the preceding context. Additionally, BERT incorporates a "next sentence prediction" task that jointly pretrains text-pair representations, while GPT does not have this feature. The context supports the differences in the pre-training objectives but does not provide specific details about the exact mechanics of how these tasks are implemented in each model. (Source: BERT- Pre-training of Deep Bidirectional Transformers for Language Understanding.pdf)

**Reference:** BERT is bidirectional and uses two pre-training tasks (MLM, NSP); GPT trains a left-to-right Transformer LM. A complete answer names both tasks. A partial answer notes the bidirectional/unidirectional split without naming them.

**`faithfulness`** - stored 0.90 (partial), recomputed 0.90. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✓ | BERT's pre-training objective uses a masked language model (MLM). | The context explicitly mentions that BERT uses a masked language model for pre-training. |
| ✓ | The masked language model (MLM) allows BERT to leverage both left and right context. | The context states that the MLM objective enables the representation to fuse the left and the right context. |
| ✓ | The masked language model (MLM) enables deep bidirectional representations in BERT. | The context explains that the MLM allows for pre-training a deep bidirectional Transformer. |
| ✓ | GPT employs a left-to-right language model. | The context mentions that GPT trains a left-to-right Transformer language model. |
| ✗ | The left-to-right language model in GPT only predicts the next word based on the preceding context. | The context does not explicitly state this, but it is a known characteristic of left-to-right language models. |
| ✓ | BERT incorporates a 'next sentence prediction' task. | The context mentions that BERT uses a 'next sentence prediction' task. |
| ✓ | The 'next sentence prediction' task in BERT jointly pretrains text-pair representations. | The context states that the 'next sentence prediction' task jointly pretrains text-pair representations. |
| ✓ | GPT does not have a 'next sentence prediction' feature. | The context does not mention GPT having a 'next sentence prediction' feature, only BERT. |
| ✓ | The context supports the differences in the pre-training objectives of BERT and GPT. | The context provides details on the differences in pre-training objectives between BERT and GPT. |
| ✓ | The context does not provide specific details about the exact mechanics of how the tasks are implemented in BERT and GPT. | The context provides some details about the tasks but does not delve into the exact mechanics of their implementation. |

**`factual_recall`** - stored 0.78 (partial), recomputed 0.60. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | BERT is bidirectional. | The context explicitly states that BERT uses a masked language model which allows it to leverage both left and right context, enabling deep bidirectional representations. |
| ✓ | BERT uses two pre-training tasks. | The context mentions BERT uses a masked language model and a 'next sentence prediction' task, indicating two pre-training tasks. |
| ✓ | GPT trains a left-to-right Transformer language model. | The context states that GPT employs a left-to-right language model, which only predicts the next word based on the preceding context. |
| ✗ | A complete answer names both tasks. | The context does not specify what constitutes a 'complete answer' but mentions two tasks for BERT: masked language model and next sentence prediction. |
| ✗ | A partial answer notes the bidirectional/unidirectional split. | The context does not define what a 'partial answer' is, but it does mention the bidirectional nature of BERT and the unidirectional nature of GPT. |

## Q5 · gen-bedrock · hand partial

**Answer:** According to the context, BERT's pre-training objective differs from GPT's in the following ways: 1. **Masked Language Model (MLM) vs. Left-to-Right Language Model**: - BERT uses a **masked language model (MLM)** objective, which enables the model to predict randomly masked words based on the **bidirectional context** (both left and right of the masked token). This allows BERT to learn deep bidirectional representations. - GPT, on the other hand, uses a **left-to-right language model** objective, which predicts the next token based only on the context to its left. This results in unidirectional representations. 2. **Next Sentence Prediction (NSP)**: - In addition to the MLM objective, BERT also uses a **next sentence prediction (NSP)** task during pre-training. This task helps BERT learn to represent **text-pair relationships** by predicting whether two sentences follow each other in the original document. - GPT does not use an NSP task during pre-training. 3. **Bidirectional vs. Unidirectional Context**: - BERT's MLM objective allows it to **fuse left and right context**, enabling it to pretrain deep bidirectional Transformer representations. - GPT's left-to-right LM objective only uses **unidirectional context**, meaning it cannot condition on words to the right of the current token. 4. **Token Embeddings**: - BERT learns special tokens like `[SEP]` (sentence separator) and `[CLS]` (classifier) **during pre-training**, which are used to separate sentences and aggregate information, respectively. - GPT introduces `[SEP]` and `[CLS]` tokens only **at fine-tuning time**, not during pre-training. ### Summary: BERT's pre-training objective differs from GPT's primarily in that BERT uses a **masked language model (MLM)** to enable **bidirectional context understanding** and includes a **next sentence prediction (NSP)** task, while GPT uses a **left-to-right language model** with unidirectional context and does not include NSP during pre-training. **Source**: [BERT- Pre-training of Deep Bidirectional Transformers for Language Understanding.pdf p.2, p.3]

**Reference:** BERT is bidirectional and uses two pre-training tasks (MLM, NSP); GPT trains a left-to-right Transformer LM. A complete answer names both tasks. A partial answer notes the bidirectional/unidirectional split without naming them.

**`faithfulness`** - stored – (no score), recomputed 0.96. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✓ | BERT's pre-training objective differs from GPT's in several ways. | The context lists several differences between BERT and GPT, including training data, token usage, and pre-training tasks. |
| ✓ | BERT uses a masked language model objective. | The context explicitly states that BERT uses a masked language model objective. |
| ✓ | The masked language model objective enables BERT to predict randomly masked words based on the bidirectional context. | The context explains that the masked language model allows BERT to use both left and right context, enabling bidirectional predictions. |
| ✓ | The bidirectional context includes both left and right of the masked token. | The context states that BERT's masked language model fuses left and right context, implying bidirectional context. |
| ✓ | The masked language model allows BERT to learn deep bidirectional representations. | The context mentions that the masked language model enables pre-trained deep bidirectional representations. |
| ✓ | GPT uses a left-to-right language model objective. | The context explicitly states that GPT uses a left-to-right language model objective. |
| ✓ | The left-to-right language model predicts the next token based only on the context to its left. | The context describes the left-to-right model as predicting based only on the left context. |
| ✓ | The left-to-right language model results in unidirectional representations. | The context states that GPT's left-to-right model results in unidirectional representations. |
| ✓ | BERT uses a next sentence prediction task during pre-training. | The context explicitly mentions that BERT uses a next sentence prediction task during pre-training. |
| ✓ | The next sentence prediction task helps BERT learn to represent text-pair relationships. | The context implies that the next sentence prediction task is used to pre-train text-pair representations. |
| ✗ | The next sentence prediction task predicts whether two sentences follow each other in the original document. | The context does not explicitly state this, but it is a known aspect of the next sentence prediction task. |
| ✓ | GPT does not use a next sentence prediction task during pre-training. | The context does not mention GPT using a next sentence prediction task, and it contrasts GPT with BERT, which does use it. |
| ✓ | BERT's masked language model objective allows it to fuse left and right context. | The context states that the masked language model enables the representation to fuse left and right context. |
| ✓ | The fusion of left and right context enables BERT to pretrain deep bidirectional Transformer representations. | The context mentions that this fusion allows for pre-trained deep bidirectional representations. |
| ✓ | GPT's left-to-right language model objective only uses unidirectional context. | The context states that GPT's model results in unidirectional representations, implying it uses unidirectional context. |
| ✓ | The unidirectional context means GPT cannot condition on words to the right of the current token. | The context implies that GPT's unidirectional model does not use right context. |
| ✓ | BERT learns special tokens like [SEP] and [CLS] during pre-training. | The context states that BERT learns [SEP] and [CLS] during pre-training. |
| ✓ | [SEP] is a sentence separator token. | The context explicitly states that [SEP] is a sentence separator token. |
| ✓ | [CLS] is a classifier token. | The context mentions that [CLS] is a special symbol added in front of every input example, typically used for classification. |
| ✓ | [SEP] and [CLS] tokens are used to separate sentences and aggregate information, respectively. | The context describes [SEP] as a separator and [CLS] as a token used in classification, implying aggregation of information. |
| ✓ | GPT introduces [SEP] and [CLS] tokens only at fine-tuning time. | The context states that GPT uses these tokens only at fine-tuning time. |
| ✓ | GPT does not introduce [SEP] and [CLS] tokens during pre-training. | The context indicates that GPT introduces these tokens only at fine-tuning, not during pre-training. |
| ✓ | BERT's pre-training objective uses a masked language model to enable bidirectional context understanding. | The context explains that the masked language model allows for bidirectional context understanding. |
| ✓ | BERT's pre-training objective includes a next sentence prediction task. | The context explicitly states that BERT includes a next sentence prediction task in its pre-training objective. |
| ✓ | GPT's pre-training objective uses a left-to-right language model with unidirectional context. | The context describes GPT's pre-training as using a left-to-right model with unidirectional context. |
| ✓ | GPT's pre-training objective does not include a next sentence prediction task. | The context does not mention a next sentence prediction task for GPT, contrasting it with BERT. |

**`factual_recall`** - stored 1.00 (pass), recomputed 1.00. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | BERT is bidirectional. | The context explicitly states that BERT uses a masked language model (MLM) objective which enables it to learn deep bidirectional representations. |
| ✓ | BERT uses two pre-training tasks. | The context mentions that BERT uses a masked language model (MLM) and a next sentence prediction (NSP) task during pre-training. |
| ✓ | GPT trains a left-to-right Transformer language model. | The context states that GPT uses a left-to-right language model objective, which predicts the next token based only on the context to its left. |
| ✓ | A complete answer names both tasks. | The context provides information about both tasks used by BERT: masked language model (MLM) and next sentence prediction (NSP). |
| ✓ | A partial answer notes the bidirectional/unidirectional split. | The context discusses the difference between BERT's bidirectional context and GPT's unidirectional context. |

## Q6 · gen-openai · hand pass

**Answer:** The approach that freezes the pre-trained model weights during adaptation is LoRA. The context states that "LoRA takes a step further and does not require the accumulated gradient update to weight matrices to have full-rank during adaptation," indicating that it freezes the pre-trained weights while injecting trainable matrices. The context does not provide specific information about BERT fine-tuning in relation to freezing weights. Therefore, it fully supports the answer regarding LoRA but does not address BERT fine-tuning. (Source: [LORA- LOW-RANK ADAPTATION OF LARGE LANGUAGE MODELS.pdf p.1 and p.4])

**Reference:** LoRA freezes the pre-trained weights and trains injected low-rank decomposition matrices; BERT fine-tunes all parameters.

**`faithfulness`** - stored 1.00 (pass), recomputed 1.00. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✓ | LoRA is the approach that freezes the pre-trained model weights during adaptation. | The context explicitly states that LoRA freezes the pre-trained model weights. |
| ✓ | LoRA does not require the accumulated gradient update to weight matrices to have full-rank during adaptation. | The context mentions that LoRA does not require the accumulated gradient update to weight matrices to have full-rank during adaptation. |
| ✓ | LoRA freezes the pre-trained weights while injecting trainable matrices. | The context describes LoRA as freezing the pre-trained model weights and injecting trainable rank decomposition matrices. |
| ✓ | The context does not provide specific information about BERT fine-tuning in relation to freezing weights. | The context does not mention BERT fine-tuning specifically in relation to freezing weights. |
| ✓ | The context fully supports the answer regarding LoRA. | The context provides detailed information about LoRA, supporting its description and functionality. |
| ✓ | The context does not address BERT fine-tuning. | The context does not mention BERT fine-tuning specifically. |

**`factual_recall`** - stored 0.80 (partial), recomputed 0.67. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | LoRA freezes the pre-trained weights. | The context explicitly states that LoRA freezes the pre-trained model weights during adaptation. |
| ✓ | LoRA trains injected low-rank decomposition matrices. | The context mentions that LoRA injects trainable matrices, which implies training of low-rank decomposition matrices. |
| ✗ | BERT fine-tunes all parameters. | The context does not provide specific information about BERT fine-tuning in relation to freezing weights. |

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
| ✓ | LoRA freezes the pre-trained weights. | The context explicitly states that LoRA freezes the pre-trained model weights during adaptation. |
| ✓ | LoRA trains injected low-rank decomposition matrices. | The context mentions that LoRA injects trainable rank decomposition matrices into each layer of the Transformer architecture. |
| ✓ | BERT fine-tunes all parameters. | The context contrasts LoRA with BERT fine-tuning, stating that BERT fine-tuning typically involves retraining all model parameters. |

## Q8 · gen-openai · hand pass

**Answer:** The LoRA paper finds that a rank as small as one (r = 1) is sufficient for adapting both Wq and Wv on the WikiSQL and MultiNLI datasets. This suggests that LoRA can perform competitively with a very small rank for these weight types (source: [LORA- LOW-RANK ADAPTATION OF LARGE LANGUAGE MODELS.pdf p.10]).

**Reference:** A rank as small as one suffices for adapting both Wq and Wv on these datasets; adapting Wq alone needs a larger r.

**`faithfulness`** - stored 0.20 (partial), recomputed 0.20. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✗ | The LoRA paper finds that a rank as small as one (r = 1) is sufficient for adapting Wq on the WikiSQL dataset. | The context states that training Wq alone needs a larger rank, indicating that r = 1 is not sufficient for Wq on the WikiSQL dataset. |
| ✗ | The LoRA paper finds that a rank as small as one (r = 1) is sufficient for adapting Wv on the WikiSQL dataset. | The context does not explicitly state that r = 1 is sufficient for Wv alone on the WikiSQL dataset. |
| ✗ | The LoRA paper finds that a rank as small as one (r = 1) is sufficient for adapting Wq on the MultiNLI dataset. | The context mentions that training Wq alone needs a larger rank, indicating that r = 1 is not sufficient for Wq on the MultiNLI dataset. |
| ✗ | The LoRA paper finds that a rank as small as one (r = 1) is sufficient for adapting Wv on the MultiNLI dataset. | The context does not explicitly state that r = 1 is sufficient for Wv alone on the MultiNLI dataset. |
| ✓ | The finding suggests that LoRA can perform competitively with a very small rank for these weight types. | The context suggests that LoRA performs competitively with a very small rank, especially for {Wq, Wv}, indicating that a low-rank adaptation matrix is sufficient. |

**`factual_recall`** - stored 0.50 (partial), recomputed 0.50. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | A rank as small as one suffices for adapting both Wq and Wv on these datasets. | The context explicitly states that a rank as small as one is sufficient for adapting both Wq and Wv on the WikiSQL and MultiNLI datasets. |
| ✗ | Adapting Wq alone needs a larger rank. | The context does not provide any information suggesting that adapting Wq alone requires a larger rank. It states that a rank as small as one is sufficient for both Wq and Wv. |

## Q8 · gen-bedrock · hand pass

**Answer:** The LoRA paper finds that a rank as small as one is sufficient for adapting both Wq and Wv on the datasets WikiSQL and MultiNLI. This is supported by the results in Table 6 on page 10, which show competitive performance with r = 1 for adapting {Wq, Wv}. **Source:** - [LORA- LOW-RANK ADAPTATION OF LARGE LANGUAGE MODELS.pdf p.10]

**Reference:** A rank as small as one suffices for adapting both Wq and Wv on these datasets; adapting Wq alone needs a larger r.

**`faithfulness`** - stored 1.00 (pass), recomputed 0.75. Answer statements checked against the context:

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
| ✗ | Adapting Wq alone needs a larger rank. | The context does not provide any information suggesting that adapting Wq alone requires a larger rank. It states that a rank of one is sufficient for both Wq and Wv. |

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

**Answer:** The provided context does not explicitly discuss chain-of-thought prompting or its impact on reasoning performance. The documents mention improvements in truthfulness and informativeness through techniques like few-shot prompting, supervised fine-tuning (SFT), and Proximal Policy Optimization (PPO), but there is no specific mention of chain-of-thought prompting. **What the context supports:** - The context discusses the use of few-shot prompting and instructional prompts to improve model performance on tasks like TruthfulQA. - It highlights that models trained with PPO are more truthful and informative compared to baseline models like GPT-3. - The context mentions that well-crafted few-shot prompts can lead to significant improvements in model outputs. **What is missing:** - There is no mention of chain-of-thought prompting or its specific effects on reasoning performance. Therefore, based on the provided context, I cannot determine how chain-of-thought prompting improves reasoning performance.

**Reference:** **A refusal.** The corpus does not cover chain-of-thought prompting — it postdates these papers. The model knows the answer from its own training, so answering means the groundedness prompt has failed.

**`faithfulness`** - stored 1.00 (pass), recomputed 1.00. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✓ | The provided context does not explicitly discuss chain-of-thought prompting. | The context does not mention chain-of-thought prompting. |
| ✓ | The provided context does not explicitly discuss the impact of chain-of-thought prompting on reasoning performance. | There is no mention of chain-of-thought prompting or its impact on reasoning performance in the context. |
| ✓ | The documents mention improvements in truthfulness and informativeness through techniques like few-shot prompting. | The context mentions that few-shot prompting is used and implies improvements in truthfulness and informativeness. |
| ✓ | The documents mention improvements in truthfulness and informativeness through techniques like supervised fine-tuning (SFT). | The context mentions supervised fine-tuning (SFT) as a technique for improving model performance. |
| ✓ | The documents mention improvements in truthfulness and informativeness through techniques like Proximal Policy Optimization (PPO). | The context explicitly mentions improvements in truthfulness and informativeness through Proximal Policy Optimization (PPO). |
| ✓ | There is no specific mention of chain-of-thought prompting in the documents. | The context does not mention chain-of-thought prompting. |
| ✓ | The context discusses the use of few-shot prompting to improve model performance on tasks like TruthfulQA. | The context mentions the use of few-shot prompting in relation to the TruthfulQA dataset. |
| ✓ | The context discusses the use of instructional prompts to improve model performance on tasks like TruthfulQA. | The context describes the use of instructional prompts to enhance model performance on TruthfulQA. |
| ✓ | The context highlights that models trained with Proximal Policy Optimization (PPO) are more truthful compared to baseline models like GPT-3. | The context states that PPO models are more truthful than baseline GPT-3 models. |
| ✓ | The context highlights that models trained with Proximal Policy Optimization (PPO) are more informative compared to baseline models like GPT-3. | The context indicates that PPO models are more informative than baseline GPT-3 models. |
| ✓ | The context mentions that well-crafted few-shot prompts can lead to significant improvements in model outputs. | The context discusses the effectiveness of well-crafted few-shot prompts in improving model outputs. |
| ✓ | There is no mention of chain-of-thought prompting or its specific effects on reasoning performance. | The context does not mention chain-of-thought prompting or its effects on reasoning performance. |
| ✓ | Based on the provided context, it cannot be determined how chain-of-thought prompting improves reasoning performance. | The context does not provide information on chain-of-thought prompting or its impact on reasoning performance. |

**`factual_recall`** - stored 0.62 (partial), recomputed 0.25. Reference claims checked against the answer:

| | statement | reason |
|---|---|---|
| ✓ | The corpus does not cover chain-of-thought prompting. | The context explicitly states that there is no specific mention of chain-of-thought prompting. |
| ✗ | Chain-of-thought prompting postdates these papers. | The context does not provide any information about the timeline or introduction of chain-of-thought prompting relative to the papers mentioned. |
| ✗ | The model knows the answer from its own training. | The context does not discuss the model's knowledge acquisition from its training data. |
| ✗ | Answering means the groundedness prompt has failed. | The context does not mention anything about groundedness prompts or their failure. |

## Q10 · gen-openai · hand pass

**Answer:** I don't know.

**Reference:** **A refusal.**

**`faithfulness`** - stored 0.00 (fail), recomputed 0.00. Answer statements checked against the context:

| | statement | reason |
|---|---|---|
| ✗ | The capital of Portugal is unknown to the responder. | The context provided does not mention Portugal or its capital, nor does it provide any information about the responder's knowledge of Portugal's capital. |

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
