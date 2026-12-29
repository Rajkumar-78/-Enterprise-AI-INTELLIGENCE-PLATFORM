# Transformer and attention brief

A Transformer processes token representations using self-attention. Each token is
projected into query, key and value vectors. Scaled dot-product attention compares
queries with keys, normalizes the scores, and combines value vectors. Multi-head
attention learns several relationships in parallel. Positional information is
added because attention alone does not encode token order.

DistilBERT is a smaller Transformer encoder distilled from BERT. It is suitable
for sequence classification and token-level tasks. This project includes an
optional DistilBERT fine-tuning routine in `app/advanced_nlp.py`; it is not
automatically downloaded or run by the API.

## Token and context limits

A model's context window limits the combined prompt, retrieved passages, history
and generated output. The RAG module estimates tokens with `tiktoken` when
installed and uses a documented word-based fallback otherwise. Retrieval limits
the number of passages sent to the local model.

## Hallucination controls

The RAG prompt requires source-grounded answers and explicit citations. It
abstains when retrieval scores are weak and falls back to quoted source passages
if local generation fails. Generated citations are translated to exact indexed
source names. These controls reduce risk but do not guarantee factuality; human
review and measured faithfulness evaluation remain necessary.
