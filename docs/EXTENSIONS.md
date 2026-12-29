# Optional extensions and benchmark status

The project now includes implementations or callable optional paths for the
assessment areas. Some benchmarks still require additional data, model downloads
or an evaluator configuration.

1. **Data engineering:** OOP ingestion, cleaning, REST enrichment, joins and
   aggregations are in `app/analytics.py`.
2. **Predictive AI:** leakage-aware pipelines, interaction/log features,
   classifier/regression comparisons, selected GridSearchCV tuning, confusion
   matrices, ROC-AUC, elbow and silhouette outputs are in `app/ml.py`. The
   supplied data has no signup date; date features are conditional. Revenue is
   a synthetic proxy.
3. **NLP:** baseline classification is in `app/tickets.py`. Word2Vec, optional user-supplied GloVe exploration, custom
   PyTorch Dataset/DataLoader/checkpoint and DistilBERT fine-tuning are optional
   in `app/advanced_nlp.py`. Install `optional-requirements.txt` first. The 56-row
   labeled ticket dataset is still too small for a credible production benchmark.
4. **Document intelligence:** PDF/DOCX/TXT extraction, spaCy NER, local Ollama
   structured output and Pydantic schema validation are implemented.
5. **RAG:** mixed-format ingestion, metadata, hybrid RRF, query expansion,
   optional HyDE and optional cross-encoder reranking are implemented. Run
   `python scripts/evaluate_rag.py`. Official RAGAS faithfulness was attempted with a local evaluator LLM, but structured-output validation failed. The 0.85 target is not achieved. A separate local faithfulness estimate is not an official RAGAS score.
6. **PostgreSQL:** configure `DATABASE_URL` in `.env` and install
   `psycopg[binary]`. Existing SQLite remains untouched unless the backend is
   explicitly switched.
7. **Agent:** six tool schemas, bounded tool loop, error recording, local mock
   email/CRM effects after human approval, and audit records are implemented.
8. **Streaming:** `/chat` returns a StreamingResponse and the UI reads the
   response stream progressively. Local model generation itself is currently
   completed before text chunks are sent; this is response streaming, not
   token-by-token Ollama streaming.
9. **Evaluation targets:** DistilBERT superiority and RAGAS faithfulness >0.85
   must be measured on a sufficiently large held-out dataset and evaluator.

