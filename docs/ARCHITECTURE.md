# Architecture and design notes

## Runtime request flow
Browser UI -> FastAPI -> API-key and per-user rate-limit dependency -> input and
prompt checks -> task module -> persistence/audit. Local inference uses Ollama.
The default persistence backend remains SQLite so existing local databases are
preserved. Set `DATABASE_URL` and install `psycopg[binary]` to use PostgreSQL.

## Data engineering
`DataIngestionPipeline` supports CSV, Excel and JSON, duplicate/null cleaning,
REST GET enrichment with timeout/status/retry handling, inner/left/right/outer
joins and grouped aggregations. EDA writes five charts, join outputs, aggregation
CSV and an ingestion report. The REST helper is opt-in and is not called by the
offline EDA script.

## ML leakage controls
Train/test split occurs before model fitting. Feature engineering, imputation,
scaling and encoding live inside sklearn pipelines. GridSearchCV tunes selected
classifiers using only training rows. The revenue target is a synthetic proxy,
not observed transaction revenue. The supplied customer data has no signup date;
date features are created only if a date column is added.

## NLP
The default ticket classifier is a TF-IDF + Logistic Regression baseline.
Optional routines demonstrate Word2Vec, a custom PyTorch Dataset/DataLoader and
saved state_dict checkpoint, and DistilBERT fine-tuning. The provided ticket
dataset has only six labeled records, so advanced training results must not be
represented as robust benchmark results.

## RAG
The indexer reads TXT, PDF, DOCX, CSV and JSON, stores source/page-or-chunk,
section, modified time and document type, and removes exact repeated policy
bodies while retaining source aliases. Retrieval combines local Ollama embeddings
(or TF-IDF fallback), BM25 and RRF (k=60). Query expansion and optional HyDE are
available. Cross-encoder reranking is enabled by setting `RERANKER_MODEL` and
installing `sentence-transformers`. Answers use local Ollama with source context
and extractive fallback. `scripts/evaluate_rag.py` reports retrieval metrics.
RAGAS faithfulness >0.85 is an acceptance target, not a claimed result.

## Agent and safety
The agent registers six JSON-schema tool definitions: sales query, knowledge
search, customer/ticket analysis, read-only external API lookup, mock email and
mock CRM update. The deterministic ReAct-style loop is capped at 15 iterations.
Current-run observations provide short-term working memory; SQLite/PostgreSQL
`agent_memory` stores a bounded 50-entry per-user long-term interaction history.
Email and CRM writes create approval records. Approved operations only update a
local mock outbox/CRM table; no external email or CRM write occurs. Approval
transitions are atomic and audited. API-key checks, per-user rate limits, prompt
injection patterns and basic PII redaction are included.

## Production limitations
This is an educational local capstone. SQLite is the default; PostgreSQL requires
a configured connection string. Rate limiting is in-process. PII detection is
regex-based. Local model output and heuristic NLP must be reviewed. Do not use
synthetic training metrics as evidence of production performance.

