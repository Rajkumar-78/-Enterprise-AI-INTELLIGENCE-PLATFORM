# Capstone Benchmark Summary

These results were generated from the included synthetic/demo data. They are not production performance claims.

## Churn classification
| Model | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|
| logistic | 0.974 | 0.960 | 1.000 |
| decision_tree | 1.000 | 1.000 | 1.000 |
| random_forest | 1.000 | 1.000 | 1.000 |
| xgboost | 1.000 | 1.000 | 1.000 |

## Revenue regression
| Model | MAE |
|---|---:|
| linear_regression | 0.000 |
| ridge | 46.016 |
| lasso | 1.258 |

Revenue target is a synthetic proxy derived from customer attributes, not observed transaction revenue.

## Ticket classification
- Dataset: 56 labeled examples.
- Four-fold TF-IDF cross-validation accuracy: 0.750.
- Four-fold TF-IDF macro F1: 0.747.
- Separate 14-example held-out comparison: TF-IDF accuracy 0.5714 / macro F1 0.5665; DistilBERT accuracy 0.4286 / macro F1 0.3500.
- TF-IDF outperformed DistilBERT on the shared held-out split and remains the active ticket model.
- See `reports/distilbert_vs_tfidf_comparison.md`. Results are exploratory because the dataset is small.
## RAG retrieval
- Golden questions: 30.
- Retrieval backend in isolated verification: TF-IDF + BM25 + RRF fallback.
- Hit rate @5: 1.000.
- MRR @5: 0.950.
- RAGAS faithfulness is not measured; no score is claimed.

## NLP advanced experiments
- Word2Vec skip-gram model trained and saved.
- PyTorch custom Dataset/DataLoader classifier trained and checkpoint saved; no held-out score is claimed.
- DistilBERT fine-tuning completed and model artifacts saved; it scored below TF-IDF on the shared held-out comparison.
- GloVe exploration requires a locally supplied GloVe text file.
## Infrastructure and verification
- 20 automated tests passed in the isolated review environment.
- SQLite persistence tested; PostgreSQL backend is implemented but requires a configured DATABASE_URL and a live database for verification.
- Browser UI static checks: no duplicate IDs and every inline button handler resolves to a JavaScript function.
- Local Ollama inference depends on the user's Ollama service and configured models.
