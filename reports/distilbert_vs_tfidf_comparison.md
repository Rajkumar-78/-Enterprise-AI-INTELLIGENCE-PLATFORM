# TF-IDF vs DistilBERT Ticket Classification

## Evaluation comparison

Both models were evaluated on the same 14-example held-out test split.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 0.5714 | 0.5665 |
| DistilBERT | 0.4286 | 0.3500 |

## Separate TF-IDF cross-validation

The TF-IDF model was also evaluated using four-fold cross-validation on all 56 labeled examples.

| Metric | Result |
|---|---:|
| Dataset size | 56 |
| Folds | 4 |
| Accuracy | 0.7500 |
| Macro F1 | 0.7471 |

These cross-validation results are separate from the 14-example held-out comparison and must not be compared as if they used the same evaluation protocol.

## Conclusion

TF-IDF performed better than DistilBERT on the shared held-out test split. TF-IDF remains the active ticket classification approach.

DistilBERT was fine-tuned and its model artifacts were saved. Its lower score is reported honestly rather than claiming an improvement.

## Limitations

- The dataset contains only 56 labeled examples.
- The held-out test set contains only 14 examples.
- Results are exploratory and do not establish production generalization.
- More representative labeled data and repeated evaluation are needed before selecting a production model.
