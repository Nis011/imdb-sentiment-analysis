# Results — TF-IDF + Logistic Regression (baseline)

## Test-set performance (9,917 held-out reviews)

| Metric | Value |
|---|---|
| Accuracy | 0.9139 |
| Precision | 0.9080 |
| Recall | 0.9218 |
| F1 | 0.9149 |
| Roc Auc | 0.9721 |

## Confusion matrix

| | Predicted negative | Predicted positive |
|---|---|---|
| **Actual negative** | 4475 | 465 |
| **Actual positive** | 389 | 4588 |

## Classification report

```
              precision    recall  f1-score   support

    negative     0.9200    0.9059    0.9129      4940
    positive     0.9080    0.9218    0.9149      4977

    accuracy                         0.9139      9917
   macro avg     0.9140    0.9139    0.9139      9917
weighted avg     0.9140    0.9139    0.9139      9917
```

## Tuning of C (inverse regularisation strength) on the validation set

| C | Val. accuracy |
|---|---|
| 0.5 | 0.8947 |
| 1 | 0.8996 |
| 2 | 0.9064 |
| 4 | 0.9093 |
| 8 | 0.9149 |
| 16 | 0.9153 |
| 32 | 0.9115 |
| 64 | 0.9127 |

Best C = 16; vocabulary of 200,000 unigrams + bigrams.
