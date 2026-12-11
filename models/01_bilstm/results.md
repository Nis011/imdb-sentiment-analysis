# Results — BiLSTM + Word2Vec

## Test-set performance (9,917 held-out reviews)

| Metric | Value |
|---|---|
| Accuracy | 0.8964 |
| Precision | 0.8853 |
| Recall | 0.9118 |
| F1 | 0.8983 |
| Roc Auc | 0.9614 |

## Confusion matrix

| | Predicted negative | Predicted positive |
|---|---|---|
| **Actual negative** | 4352 | 588 |
| **Actual positive** | 439 | 4538 |

## Classification report

```
              precision    recall  f1-score   support

    negative     0.9084    0.8810    0.8945      4940
    positive     0.8853    0.9118    0.8983      4977

    accuracy                         0.8964      9917
   macro avg     0.8968    0.8964    0.8964      9917
weighted avg     0.8968    0.8964    0.8964      9917
```

## Best hyperparameters (from tuning)

| Hyperparameter | Value |
|---|---|
| fine_tune_embeddings | True |
| embedding_dropout | 0.2 |
| lstm_units | 32 |
| dense_dropout | 0.2 |
| dense_units | 64 |
| learning_rate | 4.63e-04 |
| optimizer | adam |

## Hyperparameter search — all trials

Keras Tuner RandomSearch, 8 trials, 3 epochs each on a 10,000-review training subset, scored on validation accuracy.

| Trial | Val. accuracy | Hyperparameters |
|---|---|---|
| 4 | 0.8510 | fine_tune_embeddings=True, embedding_dropout=0.2, lstm_units=32, dense_dropout=0.2, dense_units=64, learning_rate=4.63e-04, optimizer=adam |
| 1 | 0.8383 | fine_tune_embeddings=False, embedding_dropout=0.2, lstm_units=32, dense_dropout=0.4, dense_units=64, learning_rate=2.24e-03, optimizer=adam |
| 6 | 0.8383 | fine_tune_embeddings=True, embedding_dropout=0.1, lstm_units=128, dense_dropout=0.2, dense_units=32, learning_rate=1.32e-04, optimizer=adam |
| 2 | 0.8371 | fine_tune_embeddings=True, embedding_dropout=0.1, lstm_units=64, dense_dropout=0.2, dense_units=32, learning_rate=5.38e-04, optimizer=rmsprop |
| 3 | 0.8355 | fine_tune_embeddings=False, embedding_dropout=0.2, lstm_units=64, dense_dropout=0.2, dense_units=32, learning_rate=1.25e-03, optimizer=rmsprop |
| 7 | 0.8262 | fine_tune_embeddings=False, embedding_dropout=0.2, lstm_units=128, dense_dropout=0.3, dense_units=64, learning_rate=3.53e-04, optimizer=adam |
| 0 | 0.8159 | fine_tune_embeddings=True, embedding_dropout=0.1, lstm_units=64, dense_dropout=0.2, dense_units=64, learning_rate=3.31e-04, optimizer=rmsprop |
| 5 | 0.8080 | fine_tune_embeddings=True, embedding_dropout=0.4, lstm_units=32, dense_dropout=0.2, dense_units=64, learning_rate=1.64e-04, optimizer=adam |

## Final training

- Trained on the full training set (34,706 reviews), validated on 4,959 reviews
- Ran 5 of max 8 epochs (early stopping); best epoch: 3
- Batch size 128; training time 6.7 min on CPU
- Parameters: 6,089,473 total, 6,089,473 trainable

| Epoch | Train loss | Train acc | Val loss | Val acc |
|---|---|---|---|---|
| 1 | 0.4710 | 0.7677 | 0.3371 | 0.8594 |
| 2 | 0.2741 | 0.8900 | 0.3253 | 0.8758 |
| 3 | 0.2176 | 0.9170 | 0.2966 | 0.8889 |
| 4 | 0.1755 | 0.9362 | 0.3592 | 0.8661 |
| 5 | 0.1351 | 0.9528 | 0.3420 | 0.8861 |

![Training curves](training_curves.png)
