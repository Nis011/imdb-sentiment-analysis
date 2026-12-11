# Results — Multi-kernel 1D CNN + Word2Vec

## Test-set performance (9,917 held-out reviews)

| Metric | Value |
|---|---|
| Accuracy | 0.8864 |
| Precision | 0.8586 |
| Recall | 0.9261 |
| F1 | 0.8911 |
| Roc Auc | 0.9578 |

## Confusion matrix

| | Predicted negative | Predicted positive |
|---|---|---|
| **Actual negative** | 4181 | 759 |
| **Actual positive** | 368 | 4609 |

## Classification report

```
              precision    recall  f1-score   support

    negative     0.9191    0.8464    0.8812      4940
    positive     0.8586    0.9261    0.8911      4977

    accuracy                         0.8864      9917
   macro avg     0.8889    0.8862    0.8861      9917
weighted avg     0.8887    0.8864    0.8862      9917
```

## Best hyperparameters (from tuning)

| Hyperparameter | Value |
|---|---|
| fine_tune_embeddings | False |
| embedding_dropout | 0.2 |
| filters | 64 |
| l2 | 1.00e-04 |
| dense_dropout | 0.2 |
| dense_units | 128 |
| learning_rate | 9.12e-04 |
| optimizer | rmsprop |

## Hyperparameter search — all trials

Keras Tuner RandomSearch, 10 trials, 3 epochs each on a 10,000-review training subset, scored on validation accuracy.

| Trial | Val. accuracy | Hyperparameters |
|---|---|---|
| 07 | 0.8395 | fine_tune_embeddings=False, embedding_dropout=0.2, filters=64, l2=1.00e-04, dense_dropout=0.2, dense_units=128, learning_rate=9.12e-04, optimizer=rmsprop |
| 01 | 0.8385 | fine_tune_embeddings=False, embedding_dropout=0.1, filters=128, l2=1.00e-04, dense_dropout=0.4, dense_units=32, learning_rate=9.25e-04, optimizer=adam |
| 00 | 0.8072 | fine_tune_embeddings=True, embedding_dropout=0.1, filters=64, l2=0, dense_dropout=0.4, dense_units=64, learning_rate=3.53e-04, optimizer=adam |
| 02 | 0.8020 | fine_tune_embeddings=True, embedding_dropout=0.1, filters=64, l2=1.00e-04, dense_dropout=0.4, dense_units=64, learning_rate=2.99e-04, optimizer=adam |
| 06 | 0.8004 | fine_tune_embeddings=False, embedding_dropout=0.1, filters=64, l2=1.00e-03, dense_dropout=0.3, dense_units=128, learning_rate=2.35e-04, optimizer=adam |
| 05 | 0.7917 | fine_tune_embeddings=False, embedding_dropout=0.2, filters=128, l2=0, dense_dropout=0.4, dense_units=32, learning_rate=2.50e-04, optimizer=adam |
| 04 | 0.7822 | fine_tune_embeddings=True, embedding_dropout=0.2, filters=64, l2=1.00e-03, dense_dropout=0.4, dense_units=32, learning_rate=1.87e-04, optimizer=rmsprop |
| 09 | 0.7657 | fine_tune_embeddings=False, embedding_dropout=0.4, filters=128, l2=0, dense_dropout=0.4, dense_units=128, learning_rate=3.27e-04, optimizer=adam |
| 08 | 0.7255 | fine_tune_embeddings=True, embedding_dropout=0.1, filters=64, l2=0, dense_dropout=0.4, dense_units=128, learning_rate=3.03e-04, optimizer=adam |
| 03 | 0.5773 | fine_tune_embeddings=False, embedding_dropout=0.1, filters=128, l2=1.00e-03, dense_dropout=0.4, dense_units=32, learning_rate=1.18e-04, optimizer=adam |

## Final training

- Trained on the full training set (34,706 reviews), validated on 4,959 reviews
- Ran 8 of max 8 epochs (early stopping); best epoch: 8
- Batch size 128; training time 10.0 min on CPU
- Parameters: 6,256,001 total, 255,617 trainable

| Epoch | Train loss | Train acc | Val loss | Val acc |
|---|---|---|---|---|
| 1 | 0.6235 | 0.7294 | 0.4414 | 0.8108 |
| 2 | 0.4117 | 0.8304 | 0.5510 | 0.7675 |
| 3 | 0.3590 | 0.8562 | 0.3816 | 0.8415 |
| 4 | 0.3403 | 0.8678 | 0.3665 | 0.8484 |
| 5 | 0.3245 | 0.8748 | 0.3480 | 0.8599 |
| 6 | 0.3153 | 0.8786 | 0.3716 | 0.8486 |
| 7 | 0.2939 | 0.8900 | 0.3220 | 0.8699 |
| 8 | 0.2824 | 0.8950 | 0.3204 | 0.8719 |

![Training curves](training_curves.png)
