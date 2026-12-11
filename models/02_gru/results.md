# Results — GRU + Word2Vec

## Test-set performance (9,917 held-out reviews)

| Metric | Value |
|---|---|
| Accuracy | 0.8929 |
| Precision | 0.8911 |
| Recall | 0.8961 |
| F1 | 0.8936 |
| Roc Auc | 0.9576 |

## Confusion matrix

| | Predicted negative | Predicted positive |
|---|---|---|
| **Actual negative** | 4395 | 545 |
| **Actual positive** | 517 | 4460 |

## Classification report

```
              precision    recall  f1-score   support

    negative     0.8947    0.8897    0.8922      4940
    positive     0.8911    0.8961    0.8936      4977

    accuracy                         0.8929      9917
   macro avg     0.8929    0.8929    0.8929      9917
weighted avg     0.8929    0.8929    0.8929      9917
```

## Best hyperparameters (from tuning)

| Hyperparameter | Value |
|---|---|
| fine_tune_embeddings | True |
| embedding_dropout | 0.3 |
| gru_units | 32 |
| gru_layers | 1 |
| gru_input_dropout | 0 |
| dense_dropout | 0.4 |
| dense_units | 64 |
| learning_rate | 5.14e-04 |
| optimizer | adam |

## Hyperparameter search — all trials

Keras Tuner RandomSearch, 8 trials, 3 epochs each on a 10,000-review training subset, scored on validation accuracy.

| Trial | Val. accuracy | Hyperparameters |
|---|---|---|
| 7 | 0.8504 | fine_tune_embeddings=True, embedding_dropout=0.3, gru_units=32, gru_layers=1, gru_input_dropout=0, dense_dropout=0.4, dense_units=64, learning_rate=5.14e-04, optimizer=adam |
| 6 | 0.8342 | fine_tune_embeddings=False, embedding_dropout=0.1, gru_units=64, gru_layers=1, gru_input_dropout=0, dense_dropout=0.3, dense_units=32, learning_rate=2.79e-03, optimizer=rmsprop |
| 1 | 0.8330 | fine_tune_embeddings=False, embedding_dropout=0.4, gru_units=64, gru_layers=2, gru_input_dropout=0, dense_dropout=0.4, dense_units=32, learning_rate=7.21e-04, optimizer=adam |
| 5 | 0.8068 | fine_tune_embeddings=False, embedding_dropout=0.2, gru_units=32, gru_layers=1, gru_input_dropout=0, dense_dropout=0.3, dense_units=64, learning_rate=6.42e-04, optimizer=rmsprop |
| 3 | 0.7606 | fine_tune_embeddings=True, embedding_dropout=0.4, gru_units=32, gru_layers=1, gru_input_dropout=0, dense_dropout=0.4, dense_units=32, learning_rate=3.53e-04, optimizer=rmsprop |
| 0 | 0.7477 | fine_tune_embeddings=True, embedding_dropout=0.1, gru_units=64, gru_layers=1, gru_input_dropout=0.2, dense_dropout=0.3, dense_units=64, learning_rate=1.26e-04, optimizer=adam |
| 4 | 0.7467 | fine_tune_embeddings=True, embedding_dropout=0.1, gru_units=32, gru_layers=2, gru_input_dropout=0, dense_dropout=0.3, dense_units=64, learning_rate=1.97e-04, optimizer=rmsprop |
| 2 | 0.7145 | fine_tune_embeddings=False, embedding_dropout=0.2, gru_units=128, gru_layers=1, gru_input_dropout=0.1, dense_dropout=0.3, dense_units=32, learning_rate=1.29e-04, optimizer=rmsprop |

## Final training

- Trained on the full training set (34,706 reviews), validated on 4,959 reviews
- Ran 6 of max 8 epochs (early stopping); best epoch: 4
- Batch size 128; training time 6.5 min on CPU
- Parameters: 6,036,289 total, 6,036,289 trainable

| Epoch | Train loss | Train acc | Val loss | Val acc |
|---|---|---|---|---|
| 1 | 0.5498 | 0.7038 | 0.3459 | 0.8510 |
| 2 | 0.3122 | 0.8719 | 0.3240 | 0.8681 |
| 3 | 0.2476 | 0.9045 | 0.3360 | 0.8709 |
| 4 | 0.1912 | 0.9310 | 0.3054 | 0.8879 |
| 5 | 0.1675 | 0.9413 | 0.3233 | 0.8838 |
| 6 | 0.1429 | 0.9514 | 0.3413 | 0.8873 |

![Training curves](training_curves.png)
