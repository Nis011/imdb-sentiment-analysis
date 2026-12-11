# Results — Transformer encoder + Word2Vec

## Test-set performance (9,917 held-out reviews)

| Metric | Value |
|---|---|
| Accuracy | 0.8783 |
| Precision | 0.8403 |
| Recall | 0.9353 |
| F1 | 0.8852 |
| Roc Auc | 0.9527 |

## Confusion matrix

| | Predicted negative | Predicted positive |
|---|---|---|
| **Actual negative** | 4055 | 885 |
| **Actual positive** | 322 | 4655 |

## Classification report

```
              precision    recall  f1-score   support

    negative     0.9264    0.8209    0.8705      4940
    positive     0.8403    0.9353    0.8852      4977

    accuracy                         0.8783      9917
   macro avg     0.8833    0.8781    0.8778      9917
weighted avg     0.8832    0.8783    0.8779      9917
```

## Best hyperparameters (from tuning)

| Hyperparameter | Value |
|---|---|
| fine_tune_embeddings | True |
| d_model | 128 |
| dropout | 0.1 |
| num_blocks | 1 |
| num_heads | 2 |
| ff_dim | 256 |
| dense_dropout | 0.4 |
| learning_rate | 5.14e-04 |
| optimizer | adam |

## Hyperparameter search — all trials

Keras Tuner RandomSearch, 8 trials, 3 epochs each on a 10,000-review training subset, scored on validation accuracy.

| Trial | Val. accuracy | Hyperparameters |
|---|---|---|
| 7 | 0.8651 | fine_tune_embeddings=True, d_model=128, dropout=0.1, num_blocks=1, num_heads=2, ff_dim=256, dense_dropout=0.4, learning_rate=5.14e-04, optimizer=adam |
| 1 | 0.8480 | fine_tune_embeddings=False, d_model=128, dropout=0.2, num_blocks=2, num_heads=2, ff_dim=256, dense_dropout=0.2, learning_rate=7.21e-04, optimizer=adam |
| 0 | 0.8445 | fine_tune_embeddings=True, d_model=64, dropout=0.1, num_blocks=1, num_heads=4, ff_dim=128, dense_dropout=0.3, learning_rate=1.26e-04, optimizer=adam |
| 4 | 0.8389 | fine_tune_embeddings=True, d_model=64, dropout=0.1, num_blocks=2, num_heads=2, ff_dim=128, dense_dropout=0.4, learning_rate=1.97e-04, optimizer=rmsprop |
| 6 | 0.8199 | fine_tune_embeddings=False, d_model=64, dropout=0.1, num_blocks=1, num_heads=2, ff_dim=256, dense_dropout=0.2, learning_rate=2.79e-03, optimizer=rmsprop |
| 3 | 0.8115 | fine_tune_embeddings=True, d_model=128, dropout=0.1, num_blocks=1, num_heads=2, ff_dim=256, dense_dropout=0.3, learning_rate=3.53e-04, optimizer=rmsprop |
| 5 | 0.8026 | fine_tune_embeddings=False, d_model=64, dropout=0.1, num_blocks=1, num_heads=2, ff_dim=128, dense_dropout=0.4, learning_rate=6.42e-04, optimizer=rmsprop |
| 2 | 0.7951 | fine_tune_embeddings=False, d_model=64, dropout=0.2, num_blocks=1, num_heads=2, ff_dim=128, dense_dropout=0.2, learning_rate=1.29e-04, optimizer=rmsprop |

## Final training

- Trained on the full training set (34,706 reviews), validated on 4,959 reviews
- Ran 3 of max 8 epochs (early stopping); best epoch: 1
- Batch size 128; training time 8.2 min on CPU
- Parameters: 6,203,137 total, 6,203,137 trainable

| Epoch | Train loss | Train acc | Val loss | Val acc |
|---|---|---|---|---|
| 1 | 0.4089 | 0.8071 | 0.3047 | 0.8724 |
| 2 | 0.2312 | 0.9081 | 0.3179 | 0.8744 |
| 3 | 0.1540 | 0.9433 | 0.3682 | 0.8742 |

![Training curves](training_curves.png)
