# Model 1 — Bidirectional LSTM + pretrained Word2Vec

**Test accuracy: 89.64% · F1: 0.8983 · ROC-AUC: 0.9614** (full results in [`results.md`](results.md))

## Model architecture

```
Input: review as 250 word ids
  │
  ▼
Embedding 20,000 × 300  ← initialised with Google News Word2Vec (fine-tuned during training)
  │
SpatialDropout1D (0.2)
  │
Bidirectional LSTM, 32 units per direction, return_sequences=True   → (250, 64)
  │
GlobalMaxPooling1D                                                   → (64)
  │
Dropout (0.2)
  │
Dense 64, ReLU, L2(1e-4)
  │
Dense 1, sigmoid  → P(positive)
```

| | |
|---|---|
| Trainable parameters | 6,089,473 (6,000,000 of them in the embedding layer) |
| Loss | Binary cross-entropy |
| Optimizer | Adam, learning rate 4.63e-4, gradient clipping (clipnorm = 1.0) |
| Batch size | 128 |

**Why this design.** An LSTM reads the review word by word and keeps a memory cell, so it can
capture things like negation ("not good") and long-range context that a bag-of-words model
misses. Making it **bidirectional** lets every position see both the words before and after it.
Instead of using only the LSTM's final state (which is dominated by the end of the review), we keep
the output at every time step and apply **global max pooling**, so the strongest sentiment signal
anywhere in the review reaches the classifier.

## Techniques applied

**1. Pretrained word embeddings (Word2Vec via Gensim).**
The embedding layer is initialised with the 300-d `word2vec-google-news-300` vectors loaded with
`gensim.downloader`. 96.0% of the 20k-word vocabulary is found in Word2Vec (lookup tries
`word`, `Word`, `WORD` because the vectors are case-sensitive); missing words get small random
vectors. Whether to freeze or fine-tune the embeddings was itself a tuned hyperparameter —
**fine-tuning won** for this model.

**2. Optimization techniques.**
- **Adam** optimizer (tuned against RMSprop) with a tuned learning rate
- **Gradient clipping** (`clipnorm=1.0`) — prevents exploding gradients, a known RNN problem
- **ReduceLROnPlateau** — halves the learning rate when validation loss stops improving
  (it fired after epoch 4: 4.63e-4 → 2.32e-4)
- **Early stopping** (patience 2, `restore_best_weights=True`) — training stopped after 5 of max 8
  epochs and rolled back to the best epoch (epoch 3)

**3. Regularisation (against overfitting).**
- **SpatialDropout1D** after the embedding (drops whole embedding dimensions, better suited to
  sequences than ordinary dropout)
- **Dropout** before the dense layer
- **L2 weight decay** on the dense layer

**4. Hyperparameter tuning.**
Keras Tuner `RandomSearch`, 8 trials, each trained 3 epochs on a 10,000-review subset of the
training data and scored on validation accuracy. Search space:

| Hyperparameter | Values searched | Best |
|---|---|---|
| fine_tune_embeddings | True / False | True |
| embedding_dropout | 0.1 – 0.4 | 0.2 |
| lstm_units | 32, 64, 128 | 32 |
| dense_dropout | 0.2 – 0.5 | 0.2 |
| dense_units | 32, 64 | 64 |
| learning_rate | 1e-4 – 3e-3 (log scale) | 4.63e-4 |
| optimizer | Adam, RMSprop | Adam |

The best configuration was then retrained on the full training set (34,706 reviews).

## Observations

- The model **overfits quickly**: training accuracy keeps rising (95% at epoch 5) while
  validation loss is lowest at epoch 3. Early stopping + restoring the best weights is what keeps
  the final model at its best point.
- The smallest LSTM (32 units) won the search — with only ~35k reviews, extra capacity mostly
  adds overfitting.
- Errors are fairly balanced: 588 false positives vs. 439 false negatives (see confusion matrix).

## Files

| File | Content |
|---|---|
| `train.py` | Model definition, search space, and training entry point |
| `results.md` / `results.json` | Test metrics, confusion matrix, all tuning trials, per-epoch history |
| `training_curves.png` | Loss / accuracy curves for the final training run |
| `model_summary.txt` | Keras layer-by-layer summary |
| `train_log.txt` | Raw console log of the tuning and training run |

Run: `python models/01_bilstm/train.py` (after `python prepare_data.py`).
