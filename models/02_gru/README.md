# Model 2 — GRU + pretrained Word2Vec

**Test accuracy: 89.29% · F1: 0.8936 · ROC-AUC: 0.9576** (full results in [`results.md`](results.md))

## Model architecture

```
Input: review as 250 word ids
  │
  ▼
Embedding 20,000 × 300  ← initialised with Google News Word2Vec (fine-tuned during training)
  │
SpatialDropout1D (0.3)
  │
GRU, 32 units, return_sequences=True        → (250, 32)
  │            (the search allowed 1 or 2 stacked GRU layers; 1 layer won)
  ├──► GlobalAveragePooling1D → (32)
  └──► GlobalMaxPooling1D     → (32)
        │ concatenate → (64)
Dropout (0.4)
  │
Dense 64, ReLU, L2(1e-4)
  │
Dense 1, sigmoid  → P(positive)
```

| | |
|---|---|
| Trainable parameters | 6,036,289 (6,000,000 of them in the embedding layer) |
| Loss | Binary cross-entropy |
| Optimizer | Adam, learning rate 5.14e-4, gradient clipping (clipnorm = 1.0) |
| Batch size | 128 |

**Why this design.** A GRU (Gated Recurrent Unit) is a simplified LSTM: it merges the forget and
input gates into one "update" gate and has no separate memory cell, so it has ~25% fewer
parameters per unit and trains faster, while handling long-range dependencies almost as well.
Instead of the last hidden state only, the outputs at all 250 time steps are summarised with
**both average pooling** (overall tone of the review) **and max pooling** (strongest single
signal), and the two are concatenated.

## Techniques applied

**1. Pretrained word embeddings (Word2Vec via Gensim).**
`word2vec-google-news-300` loaded with `gensim.downloader`; 96.0% of the vocabulary is covered.
Freezing vs. fine-tuning the embeddings was tuned — **fine-tuning won**, as for the BiLSTM.

**2. Optimization techniques.**
- **Adam** (tuned against RMSprop) with a tuned learning rate
- **Gradient clipping** (`clipnorm=1.0`)
- **ReduceLROnPlateau** — the learning rate was halved twice (5.14e-4 → 2.57e-4 → 1.28e-4)
- **Early stopping** (patience 2, restore best weights) — stopped after 6 of max 8 epochs,
  best epoch = 4

**3. Regularisation.** SpatialDropout1D on embeddings, dropout before the dense layer,
L2 weight decay on the dense layer. GRU input dropout was also tunable (0 won).

**4. Hyperparameter tuning.** Keras Tuner `RandomSearch`, 8 trials × 3 epochs on a 10,000-review
training subset, scored on validation accuracy.

| Hyperparameter | Values searched | Best |
|---|---|---|
| fine_tune_embeddings | True / False | True |
| embedding_dropout | 0.1 – 0.4 | 0.3 |
| gru_units | 32, 64, 128 | 32 |
| gru_layers | 1, 2 | 1 |
| gru_input_dropout | 0.0 – 0.3 | 0.0 |
| dense_dropout | 0.2 – 0.5 | 0.4 |
| dense_units | 32, 64 | 64 |
| learning_rate | 1e-4 – 3e-3 (log) | 5.14e-4 |
| optimizer | Adam, RMSprop | Adam |

## Observations

- Accuracy is within 0.4 points of the BiLSTM (89.29% vs 89.64%) with a unidirectional, smaller
  recurrent layer, and epochs were noticeably faster.
- The tuning trials show **learning rate mattered most**: the four trials with a learning rate
  between 1.3e-4 and 3.5e-4 only reached 71–76% validation accuracy in 3 epochs, against 85% for
  the best (5.1e-4).
- Stacking a second GRU layer did not help on this data (best 2-layer trial: 83.3%).
- Same overfitting pattern as the BiLSTM (train 95% vs validation ~89%), handled by early stopping
  and learning-rate reduction.

## Files

| File | Content |
|---|---|
| `train.py` | Model definition, search space, and training entry point |
| `results.md` / `results.json` | Test metrics, confusion matrix, all tuning trials, per-epoch history |
| `training_curves.png` | Loss / accuracy curves for the final training run |
| `model_summary.txt` | Keras layer-by-layer summary |
| `train_log.txt` | Raw console log of the tuning and training run |

Run: `python models/02_gru/train.py` (after `python prepare_data.py`).
