# Model 3 — Multi-kernel 1D CNN + pretrained Word2Vec

**Test accuracy: 88.64% · F1: 0.8911 · ROC-AUC: 0.9578** (full results in [`results.md`](results.md))

## Model architecture

```
Input: review as 250 word ids
  │
  ▼
Embedding 20,000 × 300  ← Google News Word2Vec (FROZEN: not updated during training)
  │
SpatialDropout1D (0.2)
  │
  ├──► Conv1D 64 filters, kernel 3 → BatchNorm → ReLU → GlobalMaxPool → (64)
  ├──► Conv1D 64 filters, kernel 4 → BatchNorm → ReLU → GlobalMaxPool → (64)
  └──► Conv1D 64 filters, kernel 5 → BatchNorm → ReLU → GlobalMaxPool → (64)
         │ concatenate → (192)
Dropout (0.2)
  │
Dense 128, ReLU
  │
Dense 1, sigmoid → P(positive)
```
All three convolutions use L2 weight decay (1e-4).

| | |
|---|---|
| Parameters | 6,256,001 total, of which only **255,617 trainable** (embeddings are frozen) |
| Loss | Binary cross-entropy |
| Optimizer | RMSprop, learning rate 9.12e-4, gradient clipping (clipnorm = 1.0) |
| Batch size | 128 |

**Why this design.** A 1D convolution slides a small window over the sequence of word vectors;
each filter learns to detect a specific short phrase pattern (an n-gram) such as "not worth" or
"highly recommend", wherever it appears. Running **three kernel widths in parallel (3, 4 and 5
words)** — the design from Kim (2014), *Convolutional Neural Networks for Sentence
Classification* — captures phrases of different lengths. **Global max pooling** keeps, for each
filter, only whether its phrase appeared strongly anywhere in the review. CNNs are also fully
parallel over positions, so they train faster than RNNs.

## Techniques applied

**1. Pretrained word embeddings (Word2Vec via Gensim).** `word2vec-google-news-300` loaded with
`gensim.downloader`, 96.0% vocabulary coverage. Freezing vs. fine-tuning was tuned — unlike the
recurrent models, **frozen embeddings won** here: the CNN then only has 256k parameters to learn,
which overfits less.

**2. Optimization techniques.**
- **Batch Normalization** after each convolution (stabilises and speeds up training)
- **RMSprop** (tuned against Adam) with a tuned learning rate; **gradient clipping** (`clipnorm=1.0`)
- **ReduceLROnPlateau** — learning rate halved twice (9.12e-4 → 4.56e-4 → 2.28e-4)
- **Early stopping** (patience 2, restore best weights) — not triggered: validation loss was still
  improving at epoch 8, the maximum

**3. Regularisation.** SpatialDropout1D on embeddings, L2 weight decay on the convolution
kernels, dropout before the dense layer.

**4. Hyperparameter tuning.** Keras Tuner `RandomSearch`, 10 trials × 3 epochs on a
10,000-review training subset, scored on validation accuracy.

| Hyperparameter | Values searched | Best |
|---|---|---|
| fine_tune_embeddings | True / False | False |
| embedding_dropout | 0.1 – 0.4 | 0.2 |
| filters (per kernel size) | 64, 128 | 64 |
| l2 | 0, 1e-4, 1e-3 | 1e-4 |
| dense_dropout | 0.2 – 0.5 | 0.2 |
| dense_units | 32, 64, 128 | 128 |
| learning_rate | 1e-4 – 1e-3 (log) | 9.12e-4 |
| optimizer | Adam, RMSprop | RMSprop |

### Lesson from a failed first run: learning rate too high

The first version of this model searched learning rates up to 3e-3 and filters up to 256. The
search picked **lr = 2.67e-3 with 256 filters**, which scored well on the 10k tuning subset —
but when retrained on the full data it **collapsed to 50% accuracy** (it predicted the same class
for every review) and stayed there for 3 epochs:

```
Epoch 1: accuracy 0.5012 - val_accuracy 0.5019
Epoch 2: accuracy 0.4998 - val_accuracy 0.5019
Epoch 3: accuracy 0.4994 - val_accuracy 0.5019
```

A too-large learning rate makes the weights overshoot; combined with ReLU this can push the
units into a "dead" region where gradients vanish and training never recovers. The fix was to
**cap the learning-rate search at 1e-3** (and limit filters to 128 to save CPU time). The rerun
trained normally. This also shows a limitation of tuning on a small subset for few epochs: a
setting that looks good there is not guaranteed to be stable on the full data.

## Observations

- Validation accuracy was **still rising at epoch 8** (87.2%) and early stopping never fired, so
  this model is probably under-trained — a higher epoch limit would likely improve it.
- Errors lean toward "positive": 759 false positives vs. 368 false negatives (precision 0.859,
  recall 0.926).
- Learning rate dominated the search: the slowest learning rate tried (1.2e-4) reached only 57.7%
  validation accuracy in 3 epochs, against ~84% for the two trials near 9e-4.

## Files

| File | Content |
|---|---|
| `train.py` | Model definition, search space, and training entry point |
| `results.md` / `results.json` | Test metrics, confusion matrix, all tuning trials, per-epoch history |
| `training_curves.png` | Loss / accuracy curves for the final training run |
| `model_summary.txt` | Keras layer-by-layer summary |
| `train_log.txt` | Raw console log of the (successful) tuning and training run |

Run: `python models/03_cnn1d/train.py` (after `python prepare_data.py`).
