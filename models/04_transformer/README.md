# Model 4 — Transformer encoder + pretrained Word2Vec

**Test accuracy: 87.83% · F1: 0.8852 · ROC-AUC: 0.9527** (full results in [`results.md`](results.md))

## Model architecture

```
Input: review as 250 word ids ───────────────────────────────┐
  │                                                           │ padding mask
  ▼                                                           │ (ignore id 0)
Embedding 20,000 × 300  ← Google News Word2Vec (fine-tuned)   │
  │                                                           │
Dense 128 (projects 300-d Word2Vec → model width d_model)     │
  │                                                           │
+ learned positional embedding (250 × 128)                    │
  │                                                           │
Dropout (0.1)                                                 │
  │                                                           │
┌─ Transformer encoder block ×1 ───────────────────────────┐  │
│  Multi-head self-attention (2 heads, key_dim 64) ◄────────┼──┘
│  → Dropout → Add (residual) → LayerNorm                   │
│  Feed-forward: Dense 256 ReLU → Dense 128                 │
│  → Dropout → Add (residual) → LayerNorm                   │
└───────────────────────────────────────────────────────────┘
  │
GlobalAveragePooling1D → (128)
  │
Dropout (0.4)
  │
Dense 1, sigmoid → P(positive)
```

| | |
|---|---|
| Trainable parameters | 6,203,137 (6,000,000 in the embedding layer, ~203k in the Transformer) |
| Loss | Binary cross-entropy |
| Optimizer | Adam, learning rate 5.14e-4, gradient clipping (clipnorm = 1.0) |
| Batch size | 128 |

**Why this design.** Unlike an RNN, self-attention lets every word look directly at every other
word in the review in one step, so long-distance relations don't have to survive 250 recurrent
steps. Attention by itself has no notion of word order, so a **learned positional embedding** is
added to each token vector. A **padding mask** stops attention from attending to the zero-padding
at the end of short reviews. Each block uses **residual connections + LayerNorm**, which keep
gradients stable. The 300-d Word2Vec vectors are projected down to 128 dimensions so attention
stays cheap enough to train on a CPU.

## Techniques applied

**1. Pretrained word embeddings (Word2Vec via Gensim).** `word2vec-google-news-300` loaded with
`gensim.downloader`, 96.0% vocabulary coverage. Fine-tuning vs. freezing was tuned —
**fine-tuning won**.

**2. Optimization techniques.**
- **Adam** (tuned against RMSprop) with a tuned learning rate; **gradient clipping** (`clipnorm=1.0`)
- **Residual connections + Layer Normalization** inside the encoder block (standard Transformer
  stabilisation)
- **ReduceLROnPlateau** — learning rate halved after epoch 2 (5.14e-4 → 2.57e-4)
- **Early stopping** (patience 2, restore best weights) — stopped after 3 of max 8 epochs;
  **best epoch = 1**, so the final model uses the weights from epoch 1

**3. Regularisation.** Dropout on the embeddings, inside attention, after attention and the
feed-forward layer, and before the output layer.

**4. Hyperparameter tuning.** Keras Tuner `RandomSearch`, 8 trials × 3 epochs on a 10,000-review
training subset, scored on validation accuracy.

| Hyperparameter | Values searched | Best |
|---|---|---|
| fine_tune_embeddings | True / False | True |
| d_model | 64, 128 | 128 |
| num_blocks | 1, 2 | 1 |
| num_heads | 2, 4 | 2 |
| ff_dim | 128, 256 | 256 |
| dropout | 0.1 – 0.3 | 0.1 |
| dense_dropout | 0.2 – 0.5 | 0.4 |
| learning_rate | 1e-4 – 3e-3 (log) | 5.14e-4 |
| optimizer | Adam, RMSprop | Adam |

## Observations

- Lowest accuracy of the neural models. Transformers usually need **much more data** (or
  large-scale pretraining, like BERT) to beat RNNs/CNNs; with ~35k reviews and a model trained
  from scratch above the embedding layer, it **overfits fastest**: validation loss was lowest
  after just 1 epoch while training accuracy reached 94% by epoch 3.
- Its errors are **unbalanced**: 885 false positives vs. only 322 false negatives (precision
  0.840, recall 0.935). The model leans toward predicting "positive"; tuning the 0.5 decision
  threshold on the validation set would likely recover some accuracy.
- One block beat two blocks, and 2 heads beat 4 — again, smaller was better on this dataset size.
- Possible improvement: the final average pooling also averages the padded positions; masking
  them out of the pooling, or using a pretrained Transformer (e.g. DistilBERT), would be the
  natural next steps.

## Files

| File | Content |
|---|---|
| `train.py` | Model definition (incl. `PositionalEmbedding` layer and encoder block), search space, training |
| `results.md` / `results.json` | Test metrics, confusion matrix, all tuning trials, per-epoch history |
| `training_curves.png` | Loss / accuracy curves for the final training run |
| `model_summary.txt` | Keras layer-by-layer summary |
| `train_log.txt` | Raw console log of the tuning and training run |

Run: `python models/04_transformer/train.py` (after `python prepare_data.py`).
