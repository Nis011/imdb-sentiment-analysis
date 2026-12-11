# Model 0 — Baseline: TF-IDF + Logistic Regression

**Test accuracy: 91.39% · F1: 0.9149 · ROC-AUC: 0.9721** (full results in [`results.md`](results.md))

This is **not** one of the required deep-learning architectures. It is a reference point: a strong,
classical text classifier trained on exactly the same train / validation / test split. If a
neural model can't beat it, that tells us something (see the main README's discussion).

## Model architecture

```
Raw review → lowercase + strip HTML
           → TF-IDF features: unigrams + bigrams, min_df = 2, max 200,000 features, sublinear TF
           → Logistic Regression (L2-regularised) → P(positive)
```

- TF-IDF gives every word / two-word phrase a weight: high if it is frequent in this review but
  rare across reviews. Bigrams let the model see short phrases like "not good" or "waste of".
- Logistic regression learns one weight per feature; positive weights push toward "positive".
- Unlike the neural models, it reads the **whole** review (no truncation at 250 tokens).

## Techniques applied

- **Sublinear TF scaling** (`1 + log(tf)`) so a word repeated 10 times doesn't count 10× as much
- **Rare-feature filtering** (`min_df=2`) to drop typos and one-off tokens
- **L2 regularisation**, with the strength **tuned on the validation set**:

| C (inverse regularisation) | 0.5 | 1 | 2 | 4 | 8 | **16** | 32 | 64 |
|---|---|---|---|---|---|---|---|---|
| Val. accuracy | 0.8947 | 0.8996 | 0.9064 | 0.9093 | 0.9149 | **0.9153** | 0.9115 | 0.9127 |

Best: C = 16, then evaluated once on the test set.

## Files

| File | Content |
|---|---|
| `train.py` | Feature extraction, tuning and evaluation |
| `results.md` / `results.json` | Test metrics, confusion matrix, tuning results |

Run: `python models/00_baseline_tfidf/train.py` (needs only the CSV, not `prepare_data.py`).
