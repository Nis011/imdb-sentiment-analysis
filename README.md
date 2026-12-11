# IMDB Movie Review Sentiment Classification

Binary sentiment classification (positive / negative) of the
[IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
with four deep-learning architectures (**BiLSTM, GRU, 1D CNN, Transformer**), all using
**pretrained Word2Vec embeddings**, optimization techniques and hyperparameter tuning. A classical
TF-IDF baseline is included for reference.

**Author:** Nisrine Noussi — NLP course, Al Akhawayn University

## Results summary

All models use the same split and are evaluated once on the same held-out test set (9,917 reviews).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Trainable params | Embeddings |
|---|---|---|---|---|---|---|---|
| [BiLSTM](models/01_bilstm/) | **0.8964** | 0.8853 | 0.9118 | **0.8983** | **0.9614** | 6.09 M | Word2Vec, fine-tuned |
| [GRU](models/02_gru/) | 0.8929 | **0.8911** | 0.8961 | 0.8936 | 0.9576 | 6.04 M | Word2Vec, fine-tuned |
| [1D CNN](models/03_cnn1d/) | 0.8864 | 0.8586 | 0.9261 | 0.8911 | 0.9578 | 0.26 M | Word2Vec, frozen |
| [Transformer](models/04_transformer/) | 0.8783 | 0.8403 | **0.9353** | 0.8852 | 0.9527 | 6.20 M | Word2Vec, fine-tuned |
| *[TF-IDF + Logistic Regression](models/00_baseline_tfidf/) (baseline)* | *0.9139* | *0.9080* | *0.9218* | *0.9149* | *0.9721* | — | — |

![Test accuracy comparison](results_comparison.png)

**Best deep-learning model: the Bidirectional LSTM (89.64% accuracy).**

### Discussion

- **Recurrent models came out on top** among the neural networks (BiLSTM 89.6%, GRU 89.3%). The
  GRU nearly matches the BiLSTM with a smaller, one-directional layer.
- **The CNN is the most efficient**: it reached 88.6% with only 0.26 M trainable parameters
  because tuning chose to keep the Word2Vec embeddings frozen. It was still improving when it hit
  the 8-epoch limit, so it is probably under-trained.
- **The Transformer was weakest** (87.8%) and overfit fastest (best validation loss after one
  epoch). Transformers trained from scratch generally need much more data than ~35k reviews;
  the usual answer is a pretrained Transformer such as BERT.
- **Smaller won almost everywhere in tuning**: 32 LSTM/GRU units, 1 GRU layer, 1 Transformer
  block, 64 CNN filters. With this dataset size, extra capacity mostly adds overfitting.
- **Fine-tuning Word2Vec helped the RNNs and the Transformer but not the CNN.**
- **Why the TF-IDF baseline wins.** This is a known result on IMDB. Sentiment here depends mostly
  on the presence of words and short phrases ("waste of time", "brilliant"), which TF-IDF
  bigrams capture directly. The baseline also reads the **whole** review, while the neural models
  see only the first 250 tokens (30% of reviews are cut off). Closing the gap would take longer
  sequences, more epochs (on a GPU), or pretrained Transformers.

## Repository structure

```
├── README.md                    ← this file
├── requirements.txt
├── prepare_data.py              ← step 1: cleaning, tokenisation, split, Word2Vec matrix
├── results_comparison.png
├── common/
│   ├── config.py                ← shared settings (split sizes, vocab size, sequence length, seed)
│   ├── data.py                  ← loading, cleaning, tokenising, vocabulary, padding
│   ├── embeddings.py            ← builds the Word2Vec embedding matrix with Gensim
│   └── train_utils.py           ← shared pipeline: tuning → final training → evaluation → results files
├── data/                        ← put "IMDB Dataset.csv" here (not committed)
└── models/
    ├── 00_baseline_tfidf/       ← README.md, results.md, results.json, train.py
    ├── 01_bilstm/               ← README.md, results.md, results.json, train.py,
    ├── 02_gru/                     training_curves.png, model_summary.txt, train_log.txt
    ├── 03_cnn1d/
    └── 04_transformer/
```

Each model folder has its own **`README.md`** (architecture + techniques applied) and a separate
**results file** (`results.md`, human-readable, and `results.json`, machine-readable) with test
metrics, the confusion matrix, every hyperparameter-search trial and the per-epoch training history.

## Methodology (shared by all models)

**Data.** 50,000 reviews; 418 exact duplicates removed → 49,582. Stratified split with seed 42:
**34,706 train / 4,959 validation / 9,917 test** (70 / 10 / 20). Classes are balanced (~50/50).

**Preprocessing.** HTML tags such as `<br />` removed, text lowercased, tokenised with a regex
that keeps contractions (`don't`, `isn't` — important for negation). The vocabulary is the 20,000
most frequent words **in the training set only** (no test leakage); index 0 = padding,
1 = out-of-vocabulary. Reviews are truncated / padded to **250 tokens** (median review length:
174 tokens; 70.2% of reviews fit completely).

**Pretrained embeddings.** Google News **Word2Vec** (300-d, 3M words), downloaded with
`gensim.downloader.load("word2vec-google-news-300")`. Each vocabulary word is looked up as
`word`, `Word`, then `WORD` (the vectors are case-sensitive): **96.0% coverage**. Missing words
get small random vectors; the padding row is zeros. The matrix initialises a Keras `Embedding`
layer; whether to freeze it or fine-tune it is a tuned hyperparameter.

**Optimization techniques** (used by every neural model):
- Adam or RMSprop (chosen by tuning), with a tuned learning rate
- Gradient clipping (`clipnorm=1.0`)
- `ReduceLROnPlateau` — halves the learning rate when validation loss plateaus
- `EarlyStopping` on validation loss (patience 2) with `restore_best_weights=True`
- Regularisation: dropout / SpatialDropout1D, L2 weight decay
- Architecture-specific: Batch Normalization (CNN), residual connections + Layer Normalization (Transformer)

**Hyperparameter tuning.** Keras Tuner `RandomSearch` (8–10 trials per model), each trial trained
for 3 epochs on a 10,000-review training subset and scored on validation accuracy (a subset keeps
the search affordable on a CPU). The best configuration is then retrained on the full training set
(max 8 epochs) and evaluated **once** on the test set.

## How to reproduce

```bash
pip install -r requirements.txt

# 1. Download "IMDB Dataset.csv" from Kaggle and place it in data/
# 2. Preprocess + build the Word2Vec matrix (first run downloads ~1.6 GB of vectors)
python prepare_data.py

# 3. Train / tune / evaluate each model (writes results into its folder)
python models/00_baseline_tfidf/train.py
python models/01_bilstm/train.py
python models/02_gru/train.py
python models/03_cnn1d/train.py
python models/04_transformer/train.py
```

Results in this repository were produced on CPU only (2 cores). Per-model tuning took 10–22
minutes and final training 6.5–10 minutes. Environment: Python 3.13, TensorFlow 2.22 / Keras 3.16,
Keras Tuner 1.4.8, Gensim 4.4, scikit-learn 1.9. The random seed is fixed (42), but small
run-to-run differences are normal with multi-threaded TensorFlow on CPU.
