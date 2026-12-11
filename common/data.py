"""Loading, cleaning, tokenizing and splitting the IMDB reviews."""
import json
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

_HTML = re.compile(r"<[^>]+>")
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")   # words, keeps contractions like don't / isn't


def clean_text(text: str) -> str:
    """Lowercase, strip HTML tags such as <br />."""
    text = _HTML.sub(" ", text)
    return text.lower()


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(clean_text(text))


def load_splits():
    """Return (texts, labels) for train / val / test. Labels: 1 = positive, 0 = negative."""
    df = pd.read_csv(config.DATA_CSV)
    df = df.drop_duplicates(subset="review").reset_index(drop=True)   # dataset has ~400 duplicate reviews
    y = (df["sentiment"] == "positive").astype("int32").values
    X = df["review"].values

    X_trval, X_test, y_trval, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.SEED)
    val_frac = config.VAL_SIZE / (1 - config.TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trval, y_trval, test_size=val_frac, stratify=y_trval, random_state=config.SEED)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def build_vocab(token_lists, vocab_size=config.VOCAB_SIZE):
    """Word -> index, built from the TRAINING set only (no test leakage). 0 = <pad>, 1 = <oov>."""
    counts = Counter(tok for toks in token_lists for tok in toks)
    words = [w for w, _ in counts.most_common(vocab_size - 2)]
    return {w: i + 2 for i, w in enumerate(words)}


def to_sequences(token_lists, vocab, max_len=config.MAX_LEN):
    """Map tokens to ids, then pad/truncate to max_len (keeping the START of each review)."""
    out = np.zeros((len(token_lists), max_len), dtype="int32")
    for i, toks in enumerate(token_lists):
        ids = [vocab.get(t, 1) for t in toks[:max_len]]
        out[i, :len(ids)] = ids
    return out


def load_processed():
    """Load the arrays written by prepare_data.py."""
    d = np.load(config.PROCESSED_DIR / "sequences.npz")
    emb = np.load(config.PROCESSED_DIR / "embedding_matrix.npy")
    with open(config.PROCESSED_DIR / "vocab.json") as f:
        vocab = json.load(f)
    return (d["X_train"], d["y_train"]), (d["X_val"], d["y_val"]), (d["X_test"], d["y_test"]), emb, vocab
