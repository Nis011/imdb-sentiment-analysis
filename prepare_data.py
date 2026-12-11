"""Step 1 — run once before training any model.

Cleans + tokenizes the reviews, builds the vocabulary on the training set,
converts reviews to padded integer sequences and builds the Word2Vec embedding matrix.
Everything is saved to data/processed/ so every model uses exactly the same data.

    python prepare_data.py
"""
import json

import numpy as np

from common import config
from common.data import build_vocab, load_splits, to_sequences, tokenize
from common.embeddings import build_embedding_matrix


def main():
    (Xtr, ytr), (Xva, yva), (Xte, yte) = load_splits()
    print(f"train={len(Xtr)}  val={len(Xva)}  test={len(Xte)}")

    tok_tr = [tokenize(t) for t in Xtr]
    tok_va = [tokenize(t) for t in Xva]
    tok_te = [tokenize(t) for t in Xte]
    lengths = np.array([len(t) for t in tok_tr])
    print(f"review length (tokens): median={np.median(lengths):.0f}  "
          f"mean={lengths.mean():.0f}  90th pct={np.percentile(lengths, 90):.0f}")
    print(f"share of reviews fully kept at MAX_LEN={config.MAX_LEN}: "
          f"{(lengths <= config.MAX_LEN).mean():.1%}")

    vocab = build_vocab(tok_tr)
    emb, coverage = build_embedding_matrix(vocab)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        config.PROCESSED_DIR / "sequences.npz",
        X_train=to_sequences(tok_tr, vocab), y_train=ytr,
        X_val=to_sequences(tok_va, vocab), y_val=yva,
        X_test=to_sequences(tok_te, vocab), y_test=yte,
    )
    np.save(config.PROCESSED_DIR / "embedding_matrix.npy", emb)
    with open(config.PROCESSED_DIR / "vocab.json", "w") as f:
        json.dump(vocab, f)
    with open(config.PROCESSED_DIR / "data_stats.json", "w") as f:
        json.dump({
            "n_train": len(Xtr), "n_val": len(Xva), "n_test": len(Xte),
            "median_len": float(np.median(lengths)), "mean_len": float(lengths.mean()),
            "pct_fully_kept": float((lengths <= config.MAX_LEN).mean()),
            "vocab_size": config.VOCAB_SIZE, "max_len": config.MAX_LEN,
            "w2v_coverage": coverage,
        }, f, indent=2)
    print("Saved to", config.PROCESSED_DIR)


if __name__ == "__main__":
    main()
