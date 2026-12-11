"""Build an embedding matrix from pretrained Word2Vec vectors (Gensim)."""
import numpy as np
import gensim.downloader as api

from . import config


def build_embedding_matrix(vocab, vocab_size=config.VOCAB_SIZE):
    """Row i holds the Word2Vec vector of the word whose index is i.

    - Google News Word2Vec is case-sensitive, so we try 'word', then 'Word', then 'WORD'.
    - Words not found get a small random vector (so they can still be learned if the
      embedding layer is fine-tuned). Row 0 (padding) stays all zeros.
    """
    print(f"Loading {config.W2V_NAME} (first run downloads ~1.6 GB)...")
    kv = api.load(config.W2V_NAME)

    rng = np.random.default_rng(config.SEED)
    matrix = rng.normal(0, 0.05, size=(vocab_size, config.EMBED_DIM)).astype("float32")
    matrix[0] = 0.0
    hits = 0
    for word, idx in vocab.items():
        for cand in (word, word.capitalize(), word.upper()):
            if cand in kv.key_to_index:
                matrix[idx] = kv[cand]
                hits += 1
                break
    coverage = hits / len(vocab)
    print(f"Word2Vec coverage: {hits}/{len(vocab)} words ({coverage:.1%})")
    return matrix, coverage
