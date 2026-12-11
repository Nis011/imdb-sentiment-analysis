"""Shared settings used by every model, so all models are compared on the same data."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "IMDB Dataset.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

SEED = 42

# Split: 70% train / 10% validation / 20% test (stratified)
TEST_SIZE = 0.20
VAL_SIZE = 0.10

# Text -> integer sequences
VOCAB_SIZE = 20_000      # keep the 20k most frequent words (index 0 = padding, 1 = OOV)
MAX_LEN = 250            # reviews are truncated / padded to 250 tokens (median review ~ 175 tokens)

# Pretrained embeddings (Gensim downloader name)
W2V_NAME = "word2vec-google-news-300"
EMBED_DIM = 300
