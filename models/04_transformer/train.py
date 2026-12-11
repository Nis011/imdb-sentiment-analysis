"""Model 4 — Transformer encoder with pretrained Word2Vec embeddings + learned positional embeddings.

    python models/04_transformer/train.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import keras  # noqa: E402
from keras import layers, ops  # noqa: E402

from common import config  # noqa: E402
from common.train_utils import compile_binary, pretrained_embedding, run  # noqa: E402


@keras.saving.register_keras_serializable()
class PositionalEmbedding(layers.Layer):
    """Adds a learned position vector to each token vector (attention alone ignores word order)."""

    def __init__(self, max_len, dim, **kwargs):
        super().__init__(**kwargs)
        self.max_len, self.dim = max_len, dim
        self.pos = layers.Embedding(max_len, dim)

    def call(self, x):
        positions = ops.arange(0, ops.shape(x)[1])
        return x + self.pos(positions)

    def get_config(self):
        return {**super().get_config(), "max_len": self.max_len, "dim": self.dim}


def transformer_block(x, d_model, heads, ff_dim, dropout, mask):
    """Post-norm Transformer encoder block: self-attention + feed-forward, each with residual + LayerNorm."""
    attn = layers.MultiHeadAttention(num_heads=heads, key_dim=d_model // heads, dropout=dropout)(
        x, x, attention_mask=mask)
    x = layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(dropout)(attn))
    ff = layers.Dense(ff_dim, activation="relu")(x)
    ff = layers.Dense(d_model)(ff)
    return layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(dropout)(ff))


def build_model(hp, embedding_matrix):
    inputs = keras.Input(shape=(config.MAX_LEN,), dtype="int32")
    # padding mask so attention ignores the 0-padding positions: shape (batch, 1, seq)
    mask = layers.Lambda(lambda t: ops.expand_dims(ops.not_equal(t, 0), 1))(inputs)

    x = pretrained_embedding(embedding_matrix, trainable=hp.Boolean("fine_tune_embeddings"))(inputs)
    d_model = hp.Choice("d_model", [64, 128])
    x = layers.Dense(d_model)(x)                 # project 300-d Word2Vec -> model width
    x = PositionalEmbedding(config.MAX_LEN, d_model)(x)
    dropout = hp.Float("dropout", 0.1, 0.3, step=0.1)
    x = layers.Dropout(dropout)(x)

    for _ in range(hp.Int("num_blocks", 1, 2)):
        x = transformer_block(x, d_model, hp.Choice("num_heads", [2, 4]),
                              hp.Choice("ff_dim", [128, 256]), dropout, mask)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(hp.Float("dense_dropout", 0.2, 0.5, step=0.1))(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return compile_binary(keras.Model(inputs, outputs, name="transformer"), hp)


SEARCH = dict(max_trials=8, tune_epochs=3, tune_train_size=10000, final_epochs=8, batch_size=128)

if __name__ == "__main__":
    run(HERE, "Transformer encoder + Word2Vec", build_model, SEARCH)
