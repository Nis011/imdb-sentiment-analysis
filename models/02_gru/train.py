"""Model 2 — GRU (1 or 2 stacked layers, tuned) with pretrained Word2Vec embeddings.

    python models/02_gru/train.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import keras  # noqa: E402
from keras import layers  # noqa: E402

from common import config  # noqa: E402
from common.train_utils import compile_binary, pretrained_embedding, run  # noqa: E402


def build_model(hp, embedding_matrix):
    inputs = keras.Input(shape=(config.MAX_LEN,), dtype="int32")
    x = pretrained_embedding(embedding_matrix, trainable=hp.Boolean("fine_tune_embeddings"))(inputs)
    x = layers.SpatialDropout1D(hp.Float("embedding_dropout", 0.1, 0.4, step=0.1))(x)

    units = hp.Choice("gru_units", [32, 64, 128])
    n_layers = hp.Int("gru_layers", 1, 2)
    rec_drop = hp.Float("gru_input_dropout", 0.0, 0.3, step=0.1)   # dropout on each GRU layer's inputs
    for i in range(n_layers):
        # every GRU returns the full sequence: stacked layers need it, and the last one is pooled (avg + max)
        x = layers.GRU(units, return_sequences=True, dropout=rec_drop)(x)
    avg = layers.GlobalAveragePooling1D()(x)
    mx = layers.GlobalMaxPooling1D()(x)
    x = layers.Concatenate()([avg, mx])
    x = layers.Dropout(hp.Float("dense_dropout", 0.2, 0.5, step=0.1))(x)
    x = layers.Dense(hp.Choice("dense_units", [32, 64]), activation="relu",
                     kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return compile_binary(keras.Model(inputs, outputs, name="gru"), hp)


SEARCH = dict(max_trials=8, tune_epochs=3, tune_train_size=10000, final_epochs=8, batch_size=128)

if __name__ == "__main__":
    run(HERE, "GRU + Word2Vec", build_model, SEARCH)
