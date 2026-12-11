"""Model 3 — Multi-kernel 1D CNN (Kim-style) with pretrained Word2Vec embeddings.

    python models/03_cnn1d/train.py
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

    filters = hp.Choice("filters", [64, 128])
    l2 = hp.Choice("l2", [0.0, 1e-4, 1e-3])
    branches = []
    # parallel convolutions = n-gram detectors of different widths (e.g. 3-, 4-, 5-word phrases)
    for k in (3, 4, 5):
        b = layers.Conv1D(filters, k, padding="same", use_bias=False,
                          kernel_regularizer=keras.regularizers.l2(l2) if l2 else None)(x)
        b = layers.BatchNormalization()(b)
        b = layers.Activation("relu")(b)
        b = layers.GlobalMaxPooling1D()(b)
        branches.append(b)
    x = layers.Concatenate()(branches)
    x = layers.Dropout(hp.Float("dense_dropout", 0.2, 0.5, step=0.1))(x)
    x = layers.Dense(hp.Choice("dense_units", [32, 64, 128]), activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    # LR capped at 1e-3: a first run picked 2.7e-3 on the small tuning subset and then collapsed
    # to 50% accuracy (constant prediction) when retrained on the full data.
    return compile_binary(keras.Model(inputs, outputs, name="cnn1d"), hp, lr_range=(1e-4, 1e-3))


SEARCH = dict(max_trials=10, tune_epochs=3, tune_train_size=10000, final_epochs=8, batch_size=128)

if __name__ == "__main__":
    run(HERE, "Multi-kernel 1D CNN + Word2Vec", build_model, SEARCH)
