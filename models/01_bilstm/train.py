"""Model 1 — Bidirectional LSTM with pretrained Word2Vec embeddings.

    python models/01_bilstm/train.py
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
    # drops whole embedding channels -> regularises better than normal dropout on sequences
    x = layers.SpatialDropout1D(hp.Float("embedding_dropout", 0.1, 0.4, step=0.1))(x)
    x = layers.Bidirectional(layers.LSTM(hp.Choice("lstm_units", [32, 64, 128]), return_sequences=True))(x)
    x = layers.GlobalMaxPooling1D()(x)          # strongest signal from any position in the review
    x = layers.Dropout(hp.Float("dense_dropout", 0.2, 0.5, step=0.1))(x)
    x = layers.Dense(hp.Choice("dense_units", [32, 64]), activation="relu",
                     kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return compile_binary(keras.Model(inputs, outputs, name="bilstm"), hp)


SEARCH = dict(max_trials=8, tune_epochs=3, tune_train_size=10000, final_epochs=8, batch_size=128)

if __name__ == "__main__":
    run(HERE, "BiLSTM + Word2Vec", build_model, SEARCH)
