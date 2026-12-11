"""Shared training pipeline: hyperparameter search -> final training -> test evaluation -> results files.

Every model folder only has to define `build_model(hp, embedding_matrix)` and a SEARCH config;
this module does the rest identically for all models so the comparison is fair.
"""
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import keras_tuner as kt
import matplotlib
import matplotlib.ticker
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config  # noqa: E402
from .data import load_processed  # noqa: E402


# --------------------------------------------------------------------------- building blocks
def pretrained_embedding(embedding_matrix, trainable, name="word2vec_embedding"):
    """Embedding layer initialised with the Word2Vec matrix.
    trainable=False keeps the pretrained vectors frozen; True fine-tunes them on IMDB."""
    vocab_size, dim = embedding_matrix.shape
    return keras.layers.Embedding(
        vocab_size, dim,
        embeddings_initializer=keras.initializers.Constant(embedding_matrix),
        trainable=trainable, mask_zero=False, name=name)


def make_optimizer(hp, lr_range=(1e-4, 3e-3)):
    """Optimizer choice + learning rate + gradient clipping (all tunable)."""
    lr = hp.Float("learning_rate", *lr_range, sampling="log")
    name = hp.Choice("optimizer", ["adam", "rmsprop"])
    if name == "adam":
        return keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0)
    return keras.optimizers.RMSprop(learning_rate=lr, clipnorm=1.0)


def compile_binary(model, hp, lr_range=(1e-4, 3e-3)):
    model.compile(optimizer=make_optimizer(hp, lr_range), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def training_callbacks(patience=2):
    return [
        # stop when validation loss stops improving and roll back to the best epoch
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        # halve the learning rate when validation loss plateaus
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-5),
    ]


# --------------------------------------------------------------------------- pipeline
def run(model_dir, model_name, build_model, search):
    """search = dict(max_trials, tune_epochs, tune_train_size, final_epochs, batch_size)."""
    keras.utils.set_random_seed(config.SEED)
    out = Path(model_dir)
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te), emb, _ = load_processed()

    # ---- 1) Hyperparameter search (random search on a training subset to keep CPU time reasonable)
    n = search["tune_train_size"]
    idx = np.random.default_rng(config.SEED).permutation(len(X_tr))[:n]
    tuner = kt.RandomSearch(
        lambda hp: build_model(hp, emb),
        objective="val_accuracy",
        max_trials=search["max_trials"],
        seed=config.SEED,
        directory=str(out / "tuner_logs"),
        project_name=model_name,
        overwrite=True,
    )
    t0 = time.time()
    tuner.search(X_tr[idx], y_tr[idx], validation_data=(X_va, y_va),
                 epochs=search["tune_epochs"], batch_size=search["batch_size"],
                 callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=1)], verbose=2)
    tune_minutes = (time.time() - t0) / 60

    trials = []
    for t in tuner.oracle.get_best_trials(num_trials=search["max_trials"]):
        trials.append({"trial": t.trial_id, "val_accuracy": t.score, "hyperparameters": t.hyperparameters.values})
    best_hp = tuner.get_best_hyperparameters(1)[0]
    print("Best hyperparameters:", best_hp.values)

    # ---- 2) Retrain the best configuration on the FULL training set
    keras.utils.set_random_seed(config.SEED)
    model = build_model(best_hp, emb)
    t0 = time.time()
    history = model.fit(X_tr, y_tr, validation_data=(X_va, y_va),
                        epochs=search["final_epochs"], batch_size=search["batch_size"],
                        callbacks=training_callbacks(), verbose=2)
    train_minutes = (time.time() - t0) / 60

    # ---- 3) Evaluate once on the held-out test set
    proba = model.predict(X_te, batch_size=256, verbose=0).ravel()
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_te, pred),
        "precision": precision_score(y_te, pred),
        "recall": recall_score(y_te, pred),
        "f1": f1_score(y_te, pred),
        "roc_auc": roc_auc_score(y_te, proba),
    }
    cm = confusion_matrix(y_te, pred).tolist()
    report = classification_report(y_te, pred, target_names=["negative", "positive"], digits=4)

    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    results = {
        "model": model_name,
        "test_metrics": metrics,
        "confusion_matrix": {"labels": ["negative", "positive"], "matrix": cm},
        "best_hyperparameters": best_hp.values,
        "tuning": {"method": "Keras Tuner RandomSearch", "objective": "val_accuracy",
                   "trials": trials, "train_subset_size": n, "epochs_per_trial": search["tune_epochs"],
                   "minutes": round(tune_minutes, 1)},
        "final_training": {"epochs_run": len(history.history["loss"]), "best_epoch": best_epoch,
                           "max_epochs": search["final_epochs"], "batch_size": search["batch_size"],
                           "minutes": round(train_minutes, 1),
                           "history": {k: [float(v) for v in vals] for k, vals in history.history.items()}},
        "params": {"total": int(model.count_params()),
                   "trainable": int(sum(np.prod(w.shape) for w in model.trainable_weights))},
    }
    with open(out / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)

    plot_history(history.history, out / "training_curves.png", model_name)
    write_results_md(out / "results.md", results, report)
    with open(out / "model_summary.txt", "w") as f:
        model.summary(print_fn=lambda s, **k: f.write(s + "\n"))
    print(json.dumps(metrics, indent=2))
    return results


def plot_history(h, path, title):
    epochs = range(1, len(h["loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(epochs, h["loss"], "o-", label="train")
    ax[0].plot(epochs, h["val_loss"], "o-", label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(epochs, h["accuracy"], "o-", label="train")
    ax[1].plot(epochs, h["val_accuracy"], "o-", label="validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    for a in ax:
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.2e}" if 0 < abs(v) < 0.01 else f"{v:.4g}"
    return str(v)


def write_results_md(path, r, report):
    m = r["test_metrics"]
    cm = r["confusion_matrix"]["matrix"]
    ft = r["final_training"]
    lines = [
        f"# Results — {r['model']}", "",
        "## Test-set performance (9,917 held-out reviews)", "",
        "| Metric | Value |", "|---|---|",
        *[f"| {k.replace('_', ' ').title()} | {v:.4f} |" for k, v in m.items()], "",
        "## Confusion matrix", "",
        "| | Predicted negative | Predicted positive |", "|---|---|---|",
        f"| **Actual negative** | {cm[0][0]} | {cm[0][1]} |",
        f"| **Actual positive** | {cm[1][0]} | {cm[1][1]} |", "",
        "## Classification report", "", "```", report.rstrip(), "```", "",
        "## Best hyperparameters (from tuning)", "",
        "| Hyperparameter | Value |", "|---|---|",
        *[f"| {k} | {_fmt(v)} |" for k, v in r["best_hyperparameters"].items()], "",
        "## Hyperparameter search — all trials", "",
        f"{r['tuning']['method']}, {len(r['tuning']['trials'])} trials, "
        f"{r['tuning']['epochs_per_trial']} epochs each on a {r['tuning']['train_subset_size']:,}-review "
        f"training subset, scored on validation accuracy.", "",
        "| Trial | Val. accuracy | Hyperparameters |", "|---|---|---|",
        *[f"| {t['trial']} | {t['val_accuracy']:.4f} | "
          + ", ".join(f"{k}={_fmt(v)}" for k, v in t["hyperparameters"].items()) + " |"
          for t in r["tuning"]["trials"]], "",
        "## Final training", "",
        f"- Trained on the full training set (34,706 reviews), validated on 4,959 reviews",
        f"- Ran {ft['epochs_run']} of max {ft['max_epochs']} epochs (early stopping); best epoch: {ft['best_epoch']}",
        f"- Batch size {ft['batch_size']}; training time {ft['minutes']} min on CPU",
        f"- Parameters: {r['params']['total']:,} total, {r['params']['trainable']:,} trainable", "",
        "| Epoch | Train loss | Train acc | Val loss | Val acc |", "|---|---|---|---|---|",
        *[f"| {i+1} | {ft['history']['loss'][i]:.4f} | {ft['history']['accuracy'][i]:.4f} | "
          f"{ft['history']['val_loss'][i]:.4f} | {ft['history']['val_accuracy'][i]:.4f} |"
          for i in range(ft["epochs_run"])], "",
        "![Training curves](training_curves.png)", "",
    ]
    Path(path).write_text("\n".join(lines))
