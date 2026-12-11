"""Model 0 — Classical baseline: TF-IDF (unigrams + bigrams) + Logistic Regression.

Not a deep-learning model; it is here as a reference point so we can tell whether the neural
models actually beat a strong, simple method. Uses the same train/val/test split.

    python models/00_baseline_tfidf/train.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             f1_score, precision_score, recall_score, roc_auc_score)

from common.data import clean_text, load_splits  # noqa: E402


def main():
    (Xtr, ytr), (Xva, yva), (Xte, yte) = load_splits()
    vec = TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), min_df=2, max_features=200_000,
                          sublinear_tf=True)
    Vtr, Vva, Vte = vec.fit_transform(Xtr), vec.transform(Xva), vec.transform(Xte)

    # tune the regularisation strength C on the validation set
    trials = []
    for C in [0.5, 1, 2, 4, 8, 16, 32, 64]:
        clf = LogisticRegression(C=C, max_iter=2000).fit(Vtr, ytr)
        trials.append({"C": C, "val_accuracy": accuracy_score(yva, clf.predict(Vva))})
    best_C = max(trials, key=lambda t: t["val_accuracy"])["C"]
    clf = LogisticRegression(C=best_C, max_iter=2000).fit(Vtr, ytr)

    proba = clf.predict_proba(Vte)[:, 1]
    pred = (proba >= 0.5).astype(int)
    m = {"accuracy": accuracy_score(yte, pred), "precision": precision_score(yte, pred),
         "recall": recall_score(yte, pred), "f1": f1_score(yte, pred), "roc_auc": roc_auc_score(yte, proba)}
    cm = confusion_matrix(yte, pred).tolist()
    report = classification_report(yte, pred, target_names=["negative", "positive"], digits=4)

    with open(HERE / "results.json", "w") as f:
        json.dump({"model": "TF-IDF + Logistic Regression", "test_metrics": m,
                   "confusion_matrix": {"labels": ["negative", "positive"], "matrix": cm},
                   "best_hyperparameters": {"C": best_C}, "tuning": {"trials": trials},
                   "n_features": len(vec.vocabulary_)}, f, indent=2, default=float)

    lines = ["# Results — TF-IDF + Logistic Regression (baseline)", "",
             "## Test-set performance (9,917 held-out reviews)", "", "| Metric | Value |", "|---|---|",
             *[f"| {k.replace('_', ' ').title()} | {v:.4f} |" for k, v in m.items()], "",
             "## Confusion matrix", "", "| | Predicted negative | Predicted positive |", "|---|---|---|",
             f"| **Actual negative** | {cm[0][0]} | {cm[0][1]} |",
             f"| **Actual positive** | {cm[1][0]} | {cm[1][1]} |", "",
             "## Classification report", "", "```", report.rstrip(), "```", "",
             "## Tuning of C (inverse regularisation strength) on the validation set", "",
             "| C | Val. accuracy |", "|---|---|", *[f"| {t['C']} | {t['val_accuracy']:.4f} |" for t in trials], "",
             f"Best C = {best_C}; vocabulary of {len(vec.vocabulary_):,} unigrams + bigrams.", ""]
    (HERE / "results.md").write_text("\n".join(lines))
    print(json.dumps(m, indent=2), "best C:", best_C)


if __name__ == "__main__":
    np.random.seed(42)
    main()
