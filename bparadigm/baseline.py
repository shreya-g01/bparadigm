"""Baseline sentiment model — training and evaluation (notebooks 03, 04, 05).

The model is a scikit-learn Pipeline: TF-IDF features -> Logistic Regression.
It is saved whole (vectorizer + classifier) to models/baseline/model.joblib,
which is what bparadigm.sentiment.load_model() and the API load.

Hyper-parameters and metric definitions are copied from the notebooks; the
REFERENCE_* values are the numbers those notebooks printed when the original
model was trained, so a rebuild can be checked against them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from bparadigm.sentiment import clean_text

LABELS = ["Negative", "Positive"]

# Printed by notebooks 01-05 on the original run (2026-07).
REFERENCE_DATA = {
    "raw_rows": 21214,
    "clean_rows": 20406,
    "train_rows": 15664,
    "test_rows": 3917,
    "vocabulary_size": 110597,
}
REFERENCE_METRICS = {
    "accuracy": 0.9523,
    "positive_f1": 0.9135,
    "macro_f1": 0.9403,
    "floor_accuracy": 0.723,
    "confusion_matrix": [[2743, 89], [98, 987]],
}
REFERENCE_TWEETEVAL = {
    "n": 6347,
    "accuracy": 0.6234,
    "positive_f1": 0.6195,
    "macro_f1": 0.6234,
    "floor_accuracy": 0.6258,
}


def build_pipeline() -> Pipeline:
    """Notebook 03's pipeline, unchanged."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.9,
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        )),
    ])


def train_baseline(train: pd.DataFrame) -> Pipeline:
    """Fit on the TRAIN split only (columns: text, label)."""
    pipe = build_pipeline()
    pipe.fit(train["text"], train["label"])
    return pipe


def _scores(y_true, y_pred) -> dict:
    majority = pd.Series(y_true).value_counts().idxmax()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "positive_f1": round(float(f1_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "floor_accuracy": round(float(accuracy_score(y_true, [majority] * len(y_true))), 4),
    }


def evaluate_in_domain(pipe: Pipeline, test: pd.DataFrame) -> dict:
    """Notebook 04: metrics on the sealed Amazon test split (metrics.json)."""
    y_pred = pipe.predict(test["text"])
    metrics = _scores(test["label"], y_pred)
    metrics["confusion_matrix"] = confusion_matrix(test["label"], y_pred, labels=[0, 1]).tolist()
    metrics["labels"] = LABELS
    return metrics


def prepare_tweeteval(df: pd.DataFrame) -> pd.DataFrame:
    """Notebook 05: drop neutral (1), map 0->0 and 2->1, clean as for Amazon."""
    df = df[df["label"] != 1].copy()
    df["label"] = df["label"].map({0: 0, 2: 1})
    df["text"] = df["text"].map(clean_text)
    return df[df["text"].str.len() > 0]


def evaluate_tweeteval(pipe: Pipeline, tweets: pd.DataFrame, indomain_macro_f1: float) -> dict:
    """Notebook 05: out-of-domain metrics (tweeteval_metrics.json)."""
    df = prepare_tweeteval(tweets)
    scores = _scores(df["label"], pipe.predict(df["text"]))
    return {
        "dataset": "tweeteval_sentiment_test_binary",
        "n": int(len(df)),
        **scores,
        "indomain_macro_f1": indomain_macro_f1,
        "generalization_gap": round(indomain_macro_f1 - scores["macro_f1"], 4),
    }


def top_features(pipe: Pipeline, k: int = 12) -> tuple[list[str], list[str]]:
    """Notebook 04's sanity check: strongest positive / negative n-grams."""
    feats = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    coef = pipe.named_steps["clf"].coef_[0]
    return list(feats[np.argsort(coef)[-k:][::-1]]), list(feats[np.argsort(coef)[:k]])


def compare(actual: dict, reference: dict) -> list[str]:
    """Human-readable lines comparing a result with the notebook's numbers."""
    lines = []
    for key, ref in reference.items():
        got = actual.get(key)
        same = got == ref if not isinstance(ref, float) else got is not None and abs(got - ref) < 1e-4
        lines.append(f"  {'OK  ' if same else 'DIFF'} {key}: {got}  (notebook: {ref})")
    return lines
