"""Business-category topic classifier (Model 3 of the original design).

Predicts one of seven business categories for a post or review:

    Product Quality, Battery, Customer Service, Delivery, Pricing, Features, Design

Two candidate models, trained on the same labelled split and compared on
macro-F1 (the better one is recorded as selected):

* ``sklearn``    — TF-IDF + logistic regression (fast, CPU, no download)
* ``distilbert`` — fine-tuned distilbert-base-uncased (reuses the generic
  transformer trainer in bparadigm.roberta.train; ~250 MB download)

STATUS: the code is complete, but no model can be trained yet because the
project has no posts labelled with these categories. BERTopic topics are
unsupervised and do not map one-to-one onto the categories, so they are not
used as labels. Labels must come from people. scripts/export_for_labelling.py
writes a worksheet of real posts to label; once
``raw_data/labelled/topic_categories.csv`` exists (columns: text, category),
scripts/train_topic_classifier.py trains and saves the models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from bparadigm.paths import MODELS, RAW_DATA
from bparadigm.sentiment import clean_text
from bparadigm.utils import get_logger

logger = get_logger(__name__)

BUSINESS_CATEGORIES = [
    "Product Quality", "Battery", "Customer Service", "Delivery",
    "Pricing", "Features", "Design",
]
CATEGORY2ID = {c: i for i, c in enumerate(BUSINESS_CATEGORIES)}
ID2CATEGORY = dict(enumerate(BUSINESS_CATEGORIES))

LABELLED_DATA = RAW_DATA / "labelled" / "topic_categories.csv"
CLASSIFIER_DIR = MODELS / "topic_classifier"
SKLEARN_MODEL = CLASSIFIER_DIR / "sklearn" / "model.joblib"
DISTILBERT_DIR = CLASSIFIER_DIR / "distilbert"

# Below this many examples per category the comparison is not meaningful.
MIN_EXAMPLES_PER_CATEGORY = 20
TEST_SIZE = 0.2
RANDOM_STATE = 42


class LabelledDataUnavailable(FileNotFoundError):
    """The human-labelled category file does not exist yet."""


class TopicClassifierUnavailable(FileNotFoundError):
    """No trained category classifier has been saved."""


def _normalise_category(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    lookup = {c.lower(): c for c in BUSINESS_CATEGORIES}
    return lookup.get(value.strip().lower())


def validate_labelled_frame(df: pd.DataFrame,
                            min_per_category: int = MIN_EXAMPLES_PER_CATEGORY) -> pd.DataFrame:
    """Check and clean a labelled frame; returns text, category, label.

    Raises ValueError explaining exactly what is wrong (missing columns,
    unknown categories, too few examples per category).
    """
    missing = [c for c in ("text", "category") if c not in df.columns]
    if missing:
        raise ValueError(f"Labelled data needs columns text, category; missing {missing}")
    work = df[["text", "category"]].copy()
    work = work[work["category"].notna() & (work["category"].astype(str).str.strip() != "")]
    if work.empty:
        raise ValueError("No labelled rows: every 'category' cell is empty.")
    normalised = work["category"].map(_normalise_category)
    unknown = sorted(set(work.loc[normalised.isna(), "category"].astype(str)))
    if unknown:
        raise ValueError(f"Unknown categories {unknown}; allowed: {BUSINESS_CATEGORIES}")
    work["category"] = normalised
    work["text"] = work["text"].map(clean_text)
    work = work[work["text"].str.len() > 0].drop_duplicates(subset="text")
    counts = work["category"].value_counts()
    too_few = {c: int(counts.get(c, 0)) for c in BUSINESS_CATEGORIES
               if counts.get(c, 0) < min_per_category}
    if too_few:
        raise ValueError(
            f"Need at least {min_per_category} labelled examples per category; "
            f"too few for: {too_few}. Label more posts before training."
        )
    work["label"] = work["category"].map(CATEGORY2ID).astype(int)
    return work.reset_index(drop=True)


def load_labelled_data(path: str | Path = LABELLED_DATA,
                       min_per_category: int = MIN_EXAMPLES_PER_CATEGORY) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise LabelledDataUnavailable(
            f"No labelled category data at {path}. The topic classifier needs posts labelled "
            f"by people with one of {BUSINESS_CATEGORIES}. Create a worksheet with "
            "python scripts/export_for_labelling.py, fill in the 'category' column, and save "
            f"it as {path}. See docs/topic_classifier.md."
        )
    return validate_labelled_frame(pd.read_csv(path, encoding="utf-8"), min_per_category)


def split_labelled(df: pd.DataFrame, test_size: float = TEST_SIZE,
                   random_state: int = RANDOM_STATE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split (same rule as the sentiment data)."""
    return train_test_split(df, test_size=test_size, stratify=df["label"],
                            random_state=random_state)


def build_sklearn_classifier() -> Pipeline:
    """TF-IDF + multinomial logistic regression (mirrors the sentiment baseline)."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def train_sklearn_classifier(train_df: pd.DataFrame, test_df: pd.DataFrame,
                             pipeline: Pipeline | None = None) -> tuple[Pipeline, dict]:
    """Fit on train_df, evaluate on test_df; returns (pipeline, report)."""
    from bparadigm.roberta.evaluate import build_evaluation_report

    pipe = pipeline or build_sklearn_classifier()
    pipe.fit(train_df["text"], train_df["label"])
    report = build_evaluation_report(test_df["label"].to_numpy(),
                                     pipe.predict(test_df["text"]), BUSINESS_CATEGORIES)
    return pipe, report


def select_best(reports: dict[str, dict]) -> str:
    """Name of the candidate with the highest macro-F1 (ties: first given)."""
    if not reports:
        raise ValueError("No candidate results to compare")
    return max(reports, key=lambda name: reports[name]["macro_f1"])


class CategoryClassifier:
    """Inference with a saved classifier (sklearn joblib or transformer folder)."""

    def __init__(self, predict_proba, kind: str):
        self._predict_proba = predict_proba
        self.kind = kind

    @classmethod
    def load(cls, sklearn_path: str | Path = SKLEARN_MODEL,
             distilbert_dir: str | Path = DISTILBERT_DIR,
             prefer: str | None = None) -> "CategoryClassifier":
        """Load the selected model (selection.json) or whichever one exists."""
        import json

        sklearn_path, distilbert_dir = Path(sklearn_path), Path(distilbert_dir)
        selection = sklearn_path.parent.parent / "selection.json"
        if prefer is None and selection.exists():
            prefer = json.loads(selection.read_text(encoding="utf-8")).get("selected")
        order = [prefer] if prefer else []
        order += [k for k in ("sklearn", "distilbert") if k not in order]
        for kind in order:
            if kind == "sklearn" and sklearn_path.exists():
                import joblib

                pipe = joblib.load(sklearn_path)
                def sklearn_proba(texts, pipe=pipe):
                    return pipe.predict_proba([clean_text(t) for t in texts])

                return cls(sklearn_proba, "sklearn")
            if kind == "distilbert" and (distilbert_dir / "config.json").exists():
                from bparadigm.roberta.predict import SentimentPredictor

                predictor = SentimentPredictor.from_pretrained_dir(distilbert_dir)

                def proba(texts, predictor=predictor):
                    rows = predictor.predict_batch(list(texts))
                    return [[r["scores"].get(c, 0.0) for c in BUSINESS_CATEGORIES] for r in rows]

                return cls(proba, "distilbert")
        raise TopicClassifierUnavailable(
            "No trained topic classifier. It needs labelled data first: see docs/topic_classifier.md."
        )

    def predict(self, texts: Iterable[str]) -> list[dict]:
        texts = [t if isinstance(t, str) else "" for t in texts]
        if not texts:
            return []
        results = []
        for row in self._predict_proba(texts):
            row = list(row)
            idx = max(range(len(row)), key=row.__getitem__)
            results.append({"category": ID2CATEGORY[idx], "confidence": round(float(row[idx]), 4)})
        return results
