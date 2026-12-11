"""Amazon review preprocessing — the logic of notebooks 01 and 02 as functions.

Each step reproduces a notebook cell exactly (same parsing options, same
cleaning, same label rule, same split seed), so the scripts in scripts/ give
the same train/test files the notebooks produced.

    raw_data/Amazon_Reviews.csv                     (Trustpilot reviews of Amazon)
      -> clean_amazon_reviews()  [notebook 01] ->   raw_data/processed/amazon_clean.csv  (text, stars)
      -> label_and_split()       [notebook 02] ->   raw_data/processed/train.csv, test.csv  (text, label)

Label encoding: 1–2 stars -> 0 (Negative), 4–5 stars -> 1 (Positive),
3 stars dropped as ambiguous.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Single source of truth for cleaning: the API cleans incoming text with this
# same function, so training and serving can never drift apart.
from bparadigm.sentiment import clean_text

RAW_COLUMNS = ["Rating", "Review Text"]
SPLIT_TEST_SIZE = 0.2
SPLIT_RANDOM_STATE = 42


def read_amazon_raw(path: Path | str) -> pd.DataFrame:
    """Read the raw CSV exactly as notebook 01 does (malformed lines skipped)."""
    df = pd.read_csv(path, engine="python", on_bad_lines="skip", encoding="utf-8")
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path} is missing columns {missing}. Expected the Trustpilot 'Amazon "
            "Reviews' export with 'Rating' and 'Review Text' columns."
        )
    return df


def parse_stars(rating: pd.Series) -> pd.Series:
    """'Rated 4 out of 5 stars' -> 4.0; anything unparseable -> NaN."""
    return rating.astype(str).str.extract(r"(\d+)\s+out")[0].astype("float")


def clean_amazon_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Notebook 01: stars, cleaned text, drop empty texts and duplicate texts.

    Returns a frame with columns [text, stars].
    """
    df = df.copy()
    df["stars"] = parse_stars(df["Rating"])
    df["text"] = df["Review Text"].map(clean_text)
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset="text")
    return df[["text", "stars"]]


def stars_to_label(stars):
    """Notebook 02's label rule."""
    if stars in (1, 2):
        return 0  # Negative
    if stars in (4, 5):
        return 1  # Positive
    return None  # 3 stars (ambiguous) or missing -> dropped


def label_and_split(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Notebook 02: binary labels, drop unlabelled rows, stratified 80/20 split."""
    df = clean.copy()
    df["label"] = df["stars"].map(stars_to_label)
    df = df[df["label"].notna()].copy()
    df["label"] = df["label"].astype(int)
    train_df, test_df = train_test_split(
        df[["text", "label"]],
        test_size=SPLIT_TEST_SIZE,
        stratify=df["label"],
        random_state=SPLIT_RANDOM_STATE,
    )
    return train_df, test_df


def leakage_count(train_df: pd.DataFrame, test_df: pd.DataFrame) -> int:
    """Number of test texts that also appear verbatim in train (should be 0)."""
    return int(test_df["text"].isin(set(train_df["text"])).sum())
