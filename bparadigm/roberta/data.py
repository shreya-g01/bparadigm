"""Load the sentiment training / evaluation data for transformer models.

Uses the project's own files (the same ones the baseline and MiniLM used):

    raw_data/processed/train.csv, test.csv      columns: text, label (0/1)
    raw_data/tweeteval/sentiment_test.csv        columns: text, label (0/1/2)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bparadigm.roberta.labels import tweeteval_to_binary
from bparadigm.roberta.text import clean_text_html
from bparadigm.utils import get_logger

logger = get_logger(__name__)


def _read(path: str | Path, required: tuple[str, ...] = ("text", "label")) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Create the Amazon split with: python scripts/prepare_dataset.py; "
            "TweetEval with: python scripts/download_datasets.py"
        )
    df = pd.read_csv(path, encoding="utf-8")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    return df


def _sample(df: pd.DataFrame, sample_size: int | None, seed: int) -> pd.DataFrame:
    """Stratified sample of at most ``sample_size`` rows (all rows if None)."""
    if sample_size is None or sample_size >= len(df):
        return df.reset_index(drop=True)
    if sample_size < 1:
        raise ValueError("sample_size must be >= 1")
    # Stratified: each label keeps its share of the file (rounded up so that
    # small classes are not lost), then the result is trimmed to size.
    frac = min(1.0, sample_size / len(df) * 1.05)
    sampled = df.groupby("label").sample(frac=frac, random_state=seed)
    return sampled.sample(frac=1, random_state=seed).head(sample_size).reset_index(drop=True)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["text"] = out["text"].map(clean_text_html)
    return out[out["text"].str.len() > 0].reset_index(drop=True)


def load_labelled_split(path: str | Path, sample_size: int | None = None,
                        seed: int = 42) -> pd.DataFrame:
    """Amazon split (text, label 0/1): cleaned and optionally sampled."""
    df = _read(path)
    labels = set(pd.to_numeric(df["label"], errors="coerce").dropna().astype(int))
    if not labels <= {0, 1}:
        raise ValueError(f"{path}: expected binary labels 0/1, found {sorted(labels)}")
    df = df.assign(label=df["label"].astype(int))
    out = _sample(_clean(df[["text", "label"]]), sample_size, seed)
    logger.info("Loaded %d rows from %s", len(out), path)
    return out


def load_tweeteval_binary(path: str | Path, sample_size: int | None = None,
                          seed: int = 42) -> pd.DataFrame:
    """TweetEval sentiment split with Neutral removed, labels mapped to 0/1."""
    df = tweeteval_to_binary(_read(path))
    out = _sample(_clean(df[["text", "label"]]), sample_size, seed)
    logger.info("Loaded %d binary TweetEval rows from %s", len(out), path)
    return out
