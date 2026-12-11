"""
run_preprocessing.py

Preprocess the Reddit dataset.

Workflow
--------
reddit_raw.csv
        ↓
Cleaning
        ↓
reddit_clean.csv

Usage
-----
python scripts/run_preprocessing.py [--input PATH] [--output PATH]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bparadigm.paths import REDDIT_ARCHIVE_CSV, REDDIT_CLEAN  # noqa: E402

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------

INPUT_FILE = REDDIT_ARCHIVE_CSV     # raw_data/reddit/reddit_raw.csv
OUTPUT_FILE = REDDIT_CLEAN          # raw_data/processed/reddit/reddit_clean.csv

MIN_TEXT_LENGTH = 10

REQUIRED_COLUMNS = ["title", "selftext", "subreddit", "score", "created_utc"]

OUTPUT_COLUMNS = [
    "title",
    "selftext",
    "text",
    "subreddit",
    "score",
    "created_utc",
]


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning steps to a raw Reddit DataFrame and return a new one."""

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    # Remove duplicate posts
    df = df.drop_duplicates()
    print(f"Rows after duplicate removal: {len(df):,}")

    # Fill missing values (copy so we never write into a slice)
    df = df.copy()
    df["title"] = df["title"].fillna("")
    df["selftext"] = df["selftext"].fillna("")

    # Remove deleted / removed posts
    df = df[
        ~df["selftext"].isin(
            [
                "[removed]",
                "[deleted]",
            ]
        )
    ].copy()

    # Clean whitespace
    for column in ("title", "selftext"):
        df[column] = (
            df[column]
            .astype(str)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

    # Create text column
    df["text"] = (
        (df["title"] + " " + df["selftext"])
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    # Remove empty and very short posts
    df = df[df["text"] != ""]
    df = df[df["text"].str.len() >= MIN_TEXT_LENGTH]

    # Keep required columns and reset index
    return df[OUTPUT_COLUMNS].reset_index(drop=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", type=Path, default=INPUT_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    args = parser.parse_args(argv)

    if not args.input.exists():
        raise SystemExit(
            f"Input file not found: {args.input}\n"
            "Create it first with notebooks/07_reddit_loader.ipynb "
            "(bparadigm.reddit_loader.load_reddit_dataset)."
        )

    print("Loading Reddit dataset...")
    df = pd.read_csv(args.input)

    # Store the original row count before any preprocessing
    original_rows = len(df)
    print(f"Loaded {original_rows:,} rows")

    df = preprocess(df)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    print()
    print("=" * 60)
    print("Preprocessing Complete")
    print("=" * 60)
    print(f"Original rows        : {original_rows:,}")
    print(f"Rows after cleaning  : {len(df):,}")
    print(f"Rows removed         : {original_rows - len(df):,}")
    print(f"Saved file           : {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
