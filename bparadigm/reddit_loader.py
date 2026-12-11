"""
reddit_loader.py

Utilities for loading Reddit submission archives (.zst),
filtering relevant subreddits, and exporting a structured CSV.

Workflow
--------
RS_2019-04.zst
    ↓
load_reddit_dataset()
    ↓
pandas.DataFrame
    ↓
reddit_raw.csv
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Generator

import pandas as pd
import zstandard as zstd
from tqdm import tqdm


DEFAULT_SAMPLE_SIZE = 20_000

ZSTD_MAX_WINDOW_SIZE = 2**31

TARGET_SUBREDDITS = {
    "apple",
    "android",
    "gadgets",
    "googlepixel",
    "oneplus",
    "samsung",
    "technology",
}

OUTPUT_COLUMNS = [
    "title",
    "selftext",
    "text",
    "subreddit",
    "score",
    "created_utc",
]

def reddit_stream(input_file: Path) -> Generator[dict, None, None]:
    """
    Stream a Reddit .zst archive one submission at a time.

    Parameters
    ----------
    input_file : Path
        Path to the Reddit submissions archive.

    Yields
    ------
    dict
        One Reddit submission represented as a Python dictionary.
    """

    with open(input_file, "rb") as file:

        # Pushshift/Arctic-Shift dumps are compressed with a long-distance
        # window (up to 2 GiB). Without raising max_window_size, zstandard
        # fails with "Frame requires too much memory for decoding".
        decompressor = zstd.ZstdDecompressor(max_window_size=ZSTD_MAX_WINDOW_SIZE)

        with decompressor.stream_reader(file) as reader:

            # errors="replace": one bad byte sequence must not abort a
            # multi-GB scan with UnicodeDecodeError.
            text_stream = io.TextIOWrapper(
                reader,
                encoding="utf-8",
                errors="replace",
            )

            for line in text_stream:

                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                # Malformed lines can decode to lists/strings/numbers.
                if isinstance(record, dict):
                    yield record

def filter_post(
    post: dict,
    target_subreddits: set[str],
) -> dict | None:
    """
    Validate and filter a Reddit submission.

    Parameters
    ----------
    post : dict
        Reddit submission.

    target_subreddits : set[str]
        Allowed subreddit names.

    Returns
    -------
    dict | None

        Returns a cleaned dictionary if the post is valid.
        Returns None if the post should be discarded.
    """

    if not isinstance(post, dict):
        return None

    subreddit = _as_text(post.get("subreddit")).lower()

    if subreddit not in target_subreddits:
        return None

    title = _as_text(post.get("title"))
    selftext = _as_text(post.get("selftext"))

    return {
        "title": title,
        "selftext": selftext,
        # Same construction as notebook 07 / scripts/run_preprocessing.py.
        "text": f"{title} {selftext}".strip(),
        "subreddit": subreddit,
        "score": _as_int(post.get("score"), default=0),
        "created_utc": post.get("created_utc"),
    }


def _as_text(value) -> str:
    """Coerce a JSON field to stripped text; None/missing becomes ''."""
    if value is None:
        return ""
    return str(value).strip()


def _as_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def load_reddit_dataset(
    input_file: Path,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    target_subreddits: set[str] = TARGET_SUBREDDITS,
) -> pd.DataFrame:
    """
    Load a Reddit .zst archive into a pandas DataFrame.

    Parameters
    ----------
    input_file : Path
        Path to Reddit archive.

    sample_size : int
        Maximum number of posts to return.

    target_subreddits : set[str]
        Subreddits to keep.

    Returns
    -------
    pandas.DataFrame
    """

    rows = []

    scanned_posts = 0
    matched_posts = 0

    for post in tqdm(
        reddit_stream(input_file),
        desc="Scanning Reddit archive",
    ):

        scanned_posts += 1

        cleaned_post = filter_post(
            post,
            target_subreddits,
        )

        if cleaned_post is None:
            continue

        matched_posts += 1

        rows.append(cleaned_post)

        if len(rows) >= sample_size:
            break

    dataframe = pd.DataFrame(
        rows,
        columns=OUTPUT_COLUMNS,
    )

    print("\nDataset Summary")
    print("-" * 40)
    print(f"Posts scanned     : {scanned_posts:,}")
    print(f"Posts matched     : {matched_posts:,}")
    print(f"Rows returned     : {len(dataframe):,}")
    print("-" * 40)

    return dataframe

def save_reddit_dataset(
    dataframe: pd.DataFrame,
    output_file: Path,
) -> None:
    """
    Save Reddit dataframe to CSV.
    """

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        output_file,
        index=False,
    )

    print(f"\nDataset saved to:\n{output_file}")
