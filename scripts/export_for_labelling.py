"""Write a worksheet of real posts for people to label with business categories.

    python scripts/export_for_labelling.py --per-topic 15

Input : raw_data/processed/reddit_enriched.csv   (real posts with discovered topics)
Output: raw_data/labelled/to_label.csv           text, brand, discovered_topic, category (EMPTY)

Fill the 'category' column with one of:
    Product Quality, Battery, Customer Service, Delivery, Pricing, Features, Design
(leave it empty when none fits), then save the file as
raw_data/labelled/topic_categories.csv and run scripts/train_topic_classifier.py.

The discovered topic is a hint for the labeller only; this script never fills
in categories.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from bparadigm.paths import PROCESSED, RAW_DATA  # noqa: E402

SOURCE = PROCESSED / "reddit_enriched.csv"
OUTPUT = RAW_DATA / "labelled" / "to_label.csv"


def build_worksheet(df: pd.DataFrame, per_topic: int = 15, seed: int = 42) -> pd.DataFrame:
    """Sample up to ``per_topic`` posts from every discovered topic (incl. outliers)."""
    if "text" not in df.columns:
        raise ValueError("Source must have a 'text' column")
    if per_topic < 1:
        raise ValueError("per_topic must be >= 1")
    topic_col = next((c for c in ("topic_label", "topic_name") if c in df.columns), None)
    work = df.copy()
    work["discovered_topic"] = work[topic_col].fillna("(no topic)") if topic_col else "(no topic)"
    sampled = (work.groupby("discovered_topic", group_keys=False)
                   .sample(frac=1, random_state=seed)
                   .groupby("discovered_topic").head(per_topic))
    out = pd.DataFrame({
        "text": sampled["text"],
        "brand": sampled["brand"] if "brand" in sampled else "",
        "discovered_topic": sampled["discovered_topic"],
        "category": "",
    })
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Export real posts for category labelling.")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--per-topic", type=int, default=15)
    args = parser.parse_args(argv)
    if not args.source.exists():
        raise SystemExit(f"Not found: {args.source}")
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists; it may contain your labels. "
                         "Choose another --output.")
    sheet = build_worksheet(pd.read_csv(args.source), args.per_topic)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(args.output, index=False)
    print(f"{len(sheet)} posts -> {args.output} (fill the 'category' column)")


if __name__ == "__main__":
    main()
