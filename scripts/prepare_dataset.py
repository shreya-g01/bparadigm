"""Prepare the Amazon training data (notebooks 01 + 02).

    python scripts/prepare_dataset.py

Input : raw_data/Amazon_Reviews.csv
Output: raw_data/processed/amazon_clean.csv   (text, stars)       notebook 01
        raw_data/processed/train.csv          (text, label)  80%  notebook 02
        raw_data/processed/test.csv           (text, label)  20%  notebook 02

The original Amazon_Reviews.csv is only read, never modified.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bparadigm.baseline import REFERENCE_DATA  # noqa: E402
from bparadigm.paths import AMAZON_CLEAN, AMAZON_RAW, TEST_CSV, TRAIN_CSV  # noqa: E402
from bparadigm.preprocessing import (  # noqa: E402
    clean_amazon_reviews,
    label_and_split,
    leakage_count,
    read_amazon_raw,
)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Prepare the Amazon train/test split.")
    parser.add_argument("--input", type=Path, default=AMAZON_RAW)
    parser.add_argument("--out-dir", type=Path, default=TRAIN_CSV.parent)
    args = parser.parse_args(argv)

    if not args.input.exists():
        raise SystemExit(
            f"Missing training data: {args.input}\n"
            "Download it with:  python scripts/download_datasets.py\n"
            "or see PROJECT_COMPLETION_GUIDE.md, section 7."
        )

    raw = read_amazon_raw(args.input)
    print(f"raw reviews        : {len(raw):,}  (notebook 01: {REFERENCE_DATA['raw_rows']:,})")

    clean = clean_amazon_reviews(raw)
    print(f"after cleaning     : {len(clean):,}  (notebook 01: {REFERENCE_DATA['clean_rows']:,})")
    print("stars              :", clean["stars"].value_counts(dropna=False).sort_index().to_dict())

    train_df, test_df = label_and_split(clean)
    print(f"train / test       : {len(train_df):,} / {len(test_df):,}  "
          f"(notebook 02: {REFERENCE_DATA['train_rows']:,} / {REFERENCE_DATA['test_rows']:,})")
    print("train label share  :", train_df["label"].value_counts(normalize=True).round(3).to_dict())

    leaks = leakage_count(train_df, test_df)
    print(f"test texts in train: {leaks}  (must be 0)")
    if leaks:
        raise SystemExit("Train/test leakage detected; not writing files.")

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out / AMAZON_CLEAN.name, index=False, encoding="utf-8")
    train_df.to_csv(out / TRAIN_CSV.name, index=False, encoding="utf-8")
    test_df.to_csv(out / TEST_CSV.name, index=False, encoding="utf-8")
    print(f"\nSaved {AMAZON_CLEAN.name}, {TRAIN_CSV.name}, {TEST_CSV.name} to {out}")
    print("Next: python scripts/train_sentiment.py")


if __name__ == "__main__":
    main()
