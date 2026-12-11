"""Join sentiment with topics and write the insight tables (notebook 09 as a script).

    python scripts/build_insights.py                     # from the research data
    python scripts/build_insights.py --topics raw_data/processed/topic_discovery/reddit_topics.csv \
        --out-dir raw_data/processed/topic_discovery

Input : raw_data/processed/reddit_enriched.csv (default; the notebook-09 output), or
        --topics <reddit_topics.csv> from scripts/run_topic_discovery.py (brand is added)
Output (in --out-dir, default raw_data/processed/):
        brand_results.csv           brand, n, pct_positive   (dashboard "Latest model results")
        topic_sentiment.csv         topic_name, n, pct_positive  (topics with >= 25 posts)
        topic_brand_sentiment.csv   topic_name, brand, n, pct_positive
        reddit_enriched.csv         only when --topics is given; never overwrites the research
                                    copy in raw_data/processed/ unless --overwrite-enriched

Light: pandas only, runs in seconds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from bparadigm.analytics import (  # noqa: E402
    brand_sentiment,
    enrich,
    summary,
    topic_brand_sentiment,
    topic_sentiment,
)
from bparadigm.paths import PROCESSED  # noqa: E402

ENRICHED = PROCESSED / "reddit_enriched.csv"


def build(df: pd.DataFrame, out_dir: Path, min_topic_posts: int = 25) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    brand_sentiment(df).to_csv(out_dir / "brand_results.csv", index=False)
    topic_sentiment(df, min_n=min_topic_posts).to_csv(out_dir / "topic_sentiment.csv", index=False)
    topic_brand_sentiment(df).to_csv(out_dir / "topic_brand_sentiment.csv", index=False)
    return summary(df)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Build brand / topic sentiment insight tables.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--enriched", type=Path, default=None,
                        help=f"enriched corpus (default {ENRICHED.relative_to(PROJECT_ROOT)})")
    source.add_argument("--topics", type=Path, default=None,
                        help="reddit_topics.csv from scripts/run_topic_discovery.py")
    parser.add_argument("--out-dir", type=Path, default=PROCESSED)
    parser.add_argument("--min-topic-posts", type=int, default=25)
    parser.add_argument("--overwrite-enriched", action="store_true")
    args = parser.parse_args(argv)

    if args.topics is not None:
        if not args.topics.exists():
            raise SystemExit(f"Not found: {args.topics}. Run scripts/run_topic_discovery.py first.")
        df = enrich(pd.read_csv(args.topics))
        target = args.out_dir / "reddit_enriched.csv"
        if target.resolve() == ENRICHED.resolve() and not args.overwrite_enriched:
            raise SystemExit(f"{ENRICHED} is the research record; choose another --out-dir "
                             "or pass --overwrite-enriched.")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(target, index=False)
        print(f"enriched corpus -> {target}")
    else:
        path = args.enriched or ENRICHED
        if not path.exists():
            raise SystemExit(f"Not found: {path}")
        df = pd.read_csv(path)
        if "brand" not in df.columns:
            df = enrich(df)

    stats = build(df, args.out_dir, args.min_topic_posts)
    print(json.dumps(stats, indent=2))
    print(f"insight tables -> {args.out_dir}")


if __name__ == "__main__":
    main()
