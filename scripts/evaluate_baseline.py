"""Out-of-domain evaluation of the baseline on TweetEval (notebook 05).

    python scripts/evaluate_baseline.py

Input : models/baseline/model.joblib, models/baseline/metrics.json
        raw_data/tweeteval/sentiment_test.csv (from scripts/download_datasets.py)
Output: models/baseline/tweeteval_metrics.json

TweetEval is evaluation-only: neutral tweets are dropped and the model is
never trained on tweets.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from bparadigm.baseline import REFERENCE_TWEETEVAL, compare, evaluate_tweeteval  # noqa: E402
from bparadigm.paths import (  # noqa: E402
    BASELINE_METRICS,
    BASELINE_MODEL,
    TWEETEVAL_METRICS,
    TWEETEVAL_TEST,
)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the baseline on TweetEval.")
    parser.add_argument("--model", type=Path, default=BASELINE_MODEL)
    parser.add_argument("--tweets", type=Path, default=TWEETEVAL_TEST)
    args = parser.parse_args(argv)

    if not args.model.exists():
        raise SystemExit(f"Missing {args.model}. Run: python scripts/train_sentiment.py")
    if not args.tweets.exists():
        raise SystemExit(f"Missing {args.tweets}. Run: python scripts/download_datasets.py")
    metrics_path = args.model.parent / BASELINE_METRICS.name
    if not metrics_path.exists():
        raise SystemExit(f"Missing {metrics_path}. Run: python scripts/train_sentiment.py")

    pipe = joblib.load(args.model)
    indomain = json.loads(metrics_path.read_text(encoding="utf-8"))["macro_f1"]
    tweets = pd.read_csv(args.tweets, encoding="utf-8")
    result = evaluate_tweeteval(pipe, tweets, indomain)

    out = args.model.parent / TWEETEVAL_METRICS.name
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"TweetEval metrics -> {out}")
    print("\n".join(compare(result, REFERENCE_TWEETEVAL)))
    print(f"\nin-domain macro-F1 {indomain:.3f} vs tweets {result['macro_f1']:.3f} "
          f"-> generalization gap {result['generalization_gap']:+.3f}")


if __name__ == "__main__":
    main()
