"""Train the baseline sentiment model (notebook 03) and evaluate it (notebook 04).

    python scripts/train_sentiment.py

Input : raw_data/processed/train.csv, test.csv   (from scripts/prepare_dataset.py)
Output: models/baseline/model.joblib              the fitted TF-IDF + Logistic Regression pipeline
        models/baseline/metrics.json              accuracy / F1 on the held-out test split
        models/baseline/run_metadata.json         code version, libraries, settings, data hashes
        models/registry.jsonl                     one line appended per training run

The model is fitted on train.csv ONLY; test.csv is used once, for metrics.
Then run scripts/evaluate_baseline.py for the TweetEval (out-of-domain) check.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from bparadigm.baseline import (  # noqa: E402
    REFERENCE_DATA,
    REFERENCE_METRICS,
    compare,
    evaluate_in_domain,
    top_features,
    train_baseline,
)
from bparadigm.paths import BASELINE_METRICS, BASELINE_MODEL, TEST_CSV, TRAIN_CSV  # noqa: E402
from bparadigm.run_metadata import describe_dataset, record_training_run, utc_now  # noqa: E402

PROBES = [  # notebook 03's sanity check
    ("absolutely the worst service I have ever had", 0),
    ("fast delivery and the product is fantastic", 1),
]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the baseline model.")
    parser.add_argument("--train", type=Path, default=TRAIN_CSV)
    parser.add_argument("--test", type=Path, default=TEST_CSV)
    parser.add_argument("--model", type=Path, default=BASELINE_MODEL)
    args = parser.parse_args(argv)

    for path in (args.train, args.test):
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run: python scripts/prepare_dataset.py")

    started_at = utc_now()
    train = pd.read_csv(args.train, encoding="utf-8")
    test = pd.read_csv(args.test, encoding="utf-8")
    print(f"train {train.shape}  test {test.shape}")

    with warnings.catch_warnings():
        # Harmless numerical warnings from some BLAS builds (also in notebook 03).
        warnings.simplefilter("ignore", RuntimeWarning)
        pipe = train_baseline(train)
    vocab = len(pipe.named_steps["tfidf"].vocabulary_)
    print(f"fitted. vocabulary size: {vocab:,}  (notebook 03: {REFERENCE_DATA['vocabulary_size']:,})")

    predictions = pipe.predict([text for text, _ in PROBES])
    for (text, expected), got in zip(PROBES, predictions, strict=True):
        print(f"  probe {'OK  ' if got == expected else 'FAIL'} {got} <- {text!r}")

    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, args.model)
    reloaded = joblib.load(args.model)  # prove the saved file is usable
    assert list(reloaded.predict([t for t, _ in PROBES])) == list(predictions)
    print(f"saved and re-loaded: {args.model}")

    metrics = evaluate_in_domain(pipe, test)
    metrics_path = args.model.parent / BASELINE_METRICS.name
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nTest-set metrics -> {metrics_path}")
    print("\n".join(compare(metrics, REFERENCE_METRICS)))

    tfidf, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    record_training_run(
        model_name="sentiment-baseline",
        model_type="tfidf-logistic-regression",
        model_dir=args.model,
        model_config={
            "tfidf": {k: tfidf.get_params()[k] for k in
                      ("ngram_range", "min_df", "max_df", "sublinear_tf")},
            "logistic_regression": {k: clf.get_params()[k] for k in
                                    ("max_iter", "class_weight", "C", "solver")},
            "labels": {"0": "Negative", "1": "Positive"},
            "vocabulary_size": vocab,
        },
        training_settings={"fit_on": "train split only", "text_cleaning": "bparadigm.sentiment.clean_text"},
        datasets=[describe_dataset(args.train, "train", len(train)),
                  describe_dataset(args.test, "evaluation", len(test))],
        started_at=started_at,
        finished_at=utc_now(),
        metrics=metrics,
    )

    positive, negative = top_features(pipe)
    print("\nmost POSITIVE:", ", ".join(positive))
    print("most NEGATIVE:", ", ".join(negative))
    print("\nNext: python scripts/evaluate_baseline.py")


if __name__ == "__main__":
    main()
