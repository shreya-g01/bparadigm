"""Train the business-category classifier (Model 3) and select the best candidate.

    python scripts/train_topic_classifier.py                       # scikit-learn only
    python scripts/train_topic_classifier.py --model both          # + DistilBERT, pick best

Input : raw_data/labelled/topic_categories.csv  columns: text, category
        (labelled by people; start from scripts/export_for_labelling.py)
Output: models/topic_classifier/sklearn/model.joblib (+ metrics.json, run_metadata.json)
        models/topic_classifier/distilbert/          (with --model distilbert|both)
        models/topic_classifier/selection.json       best candidate by macro-F1

Without the labelled file the script stops and explains what is needed:
no labels are generated automatically.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib  # noqa: E402

from bparadigm.run_metadata import describe_dataset, record_training_run, utc_now  # noqa: E402
from bparadigm.topic_classifier import (  # noqa: E402
    BUSINESS_CATEGORIES,
    CLASSIFIER_DIR,
    ID2CATEGORY,
    LABELLED_DATA,
    MIN_EXAMPLES_PER_CATEGORY,
    LabelledDataUnavailable,
    load_labelled_data,
    select_best,
    split_labelled,
    train_sklearn_classifier,
)
from bparadigm.utils import read_yaml, write_json  # noqa: E402

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "topic_classifier_config.yaml"


def main(argv=None, model_loader=None) -> dict:
    parser = argparse.ArgumentParser(description="Train the business-category classifier.")
    parser.add_argument("--data", type=Path, default=LABELLED_DATA)
    parser.add_argument("--model", choices=["sklearn", "distilbert", "both"], default="sklearn")
    parser.add_argument("--out-dir", type=Path, default=CLASSIFIER_DIR)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--min-per-category", type=int, default=MIN_EXAMPLES_PER_CATEGORY)
    args = parser.parse_args(argv)

    try:
        df = load_labelled_data(args.data, args.min_per_category)
    except LabelledDataUnavailable as exc:
        raise SystemExit(str(exc)) from exc
    except ValueError as exc:
        raise SystemExit(f"Labelled data is not usable yet: {exc}") from exc
    train_df, test_df = split_labelled(df)
    print(f"labelled rows {len(df)}  train {len(train_df)}  test {len(test_df)}")
    print(df["category"].value_counts().to_string())

    # Record exactly which rows were used (the split is deterministic).
    split_dir = Path(tempfile.mkdtemp())
    train_df.to_csv(split_dir / "train.csv", index=False)
    test_df.to_csv(split_dir / "test.csv", index=False)

    reports: dict[str, dict] = {}
    if args.model in ("sklearn", "both"):
        started = utc_now()
        pipe, report = train_sklearn_classifier(train_df, test_df)
        target = args.out_dir / "sklearn" / "model.joblib"
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, target)
        write_json(report, target.parent / "metrics.json")
        record_training_run(
            model_name="topic-classifier-sklearn", model_type="tfidf-logistic-regression",
            model_dir=target, model_config={"categories": BUSINESS_CATEGORIES},
            training_settings={"test_size": 0.2, "random_state": 42},
            datasets=[describe_dataset(args.data, "labelled (train+test)", len(df))],
            started_at=started, finished_at=utc_now(),
            metrics={k: report[k] for k in ("accuracy", "macro_f1")})
        reports["sklearn"] = report

    if args.model in ("distilbert", "both"):
        from bparadigm.roberta.train import train_sequence_classifier

        config = read_yaml(args.config)
        kwargs = {"model_loader": model_loader} if model_loader else {}
        result = train_sequence_classifier(
            train_df=train_df, eval_df=test_df, id2label=ID2CATEGORY, config=config,
            profile="default", output_dir=args.out_dir / "distilbert",
            model_name="topic-classifier-distilbert",
            dataset_files={"train": split_dir / "train.csv", "eval": split_dir / "test.csv"},
            **kwargs)
        reports["distilbert"] = result["evaluation_report"]

    selected = select_best(reports)
    selection = {"selected": selected, "metric": "macro_f1",
                 "candidates": {k: {"accuracy": v["accuracy"], "macro_f1": v["macro_f1"]}
                                for k, v in reports.items()}}
    write_json(selection, args.out_dir / "selection.json")
    print(json.dumps(selection, indent=2))
    return selection


if __name__ == "__main__":
    main()
