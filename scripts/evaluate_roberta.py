"""Evaluate a fine-tuned RoBERTa sentiment model.

    python scripts/evaluate_roberta.py                       # Amazon test split
    python scripts/evaluate_roberta.py --dataset tweeteval   # out-of-domain (Neutral dropped)

Input : models/sentiment_roberta/   (scripts/train_roberta.py)
Output: models/sentiment_roberta/eval_<dataset>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bparadigm.paths import RAW_DATA, TEST_CSV  # noqa: E402
from bparadigm.utils import read_yaml, write_json  # noqa: E402

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "roberta_sentiment_config.yaml"
DATASETS = {"amazon_test": TEST_CSV, "tweeteval": RAW_DATA / "tweeteval" / "sentiment_test.csv"}


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Evaluate the fine-tuned RoBERTa model.")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="amazon_test")
    parser.add_argument("--data", type=Path, default=None, help="override the dataset file")
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)

    config = read_yaml(args.config)
    model_dir = args.model_dir or PROJECT_ROOT / config["training"]["output_dir"]
    data_path = args.data or DATASETS[args.dataset]

    from bparadigm.roberta.data import load_labelled_split, load_tweeteval_binary
    from bparadigm.roberta.dataset import build_tokenized_dataset
    from bparadigm.roberta.evaluate import build_evaluation_report, run_batched_inference
    from bparadigm.roberta.labels import SENTIMENT_CLASSES
    from bparadigm.roberta.model import load_trained_model_and_tokenizer

    try:
        model, tokenizer = load_trained_model_and_tokenizer(model_dir)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    loader = load_tweeteval_binary if args.dataset == "tweeteval" else load_labelled_split
    try:
        df = loader(data_path, args.sample_size, config["training"].get("seed", 42))
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    dataset = build_tokenized_dataset(df, tokenizer, int(config["model"]["max_seq_length"]))
    y_pred, y_true = run_batched_inference(model, dataset, config["evaluation"]["batch_size"])
    report = build_evaluation_report(y_true, y_pred, SENTIMENT_CLASSES)
    report["dataset"] = args.dataset
    out = write_json(report, Path(model_dir) / f"eval_{args.dataset}.json")
    print(json.dumps({k: report[k] for k in ("dataset", "n", "accuracy", "macro_f1")}, indent=2))
    print(f"report -> {out}")
    return report


if __name__ == "__main__":
    main()
