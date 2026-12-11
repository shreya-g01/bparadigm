"""Fine-tune the RoBERTa sentiment model on the project's Amazon split.

    python scripts/train_roberta.py --profile smoke_test     # quick check, NOT a usable model
    python scripts/train_roberta.py --profile full            # real run (GPU recommended)

Input : raw_data/processed/train.csv, test.csv   (scripts/prepare_dataset.py)
Output: models/sentiment_roberta/                 model + tokenizer, metrics.json,
                                                  evaluation_report.json, training_history.json,
                                                  run_metadata.json (+ models/registry.jsonl)

Needs requirements_ml.txt. Downloads cardiffnlp/twitter-roberta-base-sentiment
(~500 MB) on first run; the full profile takes several hours on a laptop CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bparadigm.paths import TEST_CSV, TRAIN_CSV  # noqa: E402
from bparadigm.utils import read_yaml  # noqa: E402

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "roberta_sentiment_config.yaml"


def main(argv=None, model_loader=None) -> dict:
    parser = argparse.ArgumentParser(description="Fine-tune RoBERTa for binary sentiment.")
    parser.add_argument("--profile", default="smoke_test", help="profile in the config file")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--train", type=Path, default=TRAIN_CSV)
    parser.add_argument("--test", type=Path, default=TEST_CSV)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="default: training.output_dir in the config")
    parser.add_argument("--base-model", default=None,
                        help="override model.base_model (e.g. a local folder)")
    args = parser.parse_args(argv)

    for path in (args.train, args.test):
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run: python scripts/prepare_dataset.py")
    config = read_yaml(args.config)
    if args.base_model:
        config["model"]["base_model"] = args.base_model
    output_dir = args.output_dir or PROJECT_ROOT / config["training"]["output_dir"]

    from bparadigm.roberta.train import train_roberta

    kwargs = {"model_loader": model_loader} if model_loader else {}
    print(f"Base model: {config['model']['base_model']}  profile: {args.profile}")
    result = train_roberta(config, args.profile, train_path=args.train, eval_path=args.test,
                           output_dir=output_dir, **kwargs)
    report = result["evaluation_report"]
    print(json.dumps({k: report[k] for k in ("n", "accuracy", "macro_f1", "confusion_matrix")},
                     indent=2))
    print(f"Saved to {result['output_dir']} (version {result['metadata']['version_id']})")
    if args.profile == "smoke_test":
        print("Smoke-test profile: this checks the pipeline only; do not use these numbers.")
    return result


if __name__ == "__main__":
    main()
