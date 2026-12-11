"""Retrain the MiniLM sentiment model (notebooks/fine_tuning_model.ipynb as a script).

    python scripts/train_minilm.py --profile smoke_test   # pipeline check, not a usable model
    python scripts/train_minilm.py                        # full run, notebook settings

Input : raw_data/processed/train.csv, test.csv
Output: models/sentiment_retrained/ft_model/  (model, tokenizer, metrics, run_metadata.json)

The verified model in models/sentiment/ft_model is never overwritten unless
--overwrite is given. To use a retrained model everywhere, set
MODEL_SENTIMENT_PATH=models/sentiment_retrained in .env.

Needs requirements_ml.txt; downloads nreimers/MiniLM-L6-H384-uncased (~90 MB).
The notebook profile takes roughly 1-2 hours on a laptop CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bparadigm.paths import MODELS, TEST_CSV, TRAIN_CSV  # noqa: E402
from bparadigm.utils import read_yaml  # noqa: E402

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "minilm_sentiment_config.yaml"
VERIFIED_MODEL = MODELS / "sentiment" / "ft_model"


def main(argv=None, model_loader=None) -> dict:
    parser = argparse.ArgumentParser(description="Retrain the MiniLM sentiment model.")
    parser.add_argument("--profile", default="notebook")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--train", type=Path, default=TRAIN_CSV)
    parser.add_argument("--test", type=Path, default=TEST_CSV)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true",
                        help="allow writing into models/sentiment/ft_model")
    args = parser.parse_args(argv)

    for path in (args.train, args.test):
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run: python scripts/prepare_dataset.py")
    config = read_yaml(args.config)
    output_dir = args.output_dir or PROJECT_ROOT / config["training"]["output_dir"]
    if Path(output_dir).resolve() == VERIFIED_MODEL.resolve() and not args.overwrite:
        raise SystemExit(f"{VERIFIED_MODEL} holds the verified model; choose another "
                         "--output-dir or pass --overwrite.")

    from bparadigm.roberta.train import train_minilm

    kwargs = {"model_loader": model_loader} if model_loader else {}
    result = train_minilm(config, args.profile, train_path=args.train, eval_path=args.test,
                          output_dir=output_dir, **kwargs)
    report = result["evaluation_report"]
    print(json.dumps({k: report[k] for k in ("n", "accuracy", "macro_f1", "confusion_matrix")}))
    print(f"Saved to {output_dir} (version {result['metadata']['version_id']})")
    return result


if __name__ == "__main__":
    main()
