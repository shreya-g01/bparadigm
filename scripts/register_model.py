"""Register a model that was trained before run tracking existed.

    python scripts/register_model.py baseline
    python scripts/register_model.py minilm

Writes run_metadata.json beside the model and appends to models/registry.jsonl
with "provenance": "registered". Only facts readable from the artifact itself
are recorded (file hashes, saved configuration, saved training arguments,
saved metrics). The original training time and code version are unknown, so
they are left empty rather than guessed. Re-running the training scripts
produces full "trained" metadata instead.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bparadigm.paths import BASELINE_MODEL, MODELS, TEST_CSV, TRAIN_CSV  # noqa: E402
from bparadigm.run_metadata import (  # noqa: E402
    build_run_metadata,
    describe_dataset,
    load_run_metadata,
    write_run_metadata,
)

MINILM_DIR = MODELS / "sentiment" / "ft_model"
TRAINING_ARG_FIELDS = (
    "num_train_epochs", "learning_rate", "per_device_train_batch_size",
    "per_device_eval_batch_size", "weight_decay", "warmup_steps", "lr_scheduler_type",
    "seed", "eval_strategy", "save_strategy", "load_best_model_at_end",
    "metric_for_best_model", "fp16",
)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _file_time(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def baseline_metadata(model_path: Path = BASELINE_MODEL) -> dict:
    import joblib

    if not model_path.exists():
        raise SystemExit(f"Missing {model_path}. Run: python scripts/train_sentiment.py")
    pipe = joblib.load(model_path)
    tfidf, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    saved_at = _file_time(model_path)
    return build_run_metadata(
        model_name="sentiment-baseline",
        model_type="tfidf-logistic-regression",
        model_dir=model_path,
        model_config={
            "tfidf": {k: tfidf.get_params()[k] for k in ("ngram_range", "min_df", "max_df", "sublinear_tf")},
            "logistic_regression": {k: clf.get_params()[k] for k in ("max_iter", "class_weight", "C", "solver")},
            "labels": {"0": "Negative", "1": "Positive"},
            "vocabulary_size": len(tfidf.vocabulary_),
        },
        training_settings={"note": "read from the saved pipeline"},
        datasets=[describe_dataset(TRAIN_CSV, "train (presumed: scripts/train_sentiment.py default)"),
                  describe_dataset(TEST_CSV, "evaluation")],
        started_at=saved_at,
        finished_at=saved_at,
        metrics={"in_domain": _read_json(model_path.parent / "metrics.json"),
                 "tweeteval": _read_json(model_path.parent / "tweeteval_metrics.json")},
        provenance="registered",
        notes="Registered after training; timestamps are the file modification time, "
              "not the training time. Code version is the current checkout, not "
              "necessarily the one that trained the model.",
    )


def minilm_metadata(model_dir: Path = MINILM_DIR) -> dict:
    if not (model_dir / "config.json").exists():
        raise SystemExit(f"Missing {model_dir}. See PROJECT_COMPLETION_GUIDE.md, section 4.")
    config = _read_json(model_dir / "config.json")
    training_args = {}
    args_file = model_dir / "training_args.bin"
    if args_file.exists():
        import torch

        # training_args.bin is a pickled TrainingArguments written by the
        # project's own fine-tuning notebook (trusted local file).
        args = torch.load(args_file, weights_only=False).to_dict()
        training_args = {k: args.get(k) for k in TRAINING_ARG_FIELDS}
    saved_at = _file_time(model_dir / "config.json")
    return build_run_metadata(
        model_name="sentiment-minilm",
        model_type="transformer-sequence-classification",
        model_dir=model_dir,
        model_config={
            "base_model": "nreimers/MiniLM-L6-H384-uncased (per notebooks/fine_tuning_model.ipynb)",
            "architecture": (config.get("architectures") or [None])[0],
            "hidden_size": config.get("hidden_size"),
            "num_hidden_layers": config.get("num_hidden_layers"),
            "labels": {"0": "negative", "1": "positive"},
            "max_length_training": 256,
            "saved_with_transformers": config.get("transformers_version"),
        },
        training_settings=training_args,
        datasets=[describe_dataset(TRAIN_CSV, "train (per the fine-tuning notebook)"),
                  describe_dataset(TEST_CSV, "evaluation")],
        started_at=saved_at,
        finished_at=saved_at,
        metrics=_read_json(model_dir.parent / "metrics.json"),
        libraries=("torch", "transformers", "tokenizers"),
        provenance="registered",
        notes="Trained in notebooks/fine_tuning_model.ipynb; training settings are read "
              "from training_args.bin. Timestamps are file modification times.",
    )


# model -> (metadata builder, artifact location passed to load/write_run_metadata)
BUILDERS = {"baseline": (baseline_metadata, BASELINE_MODEL), "minilm": (minilm_metadata, MINILM_DIR)}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Register a pre-existing model artifact.")
    parser.add_argument("model", choices=sorted(BUILDERS))
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing run_metadata.json")
    args = parser.parse_args(argv)

    builder, artifact = BUILDERS[args.model]
    existing = load_run_metadata(artifact)
    if existing and not args.force:
        print(f"{artifact} already has run metadata ({existing['version_id']}); use --force.")
        return
    metadata = builder()
    path = write_run_metadata(metadata, artifact)
    print(f"registered {metadata['version_id']} -> {path}")


if __name__ == "__main__":
    main()
