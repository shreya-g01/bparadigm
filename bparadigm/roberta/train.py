"""Fine-tune transformer sequence classifiers with the Hugging Face Trainer.

``train_sequence_classifier`` is generic (any number of classes) and is used
by both the RoBERTa sentiment model (2 classes) and the DistilBERT business
category classifier (7 classes, bparadigm.topic_classifier).

Fix versus the original package: transformers 5 removed
``TrainingArguments(warmup_ratio=...)``. A ratio is now passed as
``warmup_steps`` (a float in [0, 1) is read as a fraction of training steps),
so the configured warm-up behaviour is unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd

from bparadigm.roberta.dataset import build_tokenized_dataset
from bparadigm.roberta.evaluate import build_evaluation_report, compute_metrics
from bparadigm.roberta.labels import ID2LABEL
from bparadigm.roberta.model import load_model_and_tokenizer
from bparadigm.run_metadata import describe_dataset, record_training_run, utc_now
from bparadigm.utils import ensure_dir, get_logger, set_seed, write_json

logger = get_logger(__name__)

ModelLoader = Callable[[str, dict], tuple[Any, Any]]

PROFILE_KEYS = ("num_train_epochs", "per_device_train_batch_size", "per_device_eval_batch_size",
                "learning_rate", "weight_decay", "logging_steps")
# Optional profile keys: warmup_ratio OR warmup_steps (one is required),
# early_stopping_patience (null/absent = no early stopping).
TRAINING_KEYS = ("output_dir", "seed", "eval_strategy", "save_strategy",
                 "load_best_model_at_end", "metric_for_best_model", "greater_is_better",
                 "profiles")


def validate_config(config: Mapping[str, Any], profile: str) -> dict:
    """Check a training config and return the selected profile's parameters."""
    for section in ("model", "training"):
        if section not in config:
            raise ValueError(f"Config is missing the '{section}' section")
    for key in ("base_model", "max_seq_length"):
        if key not in config["model"]:
            raise ValueError(f"Config model section is missing '{key}'")
    missing = [k for k in TRAINING_KEYS if k not in config["training"]]
    if missing:
        raise ValueError(f"Config training section is missing {missing}")
    profiles = config["training"]["profiles"]
    if profile not in profiles:
        raise ValueError(f"Unknown profile '{profile}'; choose from {sorted(profiles)}")
    params = dict(profiles[profile])
    missing = [k for k in PROFILE_KEYS if k not in params]
    if missing:
        raise ValueError(f"Profile '{profile}' is missing {missing}")
    has_ratio, has_steps = "warmup_ratio" in params, "warmup_steps" in params
    if has_ratio == has_steps:
        raise ValueError(f"Profile '{profile}' needs exactly one of warmup_ratio / warmup_steps")
    if has_ratio and not 0 <= float(params["warmup_ratio"]) < 1:
        raise ValueError("warmup_ratio must be in [0, 1)")
    if has_steps and (int(params["warmup_steps"]) != params["warmup_steps"]
                      or params["warmup_steps"] < 0):
        raise ValueError("warmup_steps must be a non-negative integer")
    return params


def build_training_arguments(training_cfg: Mapping[str, Any], params: Mapping[str, Any],
                             output_dir: Path):
    """TrainingArguments built entirely from config (transformers 5 compatible)."""
    from transformers import TrainingArguments

    return TrainingArguments(
        output_dir=str(Path(output_dir) / "checkpoints"),
        num_train_epochs=params["num_train_epochs"],
        per_device_train_batch_size=params["per_device_train_batch_size"],
        per_device_eval_batch_size=params["per_device_eval_batch_size"],
        learning_rate=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
        # transformers 5 removed warmup_ratio: a float in [0, 1) passed as
        # warmup_steps is read as a ratio; an int is an exact step count.
        warmup_steps=float(params["warmup_ratio"]) if "warmup_ratio" in params
        else int(params["warmup_steps"]),
        logging_steps=params["logging_steps"],
        eval_strategy=training_cfg["eval_strategy"],
        save_strategy=training_cfg["save_strategy"],
        save_total_limit=training_cfg.get("save_total_limit"),
        load_best_model_at_end=training_cfg["load_best_model_at_end"],
        metric_for_best_model=training_cfg["metric_for_best_model"],
        greater_is_better=training_cfg["greater_is_better"],
        seed=training_cfg.get("seed", 42),
        report_to=[],
    )


def train_sequence_classifier(
    *,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    id2label: Mapping[int, str],
    config: Mapping[str, Any],
    profile: str,
    output_dir: str | Path,
    model_loader: ModelLoader = load_model_and_tokenizer,
    model_name: str,
    dataset_files: Mapping[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Fine-tune, evaluate, save the best model and record run metadata.

    ``train_df`` / ``eval_df`` need ``text`` and integer ``label`` columns.
    ``model_loader(base_model, id2label)`` returns ``(model, tokenizer)``;
    tests inject a tiny offline model here.

    Writes to ``output_dir``: model + tokenizer, metrics.json,
    evaluation_report.json, training_history.json, run_metadata.json.
    """
    from transformers import EarlyStoppingCallback, Trainer

    params = validate_config(config, profile)
    training_cfg = config["training"]
    started_at = utc_now()
    set_seed(training_cfg.get("seed", 42))
    output_dir = ensure_dir(output_dir)

    n_classes = len(id2label)
    for name, frame in (("train", train_df), ("eval", eval_df)):
        if frame.empty:
            raise ValueError(f"The {name} set is empty")
        bad = set(frame["label"].astype(int)) - set(range(n_classes))
        if bad:
            raise ValueError(f"{name} labels {sorted(bad)} are outside 0..{n_classes - 1}")

    model, tokenizer = model_loader(config["model"]["base_model"], dict(id2label))
    max_length = int(config["model"]["max_seq_length"])
    train_ds = build_tokenized_dataset(train_df, tokenizer, max_length=max_length)
    eval_ds = build_tokenized_dataset(eval_df, tokenizer, max_length=max_length)

    trainer = Trainer(
        model=model,
        args=build_training_arguments(training_cfg, params, output_dir),
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=params["early_stopping_patience"])]
        if params.get("early_stopping_patience") else [],
    )
    logger.info("Training %s: %d train / %d eval examples (profile=%s)",
                model_name, len(train_ds), len(eval_ds), profile)
    trainer.train()
    eval_metrics = trainer.evaluate()

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    prediction = trainer.predict(eval_ds)
    logits = prediction.predictions[0] if isinstance(prediction.predictions, tuple) \
        else prediction.predictions
    report = build_evaluation_report(prediction.label_ids, logits.argmax(axis=-1),
                                     [id2label[i] for i in range(n_classes)])
    write_json(report, output_dir / "evaluation_report.json")
    write_json({k: v for k, v in report.items() if k != "classification_report"},
               output_dir / "metrics.json")
    write_json(trainer.state.log_history, output_dir / "training_history.json")

    files = dict(dataset_files or {})
    metadata = record_training_run(
        model_name=model_name,
        model_type="transformer-sequence-classification",
        model_dir=output_dir,
        model_config={"base_model": config["model"]["base_model"], "max_seq_length": max_length,
                      "id2label": {str(k): v for k, v in id2label.items()}},
        training_settings={"profile": profile, **params,
                           **{k: training_cfg.get(k) for k in (*TRAINING_KEYS, "save_total_limit")
                              if k not in ("profiles", "output_dir")}},
        datasets=[describe_dataset(files["train"], "train", len(train_df)) if "train" in files
                  else {"role": "train", "rows_used": len(train_df)},
                  describe_dataset(files["eval"], "evaluation", len(eval_df)) if "eval" in files
                  else {"role": "evaluation", "rows_used": len(eval_df)}],
        started_at=started_at,
        finished_at=utc_now(),
        metrics={"accuracy": report["accuracy"], "macro_f1": report["macro_f1"],
                 "eval_loss": eval_metrics.get("eval_loss")},
        notes=f"profile={profile}" + (" (smoke test: tiny sample, not a real model)"
                                      if profile == "smoke_test" else ""),
    )
    return {"eval_metrics": eval_metrics, "evaluation_report": report,
            "output_dir": str(output_dir), "metadata": metadata}


def train_minilm(config: Mapping[str, Any], profile: str = "notebook", *,
                 train_path: str | Path, eval_path: str | Path,
                 output_dir: str | Path,
                 model_loader: ModelLoader = load_model_and_tokenizer) -> dict[str, Any]:
    """Retrain the MiniLM sentiment model exactly as notebooks/fine_tuning_model.ipynb.

    train.csv / test.csv are already cleaned by scripts/prepare_dataset.py,
    and the notebook applied no further cleaning, so neither does this.
    """
    params = validate_config(config, profile)
    seed = config["training"].get("seed", 42)
    frames = []
    for path, size in ((train_path, params.get("train_sample_size")),
                       (eval_path, params.get("eval_sample_size"))):
        df = pd.read_csv(path, encoding="utf-8")
        if {"text", "label"} - set(df.columns):
            raise ValueError(f"{path} needs text and label columns")
        df = df[["text", "label"]].dropna()
        if size is not None and size < len(df):
            df = df.sample(n=size, random_state=seed)
        frames.append(df.reset_index(drop=True))
    return train_sequence_classifier(
        train_df=frames[0], eval_df=frames[1], id2label=ID2LABEL, config=config, profile=profile,
        output_dir=output_dir, model_loader=model_loader, model_name="sentiment-minilm",
        dataset_files={"train": train_path, "eval": eval_path},
    )


def train_roberta(config: Mapping[str, Any], profile: str = "smoke_test", *,
                  train_path: str | Path, eval_path: str | Path,
                  output_dir: str | Path | None = None,
                  model_loader: ModelLoader = load_model_and_tokenizer) -> dict[str, Any]:
    """Fine-tune RoBERTa for binary sentiment on the project's Amazon split."""
    from bparadigm.roberta.data import load_labelled_split

    params = validate_config(config, profile)
    seed = config["training"].get("seed", 42)
    train_df = load_labelled_split(train_path, params.get("train_sample_size"), seed)
    eval_df = load_labelled_split(eval_path, params.get("eval_sample_size"), seed)
    return train_sequence_classifier(
        train_df=train_df, eval_df=eval_df, id2label=ID2LABEL, config=config, profile=profile,
        output_dir=output_dir or config["training"]["output_dir"], model_loader=model_loader,
        model_name="sentiment-roberta",
        dataset_files={"train": train_path, "eval": eval_path},
    )
