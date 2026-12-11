"""Load the RoBERTa base checkpoint (for fine-tuning) or a fine-tuned model."""

from __future__ import annotations

from pathlib import Path

from bparadigm.utils import get_logger

logger = get_logger(__name__)


def load_model_and_tokenizer(model_name: str, id2label: dict[int, str]):
    """Base checkpoint with a fresh classification head of ``len(id2label)`` classes.

    cardiffnlp/twitter-roberta-base-sentiment ships a 3-class head;
    ``ignore_mismatched_sizes=True`` replaces it with a new binary head
    instead of failing on the shape mismatch. Downloads the checkpoint on
    first use (~500 MB) unless ``model_name`` is a local directory.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    logger.info("Loading tokenizer and model from %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(id2label),
        id2label={int(k): v for k, v in id2label.items()},
        label2id={v: int(k) for k, v in id2label.items()},
        ignore_mismatched_sizes=True,
    )
    return model, tokenizer


def load_trained_model_and_tokenizer(model_dir: str | Path):
    """Load a fine-tuned model saved by scripts/train_roberta.py."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = Path(model_dir)
    if not (model_dir / "config.json").exists():
        raise FileNotFoundError(
            f"No fine-tuned model at {model_dir}. Train one with: "
            "python scripts/train_roberta.py --profile smoke_test"
        )
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    return model, tokenizer
