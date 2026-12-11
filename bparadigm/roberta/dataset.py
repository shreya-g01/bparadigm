"""Turn (text, label) frames into tokenised ``datasets.Dataset`` objects."""

from __future__ import annotations

import pandas as pd

from bparadigm.utils import get_logger

logger = get_logger(__name__)


def build_tokenized_dataset(df: pd.DataFrame, tokenizer, max_length: int = 128,
                            text_column: str = "text", label_column: str = "label"):
    """Tokenise ``df[text_column]`` and attach ``df[label_column]`` as ``labels``.

    Returns a torch-formatted Dataset (input_ids, attention_mask, labels).
    """
    from datasets import Dataset

    if max_length < 1:
        raise ValueError("max_length must be >= 1")
    missing = [c for c in (text_column, label_column) if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}")
    if df.empty:
        raise ValueError("Cannot build a dataset from an empty frame")
    frame = df[[text_column, label_column]].rename(columns={label_column: "labels"})
    frame = frame.assign(labels=frame["labels"].astype(int))
    dataset = Dataset.from_pandas(frame, preserve_index=False)

    def _tokenize(batch):
        return tokenizer(batch[text_column], truncation=True, max_length=max_length,
                         padding="max_length")

    dataset = dataset.map(_tokenize, batched=True, remove_columns=[text_column])
    dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    logger.info("Tokenised %d examples (max_length=%d)", len(dataset), max_length)
    return dataset
