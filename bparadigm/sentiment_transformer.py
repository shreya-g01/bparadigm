"""Fine-tuned transformer sentiment inference.

The model and tokenizer are loaded lazily on first use (not at import time),
so importing this module never touches the filesystem or downloads weights.
The checkpoint location is resolved from the project root rather than the
current working directory, so it works from scripts/, notebooks/ and Docker.

Override the location with the MODEL_SENTIMENT_PATH environment variable
(the checkpoint is expected in its ``ft_model`` sub-directory).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from bparadigm.config.settings import get_settings

SENTIMENT_MODEL_PATH = Path(get_settings().model_sentiment_path) / "ft_model"

MAX_LENGTH = 512

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Label ids as produced by the fine-tuning notebook (0 = negative, 1 = positive).
# Lower-case labels are what the Reddit pipeline and notebook 09 expect.
LABEL_MAP = {
    0: "negative",
    1: "positive",
}

_tokenizer = None
_model = None


def load_model(path: Path | str | None = None):
    """Load (once) and return ``(tokenizer, model)``.

    Raises FileNotFoundError with an actionable message when the checkpoint
    is missing, and ValueError when the checkpoint is not a binary classifier
    (which would make LABEL_MAP silently wrong).
    """
    global _tokenizer, _model
    if _model is None:
        model_path = Path(path) if path is not None else SENTIMENT_MODEL_PATH
        if not model_path.exists():
            raise FileNotFoundError(
                f"No fine-tuned sentiment model at {model_path}. Copy the saved "
                "checkpoint (config.json, model weights and tokenizer files) there, "
                "or set MODEL_SENTIMENT_PATH."
            )
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        if model.config.num_labels != len(LABEL_MAP):
            raise ValueError(
                f"Expected a {len(LABEL_MAP)}-label sentiment model, "
                f"got num_labels={model.config.num_labels} at {model_path}."
            )
        model.to(DEVICE)
        model.eval()
        _tokenizer, _model = tokenizer, model
    return _tokenizer, _model


def _as_text(text) -> str:
    if text is None:
        return ""
    if isinstance(text, float) and text != text:  # NaN from pandas
        return ""
    return str(text)


def predict_sentiment(text: str) -> dict:
    """
    Predict sentiment for a single piece of text.

    Returns:
        {
            "label": "positive" | "negative",
            "confidence": float
        }
    """
    return predict_sentiments([text], batch_size=1)[0]


def predict_sentiments(texts: Iterable, batch_size: int = 32) -> list[dict]:
    """
    Predict sentiment for multiple texts efficiently.

    None/NaN entries are scored as empty strings so the output always has
    exactly one result per input, in input order (row mapping is preserved).

    Returns:
        List[dict]
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    texts = [_as_text(t) for t in texts]
    if not texts:
        return []

    tokenizer, model = load_model()
    results = []

    for i in range(0, len(texts), batch_size):

        batch = texts[i : i + batch_size]

        inputs = tokenizer(
            batch,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH,
        )

        inputs = {
            k: v.to(DEVICE)
            for k, v in inputs.items()
        }

        with torch.no_grad():
            outputs = model(**inputs)

        probabilities = F.softmax(outputs.logits, dim=1)

        confidences, predictions = torch.max(
            probabilities,
            dim=1,
        )

        for pred, conf in zip(predictions, confidences, strict=True):
            results.append(
                {
                    "label": LABEL_MAP[pred.item()],
                    "confidence": round(conf.item(), 4),
                }
            )

    return results
