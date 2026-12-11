"""Metrics, evaluation reports and batched inference for sequence classifiers."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_metrics(eval_pred) -> dict:
    """Trainer-compatible metrics. Binary tasks also report positive-class P/R/F1."""
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]
    predictions = np.argmax(logits, axis=-1)
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
    }
    if np.asarray(logits).shape[-1] == 2:
        metrics.update(
            precision=float(precision_score(labels, predictions, average="binary", zero_division=0)),
            recall=float(recall_score(labels, predictions, average="binary", zero_division=0)),
            f1=float(f1_score(labels, predictions, average="binary", zero_division=0)),
        )
    return metrics


def build_evaluation_report(y_true, y_pred, class_names: Sequence[str]) -> dict:
    """Accuracy, macro-F1, confusion matrix and per-class report (JSON-ready)."""
    labels = list(range(len(class_names)))
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                         zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": list(class_names),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, target_names=list(class_names),
            output_dict=True, zero_division=0),
    }


def run_batched_inference(model, dataset, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Run a tokenised, torch-formatted dataset through ``model``.

    Returns ``(y_pred, y_true)`` as numpy arrays.
    """
    import torch

    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    model.eval()
    device = next(model.parameters()).device
    logits = []
    with torch.no_grad():
        for i in range(0, len(dataset), batch_size):
            batch = dataset[i: i + batch_size]
            out = model(input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device))
            logits.append(out.logits.cpu())
    y_pred = torch.cat(logits).argmax(dim=-1).numpy()
    y_true = np.asarray(dataset["labels"])
    return y_pred, y_true
