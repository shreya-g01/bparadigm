"""Inference with a fine-tuned RoBERTa (or any binary) sentiment model."""

from __future__ import annotations

from pathlib import Path

from bparadigm.roberta.text import clean_text_html


class SentimentPredictor:
    """Load a fine-tuned model once and serve predictions.

    ``predict_batch`` returns, per text, ``label`` (from the model's
    id2label), ``label_id``, ``confidence`` and per-class ``scores``.
    """

    def __init__(self, model, tokenizer, max_length: int = 128, batch_size: int = 32):
        if max_length < 1 or batch_size < 1:
            raise ValueError("max_length and batch_size must be >= 1")
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.batch_size = batch_size
        self.model.eval()
        self.id2label = {int(k): v for k, v in model.config.id2label.items()}

    @classmethod
    def from_pretrained_dir(cls, model_dir: str | Path, **kwargs) -> "SentimentPredictor":
        from bparadigm.roberta.model import load_trained_model_and_tokenizer

        model, tokenizer = load_trained_model_and_tokenizer(model_dir)
        return cls(model, tokenizer, **kwargs)

    def predict(self, text: str) -> dict:
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: list[str]) -> list[dict]:
        import torch
        import torch.nn.functional as F

        texts = [clean_text_html(t) for t in texts]
        results: list[dict] = []
        device = next(self.model.parameters()).device
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i: i + self.batch_size]
            inputs = self.tokenizer(chunk, truncation=True, max_length=self.max_length,
                                    padding=True, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                probs = F.softmax(self.model(**inputs).logits, dim=-1).cpu()
            for row in probs:
                idx = int(row.argmax())
                results.append({
                    "label": self.id2label.get(idx, str(idx)),
                    "label_id": idx,
                    "confidence": round(float(row[idx]), 4),
                    "scores": {self.id2label.get(j, str(j)): round(float(row[j]), 4)
                               for j in range(row.shape[0])},
                })
        return results
