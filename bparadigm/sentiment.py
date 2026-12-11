"""
bparadigm/sentiment.py — baseline sentiment inference (the deployment seam).

One job: text in -> {label, confidence}. It loads the trained baseline pipeline
(TF-IDF + LogReg) and applies the SAME cleaning used at training time.

Everything else in the serving stack sits on top of this: the FastAPI endpoint,
a Streamlit demo, and the CLI below all call predict(). When the fine-tuned
transformer is ready, ONLY the internals of load_model()/predict() change —
callers never need to.
"""
from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path

import joblib

# Path to the trained model. Computed from this file's location, not hardcoded,
# so it works on every teammate's machine. Can be overridden with the
# BASELINE_MODEL_PATH environment variable (e.g. in Docker / Cloud Run).
MODEL_PATH = Path(
    os.environ.get("BASELINE_MODEL_PATH")
    or Path(__file__).resolve().parent.parent / "models" / "baseline" / "model.joblib"
)

_URL = re.compile(r"https?://\S+|www\.\S+")
_WS = re.compile(r"\s+")
_LABELS = {0: "Negative", 1: "Positive"}


def clean_text(t: str) -> str:
    """IDENTICAL to notebook 1's cleaning. This is the load-bearing part:
    the model learned its vocabulary from text cleaned this exact way, so
    serving must clean the same way or predictions silently degrade."""
    if not isinstance(t, str):
        return ""
    t = unicodedata.normalize("NFKC", t)
    t = _URL.sub(" ", t)
    return _WS.sub(" ", t).strip()


_model = None  # module-level cache: load the pipeline once, not per request


def load_model(path: Path = MODEL_PATH):
    global _model
    if _model is None:
        if not Path(path).exists():
            raise FileNotFoundError(
                f"No model at {path}. Generate it with: python scripts/train_sentiment.py "
                "(see PROJECT_COMPLETION_GUIDE.md, section 10)."
            )
        _model = joblib.load(path)
    return _model


def predict(text: str) -> dict:
    """text -> {'label': 'Positive'|'Negative', 'label_id': 0|1, 'confidence': float}."""
    pipe = load_model()
    proba = pipe.predict_proba([clean_text(text)])[0]   # [P(neg), P(pos)]
    label_id = int(proba.argmax())
    return {
        "label": _LABELS[label_id],
        "label_id": label_id,
        "confidence": round(float(proba[label_id]), 4),
    }


def predict_batch(texts: list[str]) -> list[dict]:
    """Same as predict() but for many texts at once (one vectorization pass)."""
    return [
        {k: r[k] for k in ("label", "label_id", "confidence")}
        for r in predict_batch_with_scores(texts)
    ]


def predict_batch_with_scores(texts: list[str]) -> list[dict]:
    """predict_batch() plus per-class probabilities under a 'scores' key.

    Returns one result per input, in input order. An empty input list returns
    [] (scikit-learn raises on an empty matrix).
    """
    texts = list(texts)
    if not texts:
        return []
    pipe = load_model()
    probas = pipe.predict_proba([clean_text(t) for t in texts])
    results = []
    for p in probas:
        i = int(p.argmax())
        results.append({
            "label": _LABELS[i],
            "label_id": i,
            "confidence": round(float(p[i]), 4),
            "scores": {_LABELS[j]: round(float(p[j]), 4) for j in range(len(p))},
        })
    return results


if __name__ == "__main__":
    import sys
    txt = " ".join(sys.argv[1:]) or "this is the worst service I have ever used"
    print(predict(txt))
