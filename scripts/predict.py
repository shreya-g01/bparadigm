"""Predict sentiment for every cleaned Reddit post with the fine-tuned model.

Workflow
--------
raw_data/processed/reddit/reddit_clean.csv   (scripts/run_preprocessing.py)
        ↓  bparadigm.sentiment_transformer.predict_sentiments
raw_data/reddit/reddit_sentiment.csv         (read by notebook 08 as REDDIT_RAW)

Usage
-----
python scripts/predict.py [--input PATH] [--output PATH] [--batch-size N]
                          [--backend minilm|roberta|baseline]

--backend chooses the sentiment model: minilm (default, the verified
fine-tuned model used for the research data), roberta (models/sentiment_roberta,
after scripts/train_roberta.py) or baseline (TF-IDF + logistic regression).
Labels are always written lower-case (positive / negative).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bparadigm.paths import REDDIT_CLEAN, REDDIT_RAW  # noqa: E402

INPUT_FILE = REDDIT_CLEAN
# Notebook 08 reads REDDIT_RAW; the previous output location
# (raw_data/processed/reddit/reddit_sentiment.csv) was never read downstream.
OUTPUT_FILE = REDDIT_RAW

BATCH_SIZE = 64


BACKENDS = ("minilm", "roberta", "baseline")


def _predictor(backend: str):
    """Return predict(texts, batch_size) -> [{'label': 'positive'|'negative', 'confidence'}]."""
    if backend == "minilm":
        from bparadigm.sentiment_transformer import predict_sentiments

        return predict_sentiments
    if backend == "roberta":
        from bparadigm.config.settings import get_settings
        from bparadigm.roberta.predict import SentimentPredictor

        try:
            model = SentimentPredictor.from_pretrained_dir(get_settings().model_roberta_path)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc

        def predict_roberta(texts, batch_size):
            model.batch_size = batch_size
            return [{"label": r["label"].lower(), "confidence": r["confidence"]}
                    for r in model.predict_batch(texts)]

        return predict_roberta
    if backend == "baseline":
        from bparadigm.sentiment import predict_batch

        def predict_baseline(texts, batch_size):
            return [{"label": r["label"].lower(), "confidence": r["confidence"]}
                    for r in predict_batch(texts)]

        return predict_baseline
    raise ValueError(f"Unknown backend {backend!r}; choose from {BACKENDS}")


def add_predictions(df: pd.DataFrame, batch_size: int = BATCH_SIZE,
                    backend: str = "minilm") -> pd.DataFrame:
    """Return a copy of df with `sentiment` and `confidence` columns added.

    Predictions are aligned positionally with the input rows.
    """
    predict_sentiments = _predictor(backend)

    if "text" not in df.columns:
        raise ValueError("Input must contain a 'text' column.")

    texts = df["text"].fillna("").astype(str).tolist()
    predictions = []
    for i in tqdm(range(0, len(texts), batch_size)):
        predictions.extend(
            predict_sentiments(texts[i:i + batch_size], batch_size=batch_size)
        )

    if len(predictions) != len(df):
        raise RuntimeError(
            f"Got {len(predictions)} predictions for {len(df)} rows; refusing to misalign."
        )

    out = df.copy()
    out["sentiment"] = [p["label"] for p in predictions]
    out["confidence"] = [p["confidence"] for p in predictions]
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Predict Reddit post sentiment.")
    parser.add_argument("--input", type=Path, default=INPUT_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--backend", choices=BACKENDS, default="minilm")
    args = parser.parse_args(argv)

    if not args.input.exists():
        raise SystemExit(
            f"Input file not found: {args.input}\n"
            "Run scripts/run_preprocessing.py first."
        )

    df = pd.read_csv(args.input)
    print(f"Loaded {len(df)} posts.")

    df = add_predictions(df, batch_size=args.batch_size, backend=args.backend)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    print(df[["sentiment", "confidence"]].head())
    print(f"\nSaved predictions to:\n{args.output}")


if __name__ == "__main__":
    main()
