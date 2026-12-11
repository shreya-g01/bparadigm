"""Evaluate the fine-tuned transformer on the Amazon test split.

    python scripts/evaluate_transformer.py            # same setting as the notebook (256 tokens)
    python scripts/evaluate_transformer.py --max-length 512

Input : models/sentiment/ft_model/  (from notebooks/fine_tuning_model.ipynb)
        raw_data/processed/test.csv
Output: models/sentiment/metrics.json

Needs requirements_ml.txt (torch, transformers). Takes a few minutes on CPU.
The notebook reported accuracy 0.9660 / macro-F1 0.9574 at 256 tokens.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402

from bparadigm.paths import MODELS, TEST_CSV  # noqa: E402

REFERENCE = {"accuracy": 0.9660, "macro_f1": 0.9574}  # fine-tuning notebook, 256 tokens


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the fine-tuned transformer.")
    parser.add_argument("--test", type=Path, default=TEST_CSV)
    parser.add_argument("--max-length", type=int, default=256,
                        help="token limit (training used 256; scripts/predict.py uses 512)")
    parser.add_argument("--out", type=Path, default=MODELS / "sentiment" / "metrics.json")
    args = parser.parse_args(argv)

    import bparadigm.sentiment_transformer as st

    if not st.SENTIMENT_MODEL_PATH.exists():
        raise SystemExit(f"Missing {st.SENTIMENT_MODEL_PATH}. See PROJECT_COMPLETION_GUIDE.md, section 4.")
    if not args.test.exists():
        raise SystemExit(f"Missing {args.test}. Run: python scripts/prepare_dataset.py")

    st.MAX_LENGTH = args.max_length
    test = pd.read_csv(args.test, encoding="utf-8")
    preds = st.predict_sentiments(test["text"].tolist(), batch_size=64)
    y_pred = [1 if p["label"] == "positive" else 0 for p in preds]

    metrics = {
        "model": "fine-tuned MiniLM (nreimers/MiniLM-L6-H384-uncased)",
        "dataset": "amazon_test_split",
        "n": int(len(test)),
        "max_length": args.max_length,
        "accuracy": round(float(accuracy_score(test["label"], y_pred)), 4),
        "macro_f1": round(float(f1_score(test["label"], y_pred, average="macro")), 4),
        "positive_f1": round(float(f1_score(test["label"], y_pred, average="binary", pos_label=1)), 4),
        "confusion_matrix": confusion_matrix(test["label"], y_pred, labels=[0, 1]).tolist(),
        "labels": ["Negative", "Positive"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"metrics -> {args.out}")
    for key, ref in REFERENCE.items():
        note = f"(notebook: {ref})" if args.max_length == 256 else "(notebook used 256 tokens)"
        print(f"  {key}: {metrics[key]}  {note}")


if __name__ == "__main__":
    main()
