"""Binary sentiment labels (0 = Negative, 1 = Positive) and TweetEval decoding.

The same encoding as the baseline and MiniLM models (bparadigm.preprocessing).
TweetEval's sentiment task is 3-class (0 negative, 1 neutral, 2 positive);
neutral rows are dropped before binary evaluation.
"""

from __future__ import annotations

import pandas as pd

SENTIMENT_CLASSES = ["Negative", "Positive"]
LABEL2ID = {label: idx for idx, label in enumerate(SENTIMENT_CLASSES)}
ID2LABEL = dict(enumerate(SENTIMENT_CLASSES))

TWEETEVAL_ID2LABEL = {0: "Negative", 1: "Neutral", 2: "Positive"}


def tweeteval_to_binary(df: pd.DataFrame, label_column: str = "label") -> pd.DataFrame:
    """Drop Neutral rows and map TweetEval labels to the binary 0/1 scheme.

    Accepts the raw integer encoding (0/1/2) or the label names.
    """
    if label_column not in df.columns:
        raise ValueError(f"Missing '{label_column}' column")

    def decode(value) -> str:
        text = str(value).strip()
        if text.lstrip("-").isdigit():
            if int(text) not in TWEETEVAL_ID2LABEL:
                raise ValueError(f"Unknown TweetEval label {value!r}")
            return TWEETEVAL_ID2LABEL[int(text)]
        for name in TWEETEVAL_ID2LABEL.values():
            if text.lower() == name.lower():
                return name
        raise ValueError(f"Unknown TweetEval label {value!r}")

    names = df[label_column].map(decode)
    out = df.loc[names != "Neutral"].copy()
    out["label"] = names.loc[out.index].map(LABEL2ID).astype(int)
    return out.reset_index(drop=True)
