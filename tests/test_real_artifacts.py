"""Integration checks against the REAL project artifacts, when present.

Each test is skipped (with the reason shown) if the artifact has not been
generated or downloaded yet. Run `python -m pytest -rs` to see what was skipped.
"""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bparadigm import sentiment
from bparadigm.baseline import REFERENCE_METRICS, REFERENCE_TWEETEVAL
from bparadigm.paths import (
    BASELINE_METRICS,
    BASELINE_MODEL,
    TWEETEVAL_METRICS,
    TWEETEVAL_TEST,
)

needs_model = pytest.mark.skipif(
    not BASELINE_MODEL.exists(),
    reason=f"{BASELINE_MODEL} not generated yet (see PROJECT_COMPLETION_GUIDE.md)",
)


@pytest.fixture
def real_model(monkeypatch):
    monkeypatch.setattr(sentiment, "_model", None)
    yield sentiment.load_model(BASELINE_MODEL)
    monkeypatch.setattr(sentiment, "_model", None)


@needs_model
def test_real_model_is_the_notebook_pipeline(real_model):
    assert list(real_model.named_steps) == ["tfidf", "clf"]
    assert list(real_model.classes_) == [0, 1]


@needs_model
def test_real_model_predicts_both_classes(real_model):
    assert sentiment.predict("absolutely the worst service I have ever had")["label"] == "Negative"
    assert sentiment.predict("fast delivery and the product is fantastic")["label"] == "Positive"
    batch = sentiment.predict_batch(["terrible, never again", "great prices, fast shipping"])
    assert [r["label"] for r in batch] == ["Negative", "Positive"]


@needs_model
def test_real_model_through_the_api(real_model):
    from api.fast import app

    with TestClient(app) as client:
        assert client.get("/health").json()["models"][0]["loaded"] is True
        body = client.post("/analyze", json={"text": "fast delivery and the product is fantastic"}).json()
        assert body["sentiment"] == "Positive"


@pytest.mark.skipif(not BASELINE_METRICS.exists(), reason="metrics.json not generated yet")
def test_metrics_file_shape():
    metrics = json.loads(BASELINE_METRICS.read_text(encoding="utf-8"))
    assert set(REFERENCE_METRICS) <= set(metrics)
    assert sum(map(sum, metrics["confusion_matrix"])) > 0


@pytest.mark.skipif(not TWEETEVAL_METRICS.exists(), reason="tweeteval_metrics.json not generated yet")
def test_tweeteval_metrics_file_shape():
    metrics = json.loads(TWEETEVAL_METRICS.read_text(encoding="utf-8"))
    assert metrics["n"] == REFERENCE_TWEETEVAL["n"]


@pytest.mark.skipif(not TWEETEVAL_TEST.exists(), reason=f"{TWEETEVAL_TEST} not downloaded yet")
def test_tweeteval_file_matches_notebook_05():
    df = pd.read_csv(TWEETEVAL_TEST, encoding="utf-8")
    assert list(df.columns) == ["text", "label"]
    assert df["label"].value_counts().sort_index().to_dict() == {0: 3972, 1: 5937, 2: 2375}
    assert df["text"].notna().all()


FT_MODEL = BASELINE_MODEL.parents[1] / "sentiment" / "ft_model"


@pytest.mark.skipif(not (FT_MODEL / "model.safetensors").exists(), reason=f"{FT_MODEL} not present")
def test_real_transformer_checkpoint():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import bparadigm.sentiment_transformer as st

    st._model = st._tokenizer = None
    try:
        result = st.predict_sentiments(
            ["absolutely the worst service I have ever had",
             "fast delivery and the product is fantastic", None],
        )
        assert [r["label"] for r in result[:2]] == ["negative", "positive"]
        assert len(result) == 3
    finally:
        st._model = st._tokenizer = None
