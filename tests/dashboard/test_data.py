import numpy as np
import pandas as pd

from dashboard.components import data as data_mod
from dashboard.components.data import _normalise, load_dashboard_data, load_recent_voice

CANONICAL = ["brand", "product", "source", "text", "sentiment", "confidence", "topic", "date"]


def test_normalise_supports_baseline_output_schema():
    frame = pd.DataFrame(
        [{"brand": "Apple", "text": "Great", "predicted_sentiment": "positive", "sentiment_confidence": 0.9}]
    )
    result = _normalise(frame)
    assert result.loc[0, "sentiment"] == "Positive"
    assert result.loc[0, "confidence"] == 0.9
    assert result.loc[0, "source"] == "Analysis output"


def test_normalise_keeps_combined_text_over_selftext():
    frame = pd.DataFrame({"selftext": ["body"], "text": ["title body"], "sentiment": ["negative"]})
    result = _normalise(frame)
    assert result.loc[0, "text"] == "title body"
    assert list(result.columns) == CANONICAL


def test_normalise_fills_missing_values_instead_of_string_nan():
    frame = pd.DataFrame({
        "text": ["a", None],
        "sentiment": [None, "positive"],
        "brand": [np.nan, "Apple"],
        "confidence": ["0.8", "bad"],
    })
    result = _normalise(frame)
    assert result["sentiment"].tolist() == ["Unknown", "Positive"]
    assert result["brand"].tolist() == ["Unspecified", "Apple"]
    assert result["text"].tolist() == ["a", "Review text unavailable"]
    assert result["confidence"].tolist() == [0.8, 0.0]
    sorted(result["brand"].unique())  # sidebar filters sort these; must not raise


def test_normalise_reads_topic_name_from_notebook_08():
    frame = pd.DataFrame({"text": ["a", "b"], "topic": [3, -1], "topic_name": ["Charging & cables", None]})
    assert _normalise(frame)["topic"].tolist() == ["Charging & cables", "Topic -1"]


def test_normalise_converts_epoch_seconds():
    frame = pd.DataFrame({"text": ["a"], "created_utc": [1554077368]})
    assert _normalise(frame).loc[0, "date"] == pd.Timestamp("2019-04-01 00:09:28")


def test_shipped_csvs_load_without_data_loss():
    data = load_dashboard_data()
    assert data.mode == "analysis output"
    assert data.source_path.replace("\\", "/") == "raw_data/processed/reddit_enriched.csv"
    raw = pd.read_csv(data_mod.PROJECT_ROOT / data.source_path)
    reviews = data.reviews
    assert len(reviews) == len(raw)                      # no rows dropped
    assert list(reviews.columns) == CANONICAL
    assert reviews["sentiment"].isin(["Positive", "Negative"]).all()
    # sentiment labels survive normalisation 1:1 and in order
    assert (reviews["sentiment"].str.lower() == raw["sentiment"].str.lower()).all()
    assert reviews["date"].notna().all()
    assert reviews["confidence"].between(0, 1).all()

    voice = load_recent_voice()
    assert voice is not None and len(voice) == 50


def test_demo_fallback_when_no_csv(monkeypatch, tmp_path):
    monkeypatch.setattr(data_mod, "PROJECT_ROOT", tmp_path)
    data = load_dashboard_data()
    assert data.mode == "demo" and data.source_path is None
    assert list(data.reviews.columns) == CANONICAL
