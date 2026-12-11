"""Sentiment x topic insights (notebook 09 as code)."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from bparadigm import analytics

ROOT = Path(__file__).resolve().parents[1]
ENRICHED = ROOT / "raw_data" / "processed" / "reddit_enriched.csv"


@pytest.fixture
def topics_df():
    return pd.DataFrame({
        "text": list("abcdefgh"),
        "mentions_apple": [True, True, False, False, True, "True", False, True],
        "mentions_samsung": [False, False, True, True, True, "False", True, False],
        "sentiment": ["positive", "negative", "positive", "positive", "negative",
                      "positive", None, "negative"],
        "topic_name": ["Battery", "Battery", "Battery", "Battery", None, "Camera", "Camera", "Camera"],
    })


def test_brand_rule():
    assert analytics.brand_of(True, True) == "Both"
    assert analytics.brand_of(True, False) == "Apple"
    assert analytics.brand_of(False, True) == "Samsung"
    assert analytics.brand_of(False, False) is None


def test_enrich_handles_string_booleans(topics_df):
    out = analytics.enrich(topics_df)
    assert out["brand"].tolist() == ["Apple", "Apple", "Samsung", "Samsung", "Both", "Apple",
                                     "Samsung", "Apple"]


def test_enrich_requires_flags():
    with pytest.raises(ValueError, match="mentions_apple"):
        analytics.enrich(pd.DataFrame({"text": ["x"]}))


def test_brand_sentiment_excludes_unscored_rows(topics_df):
    out = analytics.brand_sentiment(analytics.enrich(topics_df))
    # Apple: rows a(+), b(-), f(+), h(-) -> 50%; Samsung: c(+), d(+); g has no sentiment
    assert out.to_dict("records") == [
        {"brand": "Apple", "n": 4, "pct_positive": 50.0},
        {"brand": "Samsung", "n": 2, "pct_positive": 100.0},
    ]


def test_topic_sentiment_min_n(topics_df):
    df = analytics.enrich(topics_df)
    out = analytics.topic_sentiment(df, min_n=3)
    assert out.to_dict("records") == [{"topic_name": "Battery", "n": 4, "pct_positive": 75.0}]
    with pytest.raises(ValueError):
        analytics.topic_sentiment(df, min_n=0)


def test_topic_brand_sentiment_keeps_multi_brand_topics(topics_df):
    out = analytics.topic_brand_sentiment(analytics.enrich(topics_df), min_n=1)
    assert set(out["topic_name"]) == {"Battery"}
    assert out["brand"].tolist() == ["Apple", "Samsung"]


@pytest.mark.skipif(not ENRICHED.exists(), reason="research data not present")
def test_reproduces_notebook_09_on_research_data():
    df = pd.read_csv(ENRICHED)
    brands = analytics.brand_sentiment(df).set_index("brand")
    # printed by notebooks/09_sentiment_topic_join.ipynb
    assert brands.loc["Apple", "pct_positive"] == 53.8
    assert brands.loc["Samsung", "pct_positive"] == 55.8
    assert brands.loc["Apple", "n"] == 1090 and brands.loc["Samsung", "n"] == 1243
    topics = analytics.topic_sentiment(df).set_index("topic_name")
    assert topics.loc["Apple Store support & AppleCare", "pct_positive"] == 10.7
    assert topics.loc["Android Pie / One UI update problems", "n"] == 73


def test_build_insights_script(tmp_path, topics_df):
    spec = importlib.util.spec_from_file_location("bi", ROOT / "scripts" / "build_insights.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    src = tmp_path / "reddit_topics.csv"
    topics_df.to_csv(src, index=False)
    module.main(["--topics", str(src), "--out-dir", str(tmp_path / "out"), "--min-topic-posts", "1"])
    for name in ("reddit_enriched.csv", "brand_results.csv", "topic_sentiment.csv",
                 "topic_brand_sentiment.csv"):
        assert (tmp_path / "out" / name).exists()
    with pytest.raises(SystemExit, match="research record"):
        module.main(["--topics", str(src), "--out-dir", str(module.ENRICHED.parent)])
