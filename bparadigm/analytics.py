"""Business insights: join sentiment with topics and aggregate (notebook 09).

    reddit_topics.csv (topic discovery, with sentiment + brand flags)
      -> enrich()                  adds the brand column           -> reddit_enriched.csv
      -> brand_sentiment()         % positive per brand             -> brand_results.csv
      -> topic_sentiment()         % positive per named topic       -> topic_sentiment.csv
      -> topic_brand_sentiment()   % positive per topic and brand   -> topic_brand_sentiment.csv

All figures are computed from the rows given; nothing is estimated or filled
in. Rows without a sentiment label are excluded from percentages and counted
separately.
"""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from bparadigm.utils import get_logger

logger = get_logger(__name__)

BRANDS = ("Apple", "Samsung", "Both")
REQUIRED_FOR_ENRICH = ("mentions_apple", "mentions_samsung")


def brand_of(mentions_apple: bool, mentions_samsung: bool) -> str | None:
    """Notebook 09's brand rule."""
    if mentions_apple and mentions_samsung:
        return "Both"
    if mentions_apple:
        return "Apple"
    if mentions_samsung:
        return "Samsung"
    return None


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def enrich(topics_df: pd.DataFrame) -> pd.DataFrame:
    """Add ``brand`` (Apple / Samsung / Both) to the topic-labelled corpus."""
    missing = [c for c in REQUIRED_FOR_ENRICH if c not in topics_df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}; run scripts/run_topic_discovery.py first.")
    out = topics_df.copy()
    apple, samsung = _as_bool(out["mentions_apple"]), _as_bool(out["mentions_samsung"])
    out["brand"] = [brand_of(a, s) for a, s in zip(apple, samsung, strict=True)]
    return out


def _topic_name_column(df: pd.DataFrame) -> str:
    for column in ("topic_name", "topic_label"):
        if column in df.columns:
            return column
    raise ValueError("Need a 'topic_name' or 'topic_label' column.")


def _scored(df: pd.DataFrame) -> pd.DataFrame:
    if "sentiment" not in df.columns:
        raise ValueError("Need a 'sentiment' column (positive/negative).")
    sentiment = df["sentiment"].astype("string").str.strip().str.lower()
    out = df.loc[sentiment.isin(["positive", "negative"])].copy()
    out["_positive"] = sentiment.loc[out.index].eq("positive")
    dropped = len(df) - len(out)
    if dropped:
        logger.info("Excluded %d rows without a positive/negative sentiment", dropped)
    return out


def _pct_positive(group) -> float:
    return round(float(group.mean()) * 100, 1)


def brand_sentiment(df: pd.DataFrame, brands: Iterable[str] = ("Apple", "Samsung")) -> pd.DataFrame:
    """brand, n, pct_positive — the dashboard's brand_results.csv contract."""
    scored = _scored(df)
    if "brand" not in scored.columns:
        raise ValueError("Need a 'brand' column; call enrich() first.")
    brands = list(brands)
    result = (scored[scored["brand"].isin(brands)]
              .groupby("brand")["_positive"]
              .agg(n="size", pct_positive=_pct_positive)
              .reset_index())
    result["n"] = result["n"].astype(int)
    return result.sort_values("brand").reset_index(drop=True)


def topic_sentiment(df: pd.DataFrame, min_n: int = 25) -> pd.DataFrame:
    """topic_name, n, pct_positive for named topics with at least ``min_n`` posts."""
    if min_n < 1:
        raise ValueError("min_n must be >= 1")
    scored = _scored(df)
    column = _topic_name_column(scored)
    named = scored[scored[column].notna() & (scored[column].astype(str).str.strip() != "")]
    result = (named.groupby(column)["_positive"]
              .agg(n="size", pct_positive=_pct_positive)
              .reset_index()
              .rename(columns={column: "topic_name"}))
    result = result[result["n"] >= min_n]
    return result.sort_values(["pct_positive", "topic_name"]).reset_index(drop=True)


def topic_brand_sentiment(df: pd.DataFrame, min_n: int = 5,
                          brands: Iterable[str] = ("Apple", "Samsung")) -> pd.DataFrame:
    """topic_name, brand, n, pct_positive for topics discussed for several brands."""
    scored = _scored(df)
    column = _topic_name_column(scored)
    sub = scored[scored[column].notna() & scored["brand"].isin(list(brands))]
    result = (sub.groupby([column, "brand"])["_positive"]
              .agg(n="size", pct_positive=_pct_positive)
              .reset_index()
              .rename(columns={column: "topic_name"}))
    result = result[result["n"] >= min_n]
    # keep topics present for more than one brand: the comparison is the point
    multi = result.groupby("topic_name")["brand"].transform("nunique") > 1
    return result[multi].sort_values(["topic_name", "brand"]).reset_index(drop=True)


def summary(df: pd.DataFrame) -> dict:
    """Headline counts for logs and the API."""
    scored = _scored(df)
    column = next((c for c in ("topic_name", "topic_label") if c in df.columns), None)
    return {
        "posts": int(len(df)),
        "posts_with_sentiment": int(len(scored)),
        "pct_positive": _pct_positive(scored["_positive"]) if len(scored) else None,
        "posts_in_named_topics": int(df[column].notna().sum()) if column else None,
        "brands": {k: int(v) for k, v in df["brand"].value_counts().items()} if "brand" in df else {},
    }
