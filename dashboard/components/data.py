"""Dashboard data adapter.

Real analyzed CSV output is preferred. Demo rows are isolated here so they can
be removed as soon as the analytics/API phases expose persisted review data.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DashboardData:
    reviews: pd.DataFrame
    mode: str
    source_path: str | None


DEMO_REVIEWS = [
    ("Apple", "iPhone 15", "Amazon", "The camera is exceptional, even at night.", "Positive", 0.98, "Product Quality"),
    ("Samsung", "Galaxy S24", "Reddit", "Battery life easily gets me through the day.", "Positive", 0.94, "Battery"),
    ("Apple", "iPhone 15", "Reddit", "The latest update made the phone run hot.", "Negative", 0.91, "Features"),
    ("Google", "Pixel 8", "Amazon", "Clean software and genuinely useful AI features.", "Positive", 0.96, "Features"),
    ("Samsung", "Galaxy S24", "Amazon", "Customer support kept transferring my case.", "Negative", 0.93, "Customer Service"),
    ("Google", "Pixel 8", "Reddit", "Great photos but charging is still too slow.", "Negative", 0.87, "Battery"),
    ("Apple", "AirPods Pro", "Amazon", "Noise cancellation is worth every penny.", "Positive", 0.97, "Pricing"),
    ("Samsung", "Galaxy Buds", "Reddit", "Comfortable design, but the app disconnects.", "Negative", 0.88, "Design"),
    ("Google", "Pixel Buds", "Amazon", "Delivery was fast and setup took seconds.", "Positive", 0.92, "Delivery"),
    ("Apple", "iPhone 15", "Reddit", "Premium build quality and a very bright display.", "Positive", 0.95, "Design"),
    ("Samsung", "Galaxy S24", "Amazon", "The screen is excellent but the price is steep.", "Negative", 0.84, "Pricing"),
    ("Google", "Pixel 8", "Reddit", "Support replaced my faulty device quickly.", "Positive", 0.90, "Customer Service"),
]


def _demo_frame() -> pd.DataFrame:
    today = date.today()
    rows = []
    for index in range(72):
        brand, product, source, text, sentiment, confidence, topic = DEMO_REVIEWS[index % len(DEMO_REVIEWS)]
        rows.append(
            {
                "brand": brand,
                "product": product,
                "source": source,
                "text": text,
                "sentiment": sentiment,
                "confidence": confidence,
                "topic": topic,
                "date": today - timedelta(days=71 - index),
            }
        )
    return pd.DataFrame(rows)


def _normalise(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    aliases = {
        "review": "text",
        "content": "text",
        "body": "text",
        "selftext": "text",
        "created_utc": "date",
        "subreddit": "source",
        "predicted_sentiment": "sentiment",
        "sentiment_label": "sentiment",
        "sentiment_confidence": "confidence",
        "sentiment_score": "confidence",
        "category": "topic",
        "created_at": "date",
    }
    # Never rename a fallback column onto an existing canonical column: Reddit
    # exports commonly contain both `selftext` and the already-combined `text`.
    # Duplicate column names make `df["text"]` return a DataFrame and break
    # downstream groupby aggregations.
    renames = {
        source: target
        for source, target in aliases.items()
        if source in df.columns and target not in df.columns
    }
    df = df.rename(columns=renames)
    # Notebook 08 writes human-readable topics as `topic_name`; the exported
    # reddit_enriched.csv calls the same column `topic_label`. Accept both.
    label_column = next((c for c in ("topic_label", "topic_name") if c in df), None)
    if label_column:
        readable_topics = df[label_column].replace("", pd.NA)
        if "topic" in df:
            # Posts BERTopic could not place (topic -1) and posts in topics the
            # team did not name (spam, automated threads) get readable buckets
            # instead of raw ids such as "Topic -1" or "Topic 29".
            df["topic"] = readable_topics.fillna(df["topic"].map(_unnamed_topic_label))
        else:
            df["topic"] = readable_topics
    defaults = {
        "brand": "Unspecified",
        "product": "All products",
        "source": "Analysis output",
        "text": "Review text unavailable",
        "sentiment": "Unknown",
        "confidence": 0.0,
        "topic": "Unclassified",
    }
    for column, value in defaults.items():
        if column not in df:
            df[column] = value
        elif column != "confidence":
            # Missing cells would otherwise become the strings "nan"/"None"
            # or break sorting of the sidebar filter options.
            df[column] = df[column].where(df[column].notna(), value).astype(str)
    if "date" not in df:
        df["date"] = pd.date_range(end=pd.Timestamp.today(), periods=len(df), freq="D")
    date_values = pd.to_numeric(df["date"], errors="coerce")
    if date_values.notna().any() and date_values.dropna().median() > 100_000_000:
        df["date"] = pd.to_datetime(date_values, unit="s", errors="coerce")
    else:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["date"] = df["date"].fillna(pd.Timestamp.today())
    df["sentiment"] = df["sentiment"].astype(str).str.title()
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(0).clip(0, 1)
    return df[list(defaults) + ["date"]]


NO_TOPIC = "No clear topic"
OTHER_TOPICS = "Other (unnamed topics)"
UNNAMED_TOPICS = {NO_TOPIC, OTHER_TOPICS, "Unclassified"}


def _unnamed_topic_label(value) -> str:
    if pd.isna(value):
        return "Unclassified"
    try:
        return NO_TOPIC if int(value) == -1 else OTHER_TOPICS
    except (TypeError, ValueError):
        return OTHER_TOPICS


def load_dashboard_data() -> DashboardData:
    # Only full pipeline outputs are accepted. Sample extracts (e.g. the
    # 50-post sentiment_baseline_results.csv / recent_voice.csv) are never
    # used as the analysis dataset; with no output, clearly labelled demo
    # rows are shown instead (mode == "demo").
    candidates = [
        PROJECT_ROOT / "raw_data" / "processed" / "reddit_enriched.csv",
        PROJECT_ROOT / "reddit_enriched.csv",
        PROJECT_ROOT / "bparadigm" / "raw_data" / "processed" / "reddit_enriched.csv",
        PROJECT_ROOT / "bparadigm" / "reddit_enriched.csv",
        PROJECT_ROOT / "raw_data" / "processed" / "reviews_analyzed.csv",
        PROJECT_ROOT / "data" / "processed" / "reviews_analyzed.csv",
    ]
    for path in candidates:
        if path.exists():
            frame = _normalise(pd.read_csv(path))
            if not frame.empty:
                return DashboardData(frame, "analysis output", str(path.relative_to(PROJECT_ROOT)))
    return DashboardData(_normalise(_demo_frame()), "demo", None)


def load_recent_voice() -> pd.DataFrame | None:
    """Load the curated recent-voice feed independently from analytics data."""
    candidates = [
        PROJECT_ROOT / "raw_data" / "processed" / "recent_voice.csv",
        PROJECT_ROOT / "recent_voice.csv",
        PROJECT_ROOT / "bparadigm" / "raw_data" / "processed" / "recent_voice.csv",
        PROJECT_ROOT / "bparadigm" / "recent_voice.csv",
    ]
    for path in candidates:
        if path.exists():
            frame = _normalise(pd.read_csv(path))
            if not frame.empty:
                return frame
    return None
