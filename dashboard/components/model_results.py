"""'Latest model results' panel: brand and topic tables written by the pipeline.

Reads ONLY pipeline outputs in raw_data/processed/:
    brand_results.csv     scripts/build_insights.py (notebook 09)
    topic_results.csv     notebook 08 research record (or scripts/run_topic_discovery.py
                          output when promoted by the user)
    topic_sentiment.csv   scripts/build_insights.py (optional)

It never falls back to dashboard/data/ or other sample files: if a pipeline
output is missing, the panel says so and shows the command that creates it.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_RESULTS_ROOT = PROJECT_ROOT / "raw_data" / "processed"

BRAND_RESULTS_PATH = PIPELINE_RESULTS_ROOT / "brand_results.csv"
TOPIC_RESULTS_PATH = PIPELINE_RESULTS_ROOT / "topic_results.csv"
TOPIC_SENTIMENT_PATH = PIPELINE_RESULTS_ROOT / "topic_sentiment.csv"

PRODUCERS = {
    "brand_results.csv": "python scripts/build_insights.py",
    "topic_results.csv": "notebooks/08_topic_modelling.ipynb (research record) or "
                         "python scripts/run_topic_discovery.py",
    "topic_sentiment.csv": "python scripts/build_insights.py",
}
BRAND_COLUMNS = {"brand", "n", "pct_positive"}
TOPIC_COLUMNS = {"topic", "count", "example"}


def load_result_table(path: Path, required: set[str]) -> tuple[pd.DataFrame | None, str | None]:
    """Return (table, None) or (None, reason). Never substitutes other data."""
    path = Path(path)
    if not path.exists():
        return None, f"Missing {path.name}. Create it with: {PRODUCERS.get(path.name, 'the pipeline')}"
    try:
        table = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        return None, f"Could not read {path.name}: {exc}"
    missing = required - set(table.columns)
    if missing:
        return None, f"{path.name} is missing columns {sorted(missing)}"
    if table.empty:
        return None, f"{path.name} is empty."
    return table, None


SKY = "#68B6D9"
NAVY = "#17324D"
GRID = "#DCE8EF"


def _style_horizontal_chart(
    figure,
    *,
    x_title: str,
    height: int,
):
    figure.update_traces(
        marker_color=SKY,
        marker_line_width=0,
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}<br>%{x}<extra></extra>",
    )

    figure.update_layout(
        height=height,
        margin=dict(l=8, r=48, t=8, b=42),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        font=dict(color=NAVY),
    )

    figure.update_xaxes(
        title=x_title,
        showgrid=True,
        gridcolor=GRID,
        zeroline=False,
    )

    figure.update_yaxes(
        title=None,
        showgrid=False,
    )

    return figure


def render_model_results() -> None:
    st.divider()
    st.header("Latest model results")
    st.caption(
        "Pipeline outputs in raw_data/processed/: brand sentiment from "
        "scripts/build_insights.py, topics from BERTopic (notebook 08)."
    )

    brand_results, brand_error = load_result_table(BRAND_RESULTS_PATH, BRAND_COLUMNS)
    topic_results, topic_error = load_result_table(TOPIC_RESULTS_PATH, TOPIC_COLUMNS)
    for error in (brand_error, topic_error):
        if error:
            st.warning(error)
    if brand_results is None or topic_results is None:
        return

    brand_sector, topic_sector = st.columns(
        [1, 1.15],
        gap="large",
    )

    with brand_sector:
        with st.container(border=True):
            st.subheader("Brand sentiment comparison")
            st.caption("Positive sentiment by brand")

            brand_columns = st.columns(len(brand_results))

            for column, row in zip(
                brand_columns,
                brand_results.itertuples(index=False),
                strict=True,
            ):
                column.metric(
                    label=str(row.brand),
                    value=f"{float(row.pct_positive):.1f}%",
                    delta=f"{int(row.n):,} posts",
                    delta_color="off",
                )

            brand_chart = brand_results.sort_values(
                "pct_positive",
                ascending=True,
            )

            brand_figure = px.bar(
                brand_chart,
                x="pct_positive",
                y="brand",
                orientation="h",
                text="pct_positive",
            )

            brand_figure.update_traces(
                texttemplate="%{x:.1f}%",
            )

            brand_figure = _style_horizontal_chart(
                brand_figure,
                x_title="Positive sentiment",
                height=350,
            )

            brand_figure.update_xaxes(
                range=[0, 105],
                ticksuffix="%",
            )

            st.plotly_chart(
                brand_figure,
                use_container_width=True,
                config={"displayModeBar": False},
            )

    with topic_sector:
        with st.container(border=True):
            st.subheader("Top conversation topics")
            st.caption("Topics ranked by number of mentions")

            ranked_topics = (
                topic_results
                .sort_values("count", ascending=False)
                .reset_index(drop=True)
            )

            top_topics = (
                ranked_topics
                .head(10)
                .sort_values("count", ascending=True)
            )

            topic_figure = px.bar(
                top_topics,
                x="count",
                y="topic",
                orientation="h",
                text="count",
            )

            topic_figure.update_traces(
                texttemplate="%{x:,.0f}",
            )

            topic_figure = _style_horizontal_chart(
                topic_figure,
                x_title="Mentions",
                height=500,
            )

            st.plotly_chart(
                topic_figure,
                use_container_width=True,
                config={"displayModeBar": False},
            )

    with st.container(border=True):
        st.subheader("Topic details")

        ranked_topics = (
            topic_results
            .sort_values("count", ascending=False)
            .reset_index(drop=True)
        )

        st.dataframe(
            ranked_topics,
            use_container_width=True,
            hide_index=True,
            column_config={
                "topic": st.column_config.TextColumn(
                    "Topic",
                    width="medium",
                ),
                "count": st.column_config.NumberColumn(
                    "Mentions",
                    format="%d",
                ),
                "example": st.column_config.TextColumn(
                    "Example",
                    width="large",
                ),
            },
        )

    topic_sentiment, _ = load_result_table(TOPIC_SENTIMENT_PATH, {"topic_name", "n", "pct_positive"})
    if topic_sentiment is not None:
        with st.container(border=True):
            st.subheader("Sentiment by topic")
            st.caption("Share of positive posts per named topic (topics with at least 25 posts)")
            st.dataframe(
                topic_sentiment,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "topic_name": st.column_config.TextColumn("Topic", width="large"),
                    "n": st.column_config.NumberColumn("Posts", format="%d"),
                    "pct_positive": st.column_config.NumberColumn("Positive", format="%.1f%%"),
                },
            )

    latest_timestamp = max(
        BRAND_RESULTS_PATH.stat().st_mtime,
        TOPIC_RESULTS_PATH.stat().st_mtime,
    )

    st.caption(
        "Results refresh automatically when this page reruns. "
        f"Latest file timestamp: "
        f"{pd.Timestamp(latest_timestamp, unit='s'):%Y-%m-%d %H:%M}"
    )
