"""Live sentiment analysis using the deployed BrandParadigm API."""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit only puts dashboard/ on sys.path. Add the repo root so this page
# also works when it is opened directly (fresh server, refresh, shared link).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from dashboard.components.api_client import (  # noqa: E402
    API_BASE_URL,
    DashboardAPIError,
    MAX_CSV_ROWS,
    analyze_dataframe,
    analyze_review,
    check_api_status,
)
from dashboard.components.page_shell import configure_page  # noqa: E402


configure_page("Live Analysis")
st.caption("Analyze customer reviews with the connected sentiment model.")

status_col, service_col = st.columns([1, 2])

with status_col:
    check_connection = st.button(
        "Check model connection",
        use_container_width=True,
    )

with service_col:
    st.caption(f"Connected service: {API_BASE_URL}")

if check_connection:
    with st.spinner("Checking the deployed model..."):
        status = check_api_status()

    if status.state == "ready":
        st.success(status.message)
    elif status.state == "model_unavailable":
        st.warning(status.message)
    elif status.state == "waking":
        st.info(status.message)
    elif status.state == "invalid":
        st.error(status.message)
    else:
        st.warning(f"Could not reach the sentiment service: {status.message}")


with st.container(border=True):
    st.subheader("Analyze one review")

    with st.form("review-form"):
        review_text = st.text_area(
            "Customer review",
            placeholder=(
                "The battery lasts all day, but delivery was slow."
            ),
            height=130,
        )

        brand_col, product_col, source_col = st.columns(3)

        with brand_col:
            brand = st.text_input(
                "Brand",
                value="Unknown",
            )

        with product_col:
            product = st.text_input(
                "Product",
                value="Unknown",
            )

        with source_col:
            source = st.text_input(
                "Source",
                value="Manual",
            )

        submitted = st.form_submit_button(
            "Analyze review",
            use_container_width=True,
        )

    if submitted:
        if not review_text.strip():
            st.warning("Enter a customer review before analyzing.")

        else:
            try:
                with st.spinner("Analyzing the review..."):
                    prediction = analyze_review(
                        review_text,
                        brand,
                        product,
                        source,
                    )

                sentiment_col, confidence_col = st.columns(2)

                sentiment_col.metric(
                    "Sentiment",
                    prediction["sentiment"],
                )

                confidence_col.metric(
                    "Confidence",
                    f"{prediction['sentiment_confidence']:.1%}",
                )

                scores = prediction.get("sentiment_scores", {})
                if scores:
                    score_frame = pd.DataFrame(
                        {
                            "Sentiment": list(scores),
                            "Probability": list(scores.values()),
                        }
                    )
                    st.dataframe(
                        score_frame,
                        hide_index=True,
                        use_container_width=True,
                        column_config={
                            "Probability": st.column_config.ProgressColumn(
                                "Probability",
                                min_value=0.0,
                                max_value=1.0,
                                format="percent",
                            ),
                        },
                    )

            except DashboardAPIError as exc:
                st.warning(f"Review analysis failed: {exc}")


with st.container(border=True):
    st.subheader("Analyze a CSV")
    st.caption(
        "Upload a CSV containing a text column. "
        "Brand, product, source, and date are optional. "
        f"Up to {MAX_CSV_ROWS:,} rows per file."
    )

    uploaded_file = st.file_uploader(
        "Customer-review CSV",
        type=["csv"],
    )

    if uploaded_file is not None:
        try:
            uploaded_dataframe = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.warning(f"Could not read the uploaded CSV: {exc}")
        else:
            st.dataframe(
                uploaded_dataframe.head(20),
                hide_index=True,
                use_container_width=True,
            )

            analyze_upload = st.button(
                "Analyze uploaded reviews",
                use_container_width=True,
            )

            if analyze_upload:
                try:
                    with st.spinner(
                        f"Analyzing {len(uploaded_dataframe):,} reviews..."
                    ):
                        results = analyze_dataframe(uploaded_dataframe)

                    st.session_state["live_results"] = results
                    st.success(
                        f"Analyzed {len(results):,} reviews."
                    )

                except (DashboardAPIError, ValueError) as exc:
                    # Never leave an earlier upload's results on screen.
                    st.session_state.pop("live_results", None)
                    st.warning(f"CSV analysis failed: {exc}")


if "live_results" in st.session_state:
    results = st.session_state["live_results"]

    with st.container(border=True):
        st.subheader("Analysis results")
        model_versions = sorted(set(results.get("model_version", pd.Series(dtype=str)).dropna()))
        st.caption(
            "Live analysis of your upload — not part of the research dataset."
            + (f" Model: {', '.join(model_versions)}." if model_versions else "")
            + (" Rows with empty text are marked Unknown." if (results.get("sentiment") == "Unknown").any() else "")
        )
        st.dataframe(
            results,
            hide_index=True,
            use_container_width=True,
        )

        st.download_button(
            "Download analyzed results",
            results.to_csv(index=False),
            "brandparadigm_analysis.csv",
            "text/csv",
            use_container_width=True,
        )
