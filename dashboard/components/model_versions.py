"""'Model versions' panel: the training-run registry (models/registry.jsonl)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from bparadigm.run_metadata import list_registered_runs


def registry_frame() -> pd.DataFrame:
    """One row per recorded run, newest first (empty frame if none)."""
    runs = list_registered_runs()
    columns = ["model_name", "version_id", "provenance", "finished_at", "commit", "model_dir"]
    if not runs:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(runs)
    for column in columns:
        if column not in frame:
            frame[column] = None
    frame["commit"] = frame["commit"].map(lambda c: c[:8] if isinstance(c, str) else "unknown")
    return frame[columns].iloc[::-1].reset_index(drop=True)


def render_model_versions() -> None:
    with st.container(border=True):
        st.subheader("Model versions")
        st.caption("Every training run writes run_metadata.json beside its model and a line "
                   "in models/registry.jsonl (code version, libraries, settings, data hashes).")
        frame = registry_frame()
        if frame.empty:
            st.info("No training runs recorded yet. Train a model, or register the existing "
                    "ones with: python scripts/register_model.py baseline")
            return
        st.dataframe(frame, hide_index=True, use_container_width=True)
