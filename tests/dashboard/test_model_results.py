"""'Latest model results' and 'Model versions' never show substitute data."""

import pandas as pd

from dashboard.components import data as data_mod
from dashboard.components import model_results as mr
from dashboard.components import model_versions as mv


def test_paths_are_pipeline_outputs_only():
    for path in (mr.BRAND_RESULTS_PATH, mr.TOPIC_RESULTS_PATH, mr.TOPIC_SENTIMENT_PATH):
        assert path.parent == mr.PIPELINE_RESULTS_ROOT
        assert "dashboard" not in path.parts[-3:]


def test_missing_table_reports_producer(tmp_path):
    table, error = mr.load_result_table(tmp_path / "brand_results.csv", mr.BRAND_COLUMNS)
    assert table is None and "build_insights" in error


def test_wrong_columns_and_empty_rejected(tmp_path):
    path = tmp_path / "brand_results.csv"
    pd.DataFrame({"brand": ["A"]}).to_csv(path, index=False)
    assert "missing columns" in mr.load_result_table(path, mr.BRAND_COLUMNS)[1]
    pd.DataFrame(columns=["brand", "n", "pct_positive"]).to_csv(path, index=False)
    assert "empty" in mr.load_result_table(path, mr.BRAND_COLUMNS)[1]


def test_valid_table_loads(tmp_path):
    path = tmp_path / "topic_results.csv"
    pd.DataFrame({"topic": ["A"], "count": [1], "example": ["e"]}).to_csv(path, index=False)
    table, error = mr.load_result_table(path, mr.TOPIC_COLUMNS)
    assert error is None and len(table) == 1


def test_sample_extract_is_not_a_dashboard_source(tmp_path, monkeypatch):
    """The 50-post sentiment_baseline_results.csv must never become the dataset."""
    monkeypatch.setattr(data_mod, "PROJECT_ROOT", tmp_path)
    pd.DataFrame({"text": ["x"], "sentiment": ["positive"]}).to_csv(
        tmp_path / "sentiment_baseline_results.csv", index=False)
    assert data_mod.load_dashboard_data().mode == "demo"


def test_registry_frame(isolated_model_registry):
    assert mv.registry_frame().empty
    isolated_model_registry.write_text(
        '{"version_id": "v1", "model_name": "a", "commit": "0123456789abc"}\n'
        '{"version_id": "v2", "model_name": "b", "commit": null}\n', encoding="utf-8")
    frame = mv.registry_frame()
    assert frame["version_id"].tolist() == ["v2", "v1"]       # newest first
    assert frame["commit"].tolist() == ["unknown", "01234567"]
