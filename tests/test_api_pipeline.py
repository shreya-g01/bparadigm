"""API endpoints added for the pipeline: /models, /insights, optional topic/category."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.fast as fast
import bparadigm.run_metadata as rm


@pytest.fixture
def client():
    with TestClient(fast.app) as c:
        yield c


def test_models_lists_registry(client, isolated_model_registry):
    isolated_model_registry.write_text(
        '{"version_id": "v1", "model_name": "sentiment-baseline"}\n'
        '{"version_id": "v2", "model_name": "topic-bertopic"}\n', encoding="utf-8")
    assert [r["version_id"] for r in client.get("/models").json()["runs"]] == ["v1", "v2"]
    only = client.get("/models", params={"model_name": "topic-bertopic"}).json()["runs"]
    assert [r["version_id"] for r in only] == ["v2"]


def test_insights_serves_pipeline_tables(client, tmp_path, monkeypatch):
    monkeypatch.setattr(fast, "PROCESSED", tmp_path)
    pd.DataFrame({"brand": ["Apple"], "n": [3], "pct_positive": [66.7]}).to_csv(
        tmp_path / "brand_results.csv", index=False)
    body = client.get("/insights/brands").json()
    assert body["rows"] == [{"brand": "Apple", "n": 3, "pct_positive": 66.7}]
    assert body["source"].endswith("brand_results.csv")


def test_insights_missing_and_unknown(client, tmp_path, monkeypatch):
    monkeypatch.setattr(fast, "PROCESSED", tmp_path)
    missing = client.get("/insights/topic_sentiment")
    assert missing.status_code == 404 and "build_insights" in missing.json()["detail"]
    assert client.get("/insights/secrets").status_code == 404


def test_insights_nan_becomes_null(client, tmp_path, monkeypatch):
    monkeypatch.setattr(fast, "PROCESSED", tmp_path)
    pd.DataFrame({"topic": ["A"], "count": [2], "example": [None]}).to_csv(
        tmp_path / "topic_results.csv", index=False)
    assert client.get("/insights/topics").json()["rows"] == [{"topic": "A", "count": 2, "example": None}]


def test_health_lists_optional_models(client, baseline_model):
    names = [m["name"] for m in client.get("/health").json()["models"]]
    assert names == ["sentiment", "topic_model", "topic_classifier"]


class _FakeTopics:
    def assign(self, texts):
        return [{"topic_id": 0, "topic": f"topic for {t[:5]}", "probability": 0.9} for t in texts]


class _FakeCategories:
    kind = "sklearn"

    def predict(self, texts):
        return [{"category": "Battery", "confidence": 0.8} for _ in texts]


class _Broken:
    def assign(self, texts):
        raise RuntimeError("boom")


def test_analyze_fills_topic_and_category_from_models(client, baseline_model, monkeypatch):
    monkeypatch.setattr(fast, "_topic_assigner", _FakeTopics())
    monkeypatch.setattr(fast, "_category_classifier", _FakeCategories())
    body = client.post("/analyze_batch", json={"reviews": [{"text": "great phone"},
                                                           {"text": "  "}]}).json()["results"]
    assert body[0]["topic"] == "topic for great" and body[0]["category"] == "Battery"
    assert body[1]["topic"] is None and body[1]["category"] is None   # blank row stays aligned


def test_analyze_without_models_returns_null(client, baseline_model, monkeypatch):
    monkeypatch.setattr(fast, "_topic_assigner", None)
    monkeypatch.setattr(fast, "_category_classifier", None)
    body = client.post("/analyze", json={"text": "great phone"}).json()
    assert body["topic"] is None and body["category"] is None


def test_failing_optional_model_does_not_break_sentiment(client, baseline_model, monkeypatch):
    monkeypatch.setattr(fast, "_topic_assigner", _Broken())
    response = client.post("/analyze", json={"text": "great phone"})
    assert response.status_code == 200
    assert response.json()["sentiment"] == "Positive" and response.json()["topic"] is None


def test_provisioning_reports_missing_models(tmp_path, monkeypatch):
    monkeypatch.setattr(fast.settings, "api_enable_topic_model", True)
    monkeypatch.setattr(fast.settings, "model_topic_model_path", str(tmp_path / "tm"))
    monkeypatch.setattr(fast.settings, "model_topic_classifier_path", str(tmp_path / "tc"))
    fast.provision_optional_models()
    assert fast._topic_assigner is None and fast._category_classifier is None
    assert "run_topic_discovery" in fast._optional_status["topic_model"]["error"]
    assert fast._optional_status["topic_classifier"]["loaded"] is False


def test_health_version_id_from_run_metadata(client, baseline_model, tmp_path, monkeypatch):
    model_file = tmp_path / "model.joblib"
    model_file.write_bytes(b"x")
    meta = rm.build_run_metadata(model_name="sentiment-baseline", model_type="t",
                                 model_dir=model_file, model_config={}, training_settings={},
                                 datasets=[], started_at=rm.utc_now(), finished_at=rm.utc_now())
    rm.write_run_metadata(meta, model_file, registry_path=None)
    monkeypatch.setattr(fast.sentiment_module, "MODEL_PATH", model_file)
    assert client.get("/health").json()["models"][0]["version_id"] == meta["version_id"]
