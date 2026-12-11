import pytest
from fastapi.testclient import TestClient

from api.fast import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_root_needs_no_model(client, no_baseline_model):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_reports_missing_model(client, no_baseline_model):
    model = client.get("/health").json()["models"][0]
    assert model["name"] == "sentiment"
    assert model["loaded"] is False
    assert "model" in model["error"].lower()


def test_health_reports_loaded_model(client, baseline_model):
    model = client.get("/health").json()["models"][0]
    # version_id comes from run_metadata.json beside the model (None when absent)
    assert model == {"name": "sentiment", "loaded": True, "version": "sentiment-baseline",
                     "error": None, "version_id": model["version_id"]}


def test_predict(client, baseline_model):
    response = client.get("/predict", params={"text": "great phone love it"})
    assert response.status_code == 200
    assert response.json()["label"] == "Positive"


@pytest.mark.parametrize("text", ["", "   "])
def test_predict_rejects_blank(client, baseline_model, text):
    assert client.get("/predict", params={"text": text}).status_code == 400


def test_predict_requires_text_param(client, baseline_model):
    assert client.get("/predict").status_code == 422


def test_predict_batch(client, baseline_model):
    response = client.post("/predict_batch", json={"texts": ["great phone", "awful battery"]})
    assert response.status_code == 200
    assert [r["label"] for r in response.json()] == ["Positive", "Negative"]


def test_predict_batch_validation(client, baseline_model):
    assert client.post("/predict_batch", json={"texts": []}).status_code == 400
    assert client.post("/predict_batch", json={"texts": "not a list"}).status_code == 422
    assert client.post("/predict_batch", json={}).status_code == 422


@pytest.mark.parametrize(
    ("method", "path", "kwargs"),
    [
        ("GET", "/predict", {"params": {"text": "hi"}}),
        ("POST", "/predict_batch", {"json": {"texts": ["hi"]}}),
        ("POST", "/analyze", {"json": {"text": "hi"}}),
        ("POST", "/analyze_batch", {"json": {"reviews": [{"text": "hi"}]}}),
    ],
)
def test_missing_model_returns_503_not_500(client, no_baseline_model, method, path, kwargs):
    response = client.request(method, path, **kwargs)
    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"].lower()


def test_analyze_contract_matches_dashboard(client, baseline_model):
    response = client.post(
        "/analyze",
        json={"text": "great phone love it", "brand": "Apple", "product": "iPhone", "source": "Manual"},
    )
    assert response.status_code == 200
    body = response.json()
    # Keys read by dashboard/Home.py and dashboard/pages/Live_Analysis.py
    assert body["sentiment"] == "Positive"
    assert 0.5 <= body["sentiment_confidence"] <= 1
    assert set(body["sentiment_scores"]) == {"Positive", "Negative"}
    assert body["topic"] is None and body["category"] is None
    assert body["brand"] == "Apple"


def test_analyze_rejects_blank(client, baseline_model):
    assert client.post("/analyze", json={"text": "  "}).status_code == 400


def test_analyze_batch_preserves_row_order_and_blank_rows(client, baseline_model):
    reviews = [
        {"text": "terrible service awful", "brand": "Samsung"},
        {"text": ""},
        {"text": "great phone love it", "brand": "Apple", "date": "2019-04-01"},
        {"text": None},
    ]
    response = client.post("/analyze_batch", json={"reviews": reviews})
    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == len(reviews)
    assert [r["sentiment"] for r in results] == ["Negative", "Unknown", "Positive", "Unknown"]
    assert results[1]["sentiment_confidence"] == 0.0
    assert results[2]["date"] == "2019-04-01"
    assert results[0]["brand"] == "Samsung" and results[1]["brand"] == "Unknown"


def test_analyze_batch_validation(client, baseline_model):
    assert client.post("/analyze_batch", json={"reviews": []}).status_code == 400
    assert client.post("/analyze_batch", json={"items": []}).status_code == 422


# --- Production safeguards -------------------------------------------------

import api.fast as fast  # noqa: E402


def test_health_reports_limits(client, baseline_model):
    limits = client.get("/health").json()["limits"]
    assert limits == {"max_batch_size": fast.MAX_BATCH_SIZE, "max_text_chars": fast.MAX_TEXT_CHARS}


def test_batch_size_limit_returns_413(client, baseline_model, monkeypatch):
    monkeypatch.setattr(fast, "MAX_BATCH_SIZE", 2)
    assert client.post("/predict_batch", json={"texts": ["a", "b", "c"]}).status_code == 413
    response = client.post("/analyze_batch", json={"reviews": [{"text": "a"}] * 3})
    assert response.status_code == 413
    assert "at most 2" in response.json()["detail"].lower()
    assert client.post("/analyze_batch", json={"reviews": [{"text": "a"}] * 2}).status_code == 200


def test_text_length_limit_returns_413(client, baseline_model, monkeypatch):
    monkeypatch.setattr(fast, "MAX_TEXT_CHARS", 10)
    long_text = "great " * 5
    assert client.get("/predict", params={"text": long_text}).status_code == 413
    assert client.post("/predict_batch", json={"texts": [long_text]}).status_code == 413
    assert client.post("/analyze", json={"text": long_text}).status_code == 413
    assert client.post("/analyze_batch", json={"reviews": [{"text": long_text}]}).status_code == 413


def test_analyze_reports_model_version(client, baseline_model):
    body = client.post("/analyze", json={"text": "great phone"}).json()
    assert body["model_version"] == "sentiment-baseline"


def test_provisioning_error_is_reported_by_health(client, no_baseline_model, monkeypatch):
    monkeypatch.setattr(fast.settings, "baseline_model_url", "https://example.com/model.joblib")
    monkeypatch.setattr(fast.settings, "baseline_model_sha256", None)
    fast.provision_model()
    model = client.get("/health").json()["models"][0]
    assert model["loaded"] is False
    assert "SHA256" in model["error"]
    monkeypatch.setattr(fast, "_provision_error", None)


def test_unhandled_errors_do_not_leak_internals(baseline_model, monkeypatch):
    def boom(_texts):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(fast, "predict_batch_with_scores", boom)
    with TestClient(app, raise_server_exceptions=False) as c:
        response = c.post("/analyze", json={"text": "great"})
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}


def test_docs_and_openapi_available(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/", "/health", "/predict", "/predict_batch", "/analyze", "/analyze_batch"} <= set(paths)
