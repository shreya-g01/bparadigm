"""Dashboard API client: error handling and end-to-end contract with api/fast.py."""

import httpx
import numpy as np
import pandas as pd
import pytest

from dashboard.components import api_client


@pytest.fixture
def routed_to_app(route_api_client_to_app):
    return route_api_client_to_app


def test_unreachable_api_raises_dashboard_error(monkeypatch):
    def refuse(method, url, **kwargs):
        raise httpx.ConnectError("Connection refused", request=httpx.Request(method, url))

    monkeypatch.setattr(api_client.httpx, "request", refuse)
    with pytest.raises(api_client.DashboardAPIError, match="unreachable"):
        api_client.get_model_health()


def test_http_error_includes_server_detail(routed_to_app, no_baseline_model):
    with pytest.raises(api_client.DashboardAPIError, match="unavailable"):
        api_client.analyze_review("hello")


def test_health_round_trip(routed_to_app, baseline_model):
    assert api_client.get_model_health()["models"][0]["loaded"] is True


def test_analyze_review_round_trip(routed_to_app, baseline_model):
    result = api_client.analyze_review("great phone love it", "Apple", "iPhone", "Manual")
    assert result["sentiment"] == "Positive"
    assert isinstance(result["sentiment_confidence"], float)


def test_analyze_dataframe_serialises_nan_and_timestamps(routed_to_app, baseline_model):
    frame = pd.DataFrame({
        "text": ["great phone love it", np.nan, "terrible service awful"],
        "brand": ["Apple", np.nan, 42],
        "date": [pd.Timestamp("2019-04-01"), pd.NaT, "2019-04-03"],
    })
    out = api_client.analyze_dataframe(frame)
    payload = routed_to_app[-1]["reviews"]
    assert payload[1] == {"text": "", "brand": "Unknown", "product": "Unknown",
                          "source": "CSV Upload", "date": None}
    assert payload[0]["date"].startswith("2019-04-01")
    assert payload[2]["brand"] == "42"
    assert out["sentiment"].tolist() == ["Positive", "Unknown", "Negative"]


def test_analyze_dataframe_requires_text_column():
    with pytest.raises(ValueError, match="text"):
        api_client.analyze_dataframe(pd.DataFrame({"review": ["x"]}))
    with pytest.raises(ValueError, match="no rows"):
        api_client.analyze_dataframe(pd.DataFrame({"text": []}))


# --- Status classification and response validation -------------------------

def _raise(exc_factory):
    def handler(method, url, **kwargs):
        raise exc_factory(httpx.Request(method, url))
    return handler


def _respond(status, payload):
    def handler(method, url, **kwargs):
        return httpx.Response(status, json=payload, request=httpx.Request(method, url))
    return handler


def test_status_ready(routed_to_app, baseline_model):
    status = api_client.check_api_status()
    assert status.state == "ready" and status.version == "sentiment-baseline"


def test_status_model_unavailable(routed_to_app, no_baseline_model):
    status = api_client.check_api_status()
    assert status.state == "model_unavailable"
    assert "model" in status.message.lower()


def test_status_unreachable(monkeypatch):
    monkeypatch.setattr(api_client.httpx, "request",
                        _raise(lambda r: httpx.ConnectError("refused", request=r)))
    assert api_client.check_api_status().state == "unreachable"


def test_status_waking_on_timeout(monkeypatch):
    monkeypatch.setattr(api_client.httpx, "request",
                        _raise(lambda r: httpx.ReadTimeout("slow", request=r)))
    status = api_client.check_api_status()
    assert status.state == "waking"
    assert "wake up" in status.message


@pytest.mark.parametrize("payload", [{"status": "ok"}, ["x"], {"models": "nope"}])
def test_status_invalid_when_url_is_not_this_api(monkeypatch, payload):
    monkeypatch.setattr(api_client.httpx, "request", _respond(200, payload))
    assert api_client.check_api_status().state == "invalid"


def test_status_invalid_on_non_json(monkeypatch):
    def handler(method, url, **kwargs):
        return httpx.Response(200, text="<html>hi</html>", request=httpx.Request(method, url))
    monkeypatch.setattr(api_client.httpx, "request", handler)
    assert api_client.check_api_status().state == "invalid"


def test_analyze_review_rejects_malformed_result(monkeypatch):
    monkeypatch.setattr(api_client.httpx, "request", _respond(200, {"label": "Positive"}))
    with pytest.raises(api_client.DashboardAPIError, match="invalid") as info:
        api_client.analyze_review("great")
    assert info.value.kind == "invalid"


def test_analyze_dataframe_rejects_misaligned_results(monkeypatch):
    one = {"sentiment": "Positive", "sentiment_confidence": 0.9}
    monkeypatch.setattr(api_client.httpx, "request", _respond(200, {"results": [one]}))
    with pytest.raises(api_client.DashboardAPIError, match="invalid batch"):
        api_client.analyze_dataframe(pd.DataFrame({"text": ["a", "b"]}))


def test_analyze_dataframe_row_limit(monkeypatch):
    monkeypatch.setattr(api_client, "MAX_CSV_ROWS", 2)
    with pytest.raises(ValueError, match="limit is 2"):
        api_client.analyze_dataframe(pd.DataFrame({"text": ["a", "b", "c"]}))


def test_http_error_shows_api_detail(monkeypatch):
    monkeypatch.setattr(api_client.httpx, "request", _respond(413, {"detail": "At most 5000 items"}))
    with pytest.raises(api_client.DashboardAPIError, match="413.*At most 5000") as info:
        api_client.analyze_review("x")
    assert info.value.kind == "http"
