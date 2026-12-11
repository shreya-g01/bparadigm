from dataclasses import dataclass
from typing import Any

import httpx
import pandas as pd

from bparadigm.config.settings import get_settings

_settings = get_settings()
API_BASE_URL = _settings.dashboard_api_base_url.rstrip("/")
API_TIMEOUT = _settings.dashboard_api_timeout
HEALTH_TIMEOUT = _settings.dashboard_health_timeout
MAX_CSV_ROWS = _settings.dashboard_max_csv_rows

REVIEW_FIELDS = {
    "text": "",
    "brand": "Unknown",
    "product": "Unknown",
    "source": "CSV Upload",
    "date": None,
}

RESULT_KEYS = {"sentiment", "sentiment_confidence"}


class DashboardAPIError(RuntimeError):
    """Any failed API call. ``kind`` tells the UI what went wrong."""

    def __init__(self, message: str, kind: str = "error"):
        super().__init__(message)
        self.kind = kind  # "unreachable" | "timeout" | "http" | "invalid" | "error"


def _request(method: str, path: str, **kwargs: Any) -> Any:
    try:
        response = httpx.request(method, f"{API_BASE_URL}{path}", **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text if exc.response is not None else ""
        try:
            detail = exc.response.json().get("detail", detail)
        except (ValueError, AttributeError):
            pass
        raise DashboardAPIError(
            f"BrandParadigm API request failed ({exc.response.status_code}): {detail or exc}",
            kind="http",
        ) from exc
    except httpx.TimeoutException as exc:
        raise DashboardAPIError(
            f"The BrandParadigm API at {API_BASE_URL} did not respond in time. "
            "A free-tier backend can take about a minute to wake up; try again shortly.",
            kind="timeout",
        ) from exc
    except httpx.HTTPError as exc:
        # Connection refused, DNS failure, ... These carry no response object
        # (accessing exc.response raises), so report the transport error itself.
        raise DashboardAPIError(
            f"BrandParadigm API is unreachable at {API_BASE_URL}: {exc}",
            kind="unreachable",
        ) from exc
    except ValueError as exc:  # non-JSON body
        raise DashboardAPIError(
            f"BrandParadigm API returned an invalid response: {exc}", kind="invalid"
        ) from exc


def get_model_health(timeout: float | None = None) -> dict[str, Any]:
    health = _request("GET", "/health", timeout=timeout or HEALTH_TIMEOUT)
    models = health.get("models") if isinstance(health, dict) else None
    if not isinstance(models, list):
        raise DashboardAPIError(
            "The service at DASHBOARD_API_BASE_URL is not the BrandParadigm API "
            "(unexpected /health response).",
            kind="invalid",
        )
    return health


@dataclass(frozen=True)
class APIStatus:
    """What the dashboard can tell users about the backend."""

    state: str  # "ready" | "model_unavailable" | "unreachable" | "waking" | "invalid"
    message: str
    version: str | None = None


def check_api_status(timeout: float | None = None) -> APIStatus:
    try:
        health = get_model_health(timeout=timeout)
    except DashboardAPIError as exc:
        state = {"timeout": "waking", "invalid": "invalid"}.get(exc.kind, "unreachable")
        return APIStatus(state, str(exc))
    model = next((m for m in health["models"] if m.get("name") == "sentiment"), None)
    if model and model.get("loaded"):
        version = model.get("version") or "sentiment-baseline"
        return APIStatus("ready", f"Sentiment model online · {version}", version)
    error = (model or {}).get("error") or "The service responded, but the model is unavailable."
    return APIStatus("model_unavailable", f"API online, but the sentiment model is unavailable: {error}")


def _validate_result(result: Any) -> dict:
    if not isinstance(result, dict) or not RESULT_KEYS <= result.keys():
        raise DashboardAPIError(
            "BrandParadigm API returned an invalid analysis result.", kind="invalid"
        )
    return result


def analyze_review(text: str, brand="Unknown", product="Unknown", source="Manual"):
    result = _request(
        "POST", "/analyze",
        json={"text": text, "brand": brand, "product": product, "source": source},
        timeout=API_TIMEOUT,
    )
    return _validate_result(result)


def _json_value(value: Any, default: Any) -> Any:
    """Make a CSV cell JSON-safe: NaN/NaT/None -> default, everything else -> str."""
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):  # list-like cells
        pass
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value)


def analyze_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    if "text" not in frame:
        raise ValueError("The uploaded CSV must contain a 'text' column.")
    if frame.empty:
        raise ValueError("The uploaded CSV has no rows.")
    if len(frame) > MAX_CSV_ROWS:
        raise ValueError(
            f"The uploaded CSV has {len(frame):,} rows; the limit is {MAX_CSV_ROWS:,}. "
            "Split it into smaller files."
        )
    reviews = [
        {key: _json_value(row.get(key), default) for key, default in REVIEW_FIELDS.items()}
        for row in frame.to_dict("records")
    ]
    result = _request("POST", "/analyze_batch", json={"reviews": reviews}, timeout=API_TIMEOUT)
    rows = result.get("results") if isinstance(result, dict) else None
    if not isinstance(rows, list) or len(rows) != len(reviews):
        # Never show results that cannot be matched 1:1 to the uploaded rows.
        raise DashboardAPIError(
            "BrandParadigm API returned an invalid batch result.", kind="invalid"
        )
    for row in rows:
        _validate_result(row)
    return pd.DataFrame(rows)
