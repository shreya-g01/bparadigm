"""Run every Streamlit page with streamlit.testing.v1.AppTest."""

import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from dashboard.components import api_client
from dashboard.components import data as data_mod
from dashboard.components.data import DashboardData, _normalise

ROOT = Path(__file__).resolve().parents[2]
DASHBOARD = ROOT / "dashboard"
PAGES = [DASHBOARD / "Home.py", *sorted((DASHBOARD / "pages").glob("*.py"))]


def _run(path: Path) -> AppTest:
    st.cache_data.clear()
    at = AppTest.from_file(str(path), default_timeout=60)
    at.run()
    return at


def _errors(at: AppTest) -> list[str]:
    return [e.value for e in at.exception]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_page_runs_with_shipped_data(page):
    assert _errors(_run(page)) == []


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_page_runs_when_opened_directly(page, tmp_path):
    """Fresh interpreter, cwd outside the repo, only the page's own directory on
    sys.path -- what Streamlit does for a direct page URL or a refresh."""
    code = textwrap.dedent(f"""
        import sys
        sys.path = [p for p in sys.path if p not in ("", {str(ROOT)!r})]
        sys.path.insert(0, {str(page.parent)!r})
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file({str(page)!r}, default_timeout=60)
        at.run()
        errs = [e.value for e in at.exception]
        print(errs)
        sys.exit(1 if errs else 0)
    """)
    proc = subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path,
                          capture_output=True, text=True, encoding="utf-8", timeout=180)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]


def _install_frame(monkeypatch, frame: pd.DataFrame):
    data = DashboardData(_normalise(frame), "analysis output", "test.csv")
    monkeypatch.setattr(data_mod, "load_dashboard_data", lambda: data)
    import dashboard.components.page_shell as shell
    monkeypatch.setattr(shell, "load_dashboard_data", lambda: data)


def _small_frame(n_topics: int) -> pd.DataFrame:
    rows = []
    for i in range(max(n_topics, 1) * 2 if n_topics else 0):
        rows.append({"text": f"post {i}", "brand": "Apple" if i % 2 else "Samsung",
                     "sentiment": "positive" if i % 3 else "negative", "confidence": 0.9,
                     "topic_label": f"Topic name {i % n_topics}", "topic": i % n_topics,
                     "created_utc": 1554077368 + i * 86400})
    return pd.DataFrame(rows, columns=["text", "brand", "sentiment", "confidence",
                                       "topic_label", "topic", "created_utc"])


@pytest.mark.parametrize("n_topics", [3, 5])
def test_topics_page_with_few_topics(monkeypatch, n_topics):
    _install_frame(monkeypatch, _small_frame(n_topics))
    at = _run(DASHBOARD / "pages" / "2_Topics.py")
    assert _errors(at) == []
    assert len(at.slider) == 0  # slider would need min < max


def test_pages_with_empty_dataset(monkeypatch):
    _install_frame(monkeypatch, _small_frame(0))
    for page in PAGES:
        if page.name == "Live_Analysis.py":
            continue
        assert _errors(_run(page)) == [], page.name


def test_home_filters(monkeypatch):
    at = _run(DASHBOARD / "Home.py")
    brand_filter = at.sidebar.multiselect[0]
    brand_filter.set_value(["Apple"]).run()
    assert _errors(at) == []
    reviews = int(at.metric[0].value.replace(",", ""))
    expected = (pd.read_csv(ROOT / "raw_data/processed/reddit_enriched.csv")["brand"] == "Apple").sum()
    assert reviews == expected


def test_compare_and_trends_with_no_brand_selected():
    for name in ("1_Compare.py", "3_Trends.py"):
        at = _run(DASHBOARD / "pages" / name)
        at.multiselect[0].set_value([]).run()
        assert _errors(at) == [], name
        assert any("Select at least one brand" in i.value for i in at.info)


def test_alerts_threshold_slider():
    at = _run(DASHBOARD / "pages" / "4_Alerts.py")
    at.slider[0].set_value(100).run()
    assert _errors(at) == []


@pytest.fixture
def api_in_process(route_api_client_to_app, baseline_model):
    return route_api_client_to_app


def test_live_analysis_form_against_api(api_in_process):
    at = _run(DASHBOARD / "pages" / "Live_Analysis.py")
    at.button[0].click().run()  # "Check model connection"
    assert any("online" in s.value for s in at.success)
    at.text_area[0].input("great phone love it")
    at.button[1].click().run()  # form submit
    assert _errors(at) == []
    assert at.metric[0].value == "Positive"
    assert len(at.dataframe) == 1  # per-class probability table


def test_live_analysis_reports_unreachable_api(monkeypatch):
    import httpx

    def refuse(method, url, **kwargs):
        raise httpx.ConnectError("refused", request=httpx.Request(method, url))

    monkeypatch.setattr(api_client.httpx, "request", refuse)
    at = _run(DASHBOARD / "pages" / "Live_Analysis.py")
    at.button[0].click().run()
    assert _errors(at) == []
    assert any("Could not reach" in w.value for w in at.warning)


# --- Deployment behaviour --------------------------------------------------

def _status(state, message="msg", version=None):
    return api_client.APIStatus(state, message, version)


@pytest.mark.parametrize(
    ("state", "element", "text"),
    [
        ("ready", "success", "online"),
        ("model_unavailable", "warning", "unavailable"),
        ("waking", "info", "wake"),
        ("invalid", "error", "not the BrandParadigm API"),
        ("unreachable", "warning", "Could not reach"),
    ],
)
def test_live_connection_states(monkeypatch, state, element, text):
    messages = {
        "ready": "Sentiment model online · sentiment-baseline",
        "model_unavailable": "API online, but the sentiment model is unavailable: x",
        "waking": "did not respond in time; it can take a minute to wake up",
        "invalid": "The service is not the BrandParadigm API",
        "unreachable": "refused",
    }
    monkeypatch.setattr(api_client, "check_api_status", lambda timeout=None: _status(state, messages[state]))
    at = _run(DASHBOARD / "pages" / "Live_Analysis.py")
    at.button[0].click().run()
    assert _errors(at) == []
    assert any(text in e.value for e in getattr(at, element)), state


@pytest.mark.parametrize(
    ("state", "label"),
    [("ready", "ready (API)"), ("model_unavailable", "artifact pending on API"),
     ("waking", "API waking up"), ("unreachable", "API unreachable")],
)
def test_home_sidebar_model_status_comes_from_api(monkeypatch, state, label):
    monkeypatch.setattr(api_client, "check_api_status", lambda timeout=None: _status(state))
    at = _run(DASHBOARD / "Home.py")
    assert _errors(at) == []
    captions = [c.value for c in at.sidebar.caption]
    assert any(f"Sentiment model · {label}" in c for c in captions), captions


def test_secondary_pages_flag_demo_data(monkeypatch, tmp_path):
    monkeypatch.setattr(data_mod, "PROJECT_ROOT", tmp_path)  # no research CSV
    for name in ("1_Compare.py", "2_Topics.py", "3_Trends.py", "4_Alerts.py", "5_Reports.py"):
        at = _run(DASHBOARD / "pages" / name)
        assert _errors(at) == [], name
        assert any("Demo dataset active" in w.value for w in at.warning), name


def test_secondary_pages_have_no_demo_banner_with_research_data():
    at = _run(DASHBOARD / "pages" / "1_Compare.py")
    assert not any("Demo dataset" in w.value for w in at.warning)
