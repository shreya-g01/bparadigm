"""Dependency files stay consistent with each other."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _pins(name):
    pins = {}
    for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s#]+)", line.strip())
        if m:
            pins[m.group(1).lower()] = m.group(2)
    return pins


def test_api_pins_match_main_requirements():
    # The pickled model must load with the same scikit-learn/numpy everywhere.
    main, api = _pins("requirements.txt"), _pins("requirements_api.txt")
    assert api, "requirements_api.txt should pin the model stack"
    assert {k: main.get(k) for k in api} == api


def test_model_stack_is_pinned():
    assert {"numpy", "scikit-learn", "joblib"} <= set(_pins("requirements.txt"))


def test_dashboard_requirements_do_not_install_the_ml_stack():
    text = (ROOT / "dashboard" / "requirements.txt").read_text(encoding="utf-8").lower()
    for heavy in ("torch", "transformers", "bertopic", "scikit-learn"):
        assert heavy not in text
