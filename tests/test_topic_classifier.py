"""Business-category classifier (Model 3).

No real labelled data exists, so the training paths are exercised with a
small synthetic fixture defined here (test-only; never written to raw_data/
or models/). It checks validation, training, saving, selection and
inference wiring — not classifier quality.
"""

import importlib.util
import json
import random
from pathlib import Path

import pandas as pd
import pytest

from bparadigm import topic_classifier as tc

ROOT = Path(__file__).resolve().parents[1]
KEYWORDS = {
    "Product Quality": "build quality broke cheap sturdy",
    "Battery": "battery charge drains hours",
    "Customer Service": "support agent refund rude",
    "Delivery": "delivery shipping arrived late",
    "Pricing": "price expensive cost deal",
    "Features": "feature update software mode",
    "Design": "design colour sleek look",
}


def _fixture(per_class=24, seed=0):
    rng = random.Random(seed)
    rows = []
    for category, words in KEYWORDS.items():
        vocab = words.split()
        for i in range(per_class):
            rows.append({"text": " ".join(rng.choices(vocab, k=6)) + f" item{i}",
                         "category": category if i % 2 else category.lower()})
    return pd.DataFrame(rows)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_seven_categories():
    assert len(tc.BUSINESS_CATEGORIES) == 7


def test_validation_normalises_and_checks():
    df = tc.validate_labelled_frame(_fixture())
    assert set(df["category"]) == set(tc.BUSINESS_CATEGORIES)
    assert df["label"].between(0, 6).all()
    with pytest.raises(ValueError, match="Unknown categories"):
        tc.validate_labelled_frame(pd.DataFrame({"text": ["x"], "category": ["Shipping"]}))
    with pytest.raises(ValueError, match="too few"):
        tc.validate_labelled_frame(_fixture(per_class=5))
    with pytest.raises(ValueError, match="missing"):
        tc.validate_labelled_frame(pd.DataFrame({"text": ["x"]}))
    with pytest.raises(ValueError, match="empty"):
        tc.validate_labelled_frame(pd.DataFrame({"text": ["x"], "category": [""]}))


def test_missing_labels_explain_next_step(tmp_path):
    with pytest.raises(tc.LabelledDataUnavailable, match="export_for_labelling"):
        tc.load_labelled_data(tmp_path / "none.csv")
    with pytest.raises(SystemExit, match="labelled"):
        _load("train_topic_classifier").main(["--data", str(tmp_path / "none.csv")])


def test_no_classifier_means_unavailable(tmp_path):
    with pytest.raises(tc.TopicClassifierUnavailable):
        tc.CategoryClassifier.load(tmp_path / "s" / "model.joblib", tmp_path / "d")


def test_select_best():
    assert tc.select_best({"a": {"macro_f1": 0.5}, "b": {"macro_f1": 0.7}}) == "b"
    with pytest.raises(ValueError):
        tc.select_best({})


def test_train_sklearn_save_select_and_predict(tmp_path, isolated_model_registry):
    data = tmp_path / "labels.csv"
    _fixture().to_csv(data, index=False)
    out = tmp_path / "clf"
    selection = _load("train_topic_classifier").main(["--data", str(data), "--out-dir", str(out)])
    assert selection["selected"] == "sklearn"
    assert (out / "sklearn" / "model.joblib").exists()
    assert (out / "sklearn" / "run_metadata.json").exists()
    assert json.loads((out / "selection.json").read_text())["metric"] == "macro_f1"
    clf = tc.CategoryClassifier.load(out / "sklearn" / "model.joblib", out / "distilbert")
    preds = clf.predict(["battery drains hours charge", None])
    assert preds[0]["category"] in tc.BUSINESS_CATEGORIES
    assert 0 <= preds[0]["confidence"] <= 1 and len(preds) == 2


def test_train_distilbert_path_with_tiny_model(tmp_path, tiny_model_loader, isolated_model_registry):
    pytest.importorskip("datasets")
    import yaml

    data = tmp_path / "labels.csv"
    _fixture().to_csv(data, index=False)
    config = yaml.safe_load((ROOT / "configs" / "topic_classifier_config.yaml").read_text())
    config["model"]["max_seq_length"] = 16
    config["training"]["profiles"]["default"].update(num_train_epochs=1, logging_steps=1,
                                                     per_device_train_batch_size=16)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump(config), encoding="utf-8")
    out = tmp_path / "clf"
    selection = _load("train_topic_classifier").main(
        ["--data", str(data), "--out-dir", str(out), "--model", "both", "--config", str(cfg)],
        model_loader=tiny_model_loader)
    assert set(selection["candidates"]) == {"sklearn", "distilbert"}
    assert (out / "distilbert" / "config.json").exists()
    clf = tc.CategoryClassifier.load(out / "sklearn" / "model.joblib", out / "distilbert",
                                     prefer="distilbert")
    assert clf.kind == "distilbert"
    assert clf.predict(["battery"])[0]["category"] in tc.BUSINESS_CATEGORIES


def test_labelling_worksheet_never_fills_categories(tmp_path):
    module = _load("export_for_labelling")
    df = pd.DataFrame({"text": [f"post {i}" for i in range(10)],
                       "topic_label": ["A"] * 6 + [None] * 4, "brand": "Apple"})
    sheet = module.build_worksheet(df, per_topic=3)
    assert len(sheet) == 6
    assert (sheet["category"] == "").all()
    assert set(sheet["discovered_topic"]) == {"A", "(no topic)"}
    out = tmp_path / "sheet.csv"
    df.to_csv(tmp_path / "src.csv", index=False)
    module.main(["--source", str(tmp_path / "src.csv"), "--output", str(out)])
    with pytest.raises(SystemExit, match="already exists"):
        module.main(["--source", str(tmp_path / "src.csv"), "--output", str(out)])
