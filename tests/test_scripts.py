import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from bparadigm import paths

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # must not run the pipeline on import
    return module


@pytest.fixture
def raw_frame():
    return pd.DataFrame({
        "title": ["Battery  life\non S10", "Battery  life\non S10", None, "short", "Removed", "iPad"],
        "selftext": ["Lasts all day", "Lasts all day", "Only body text here", None, "[removed]", "[deleted]"],
        "subreddit": ["samsung", "samsung", "apple", "apple", "apple", "apple"],
        "score": [5, 5, 1, 1, 1, 1],
        "created_utc": [1554077368] * 6,
    })


def test_preprocess_cleans_and_filters(raw_frame):
    pre = _load("run_preprocessing")
    out = pre.preprocess(raw_frame)
    assert list(out.columns) == pre.OUTPUT_COLUMNS
    assert out["text"].tolist() == ["Battery life on S10 Lasts all day", "Only body text here"]
    assert out.index.tolist() == [0, 1]
    assert not out.isna().any().any()


def test_preprocess_reports_missing_columns():
    pre = _load("run_preprocessing")
    with pytest.raises(ValueError, match="selftext"):
        pre.preprocess(pd.DataFrame({"title": ["x"]}))


def test_preprocess_main_writes_output(raw_frame, tmp_path):
    pre = _load("run_preprocessing")
    src, dst = tmp_path / "in.csv", tmp_path / "out" / "clean.csv"
    raw_frame.to_csv(src, index=False)
    pre.main(["--input", str(src), "--output", str(dst)])
    assert len(pd.read_csv(dst)) == 2


def test_preprocess_main_missing_input_exits_cleanly(tmp_path):
    pre = _load("run_preprocessing")
    with pytest.raises(SystemExit, match="not found"):
        pre.main(["--input", str(tmp_path / "missing.csv")])


def test_pipeline_paths_are_chained():
    pre, pred = _load("run_preprocessing"), _load("predict")
    assert pre.OUTPUT_FILE == pred.INPUT_FILE == paths.REDDIT_CLEAN
    # notebook 08 reads paths.REDDIT_RAW
    assert pred.OUTPUT_FILE == paths.REDDIT_RAW


def test_predict_adds_aligned_columns(transformer_module, tmp_path):
    pred = _load("predict")
    df = pd.DataFrame({"text": ["great phone", None, "awful battery"], "id": [10, 11, 12]})
    out = pred.add_predictions(df, batch_size=2)
    assert out["id"].tolist() == [10, 11, 12]
    assert out["sentiment"].isin(["positive", "negative"]).all()
    assert out["confidence"].between(0.5, 1).all()

    src, dst = tmp_path / "clean.csv", tmp_path / "sent.csv"
    df.to_csv(src, index=False)
    pred.main(["--input", str(src), "--output", str(dst), "--batch-size", "2"])
    assert len(pd.read_csv(dst)) == 3


def test_predict_baseline_backend(baseline_model):
    pred = _load("predict")
    out = pred.add_predictions(pd.DataFrame({"text": ["great phone love it", "awful battery hate it"]}),
                               batch_size=1, backend="baseline")
    assert out["sentiment"].tolist() == ["positive", "negative"]


def test_predict_roberta_backend_without_model_exits(tmp_path, monkeypatch):
    from bparadigm.config.settings import get_settings

    pytest.importorskip("transformers")
    monkeypatch.setattr(get_settings(), "model_roberta_path", str(tmp_path / "none"))
    with pytest.raises(SystemExit, match="train_roberta"):
        _load("predict").add_predictions(pd.DataFrame({"text": ["x"]}), backend="roberta")
