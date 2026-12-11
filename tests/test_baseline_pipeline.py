"""Baseline training pipeline: notebook 01-05 logic and the scripts.

These tests use a SMALL MADE-UP review file in the Trustpilot format, written
into a temporary folder. It exercises the code paths only; it is never saved
in the project and is not the research dataset.
"""

import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from bparadigm import baseline, preprocessing

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

POSITIVE = ["Fast delivery and great prices", "Excellent customer service, very helpful",
            "Love shopping here, always reliable", "Great experience, item arrived early",
            "Fantastic support team, thank you", "Easy returns and fast refund"]
NEGATIVE = ["Worst service ever, never again", "Package never arrived and no refund",
            "Terrible support, account locked", "Horrible experience, rude agents",
            "Driver lied about delivery, awful", "Poor quality and they ignore complaints"]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _raw_frame(copies: int = 12) -> pd.DataFrame:
    rows = []
    for i in range(copies):
        for j, text in enumerate(POSITIVE):
            rows.append({"Rating": f"Rated {5 if j % 2 else 4} out of 5 stars", "Review Text": f"{text} #{i}"})
        for j, text in enumerate(NEGATIVE):
            rows.append({"Rating": f"Rated {1 if j % 2 else 2} out of 5 stars", "Review Text": f"{text} #{i}"})
    rows += [
        {"Rating": "Rated 3 out of 5 stars", "Review Text": "It was ok I guess"},          # dropped: 3 stars
        {"Rating": "Rated 5 out of 5 stars", "Review Text": "   "},                         # dropped: empty
        {"Rating": "Rated 5 out of 5 stars", "Review Text": f"{POSITIVE[0]} #0"},           # dropped: duplicate
        {"Rating": None, "Review Text": "No rating given here"},                              # dropped: no label
        {"Rating": "Rated 1 out of 5 stars", "Review Text": "See https://x.co/a   bad\n\nservice"},
    ]
    frame = pd.DataFrame(rows)
    for col in ["Reviewer Name", "Profile Link", "Country", "Review Count", "Review Date",
                "Review Title", "Date of Experience"]:
        frame[col] = "x"
    return frame


def test_parse_stars():
    s = pd.Series(["Rated 1 out of 5 stars", "Rated 5 out of 5 stars", None, "garbage"])
    out = preprocessing.parse_stars(s)
    assert out.iloc[:2].tolist() == [1.0, 5.0]
    assert out.iloc[2:].isna().all()


def test_label_rule_matches_notebook_02():
    assert [preprocessing.stars_to_label(s) for s in (1, 2, 3, 4, 5, np.nan)] == [0, 0, None, 1, 1, None]


def test_cleaning_matches_notebook_01():
    clean = preprocessing.clean_amazon_reviews(_raw_frame(1))
    assert list(clean.columns) == ["text", "stars"]
    assert "" not in set(clean["text"])
    assert clean["text"].is_unique
    assert "See bad service" in set(clean["text"])  # URL removed, whitespace collapsed
    # The duplicate keeps the FIRST occurrence (its 4-star rating), as drop_duplicates does.
    assert clean.loc[clean["text"] == f"{POSITIVE[0]} #0", "stars"].tolist() == [4.0]


def test_training_text_is_cleaned_like_the_api():
    from bparadigm.sentiment import clean_text
    assert preprocessing.clean_text is clean_text


def test_split_is_stratified_reproducible_and_leak_free():
    clean = preprocessing.clean_amazon_reviews(_raw_frame())
    train_a, test_a = preprocessing.label_and_split(clean)
    train_b, test_b = preprocessing.label_and_split(clean)
    assert train_a.equals(train_b) and test_a.equals(test_b)  # random_state=42
    assert len(test_a) == pytest.approx(0.2 * (len(train_a) + len(test_a)), abs=1)
    assert set(train_a["label"]) == set(test_a["label"]) == {0, 1}
    assert preprocessing.leakage_count(train_a, test_a) == 0
    assert "It was ok I guess" not in set(train_a["text"]) | set(test_a["text"])


def test_read_raw_rejects_wrong_file(tmp_path):
    path = tmp_path / "wrong.csv"
    pd.DataFrame({"review": ["x"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Review Text"):
        preprocessing.read_amazon_raw(path)


def test_read_raw_skips_malformed_lines(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_text('Rating,Review Text\n"Rated 5 out of 5 stars",good\n"a","b","c","d"\n'
                    '"Rated 1 out of 5 stars",bad\n', encoding="utf-8")
    assert len(preprocessing.read_amazon_raw(path)) == 2


def test_pipeline_hyperparameters_match_notebook_03():
    params = baseline.build_pipeline().get_params()
    assert params["tfidf__ngram_range"] == (1, 2)
    assert params["tfidf__min_df"] == 2
    assert params["tfidf__max_df"] == 0.9
    assert params["tfidf__sublinear_tf"] is True
    assert params["clf__max_iter"] == 1000
    assert params["clf__class_weight"] == "balanced"


def test_tweeteval_preparation_matches_notebook_05():
    tweets = pd.DataFrame({"text": ["bad @user", "meh", "great https://t.co/x", "  "],
                           "label": [0, 1, 2, 2]})
    prepared = baseline.prepare_tweeteval(tweets)
    assert prepared["label"].tolist() == [0, 1]
    assert prepared["text"].tolist() == ["bad @user", "great"]


def test_compare_flags_differences():
    lines = baseline.compare({"accuracy": 0.9523, "n": 5}, {"accuracy": 0.9523, "n": 6})
    assert lines[0].startswith("  OK") and lines[1].startswith("  DIFF")


def test_scripts_end_to_end(tmp_path, capsys):
    raw = tmp_path / "Amazon_Reviews.csv"
    _raw_frame().to_csv(raw, index=False, encoding="utf-8")
    processed = tmp_path / "processed"
    model = tmp_path / "models" / "baseline" / "model.joblib"
    tweets = tmp_path / "sentiment_test.csv"
    pd.DataFrame({"text": ["love it great", "meh", "awful terrible", "fast and helpful"],
                  "label": [2, 1, 0, 2]}).to_csv(tweets, index=False)

    _load("prepare_dataset").main(["--input", str(raw), "--out-dir", str(processed)])
    for name in ("amazon_clean.csv", "train.csv", "test.csv"):
        assert (processed / name).exists()
    assert "test texts in train: 0" in capsys.readouterr().out

    _load("train_sentiment").main(["--train", str(processed / "train.csv"),
                                   "--test", str(processed / "test.csv"), "--model", str(model)])
    out = capsys.readouterr().out
    assert "saved and re-loaded" in out and "probe OK" in out
    metrics = json.loads((model.parent / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics) >= {"accuracy", "positive_f1", "macro_f1", "floor_accuracy", "confusion_matrix"}
    assert metrics["labels"] == ["Negative", "Positive"]

    _load("evaluate_baseline").main(["--model", str(model), "--tweets", str(tweets)])
    tw = json.loads((model.parent / "tweeteval_metrics.json").read_text(encoding="utf-8"))
    assert tw["n"] == 3 and tw["dataset"] == "tweeteval_sentiment_test_binary"

    # The saved artifact is exactly what the API's loader expects.
    pipe = joblib.load(model)
    assert pipe.predict_proba(["great service"]).shape == (1, 2)


def test_scripts_explain_missing_inputs(tmp_path):
    with pytest.raises(SystemExit, match="download_datasets"):
        _load("prepare_dataset").main(["--input", str(tmp_path / "nope.csv")])
    with pytest.raises(SystemExit, match="prepare_dataset"):
        _load("train_sentiment").main(["--train", str(tmp_path / "train.csv")])
    with pytest.raises(SystemExit, match="train_sentiment"):
        _load("evaluate_baseline").main(["--model", str(tmp_path / "model.joblib")])


def test_download_check_reports_missing(tmp_path):
    dl = _load("download_datasets")
    assert dl.check_amazon(tmp_path / "Amazon_Reviews.csv").startswith("MISSING")
    tweets = tmp_path / "t.csv"
    pd.DataFrame({"text": ["a"], "label": [0]}).to_csv(tweets, index=False)
    assert "expected" in dl.check_tweeteval(tweets)
