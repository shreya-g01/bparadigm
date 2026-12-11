import pytest

import bparadigm.sentiment as sentiment


def test_clean_text_handles_non_strings_and_urls():
    assert sentiment.clean_text(None) == ""
    assert sentiment.clean_text(float("nan")) == ""
    assert sentiment.clean_text("  hi\n\tthere  ") == "hi there"
    assert sentiment.clean_text("see https://x.com/a now") == "see now"
    # NFKC normalisation (full-width letters -> ASCII)
    assert sentiment.clean_text("ｇｒｅａｔ") == "great"


def test_predict_returns_contract(baseline_model):
    result = sentiment.predict("great phone love it")
    assert set(result) == {"label", "label_id", "confidence"}
    assert result["label"] in {"Positive", "Negative"}
    assert result["label"] == sentiment._LABELS[result["label_id"]]
    assert 0.5 <= result["confidence"] <= 1.0


def test_predict_direction_on_training_vocabulary(baseline_model):
    assert sentiment.predict("great phone love it")["label"] == "Positive"
    assert sentiment.predict("terrible service awful")["label"] == "Negative"


def test_predict_batch_matches_single_predictions(baseline_model):
    texts = ["great phone love it", "terrible service awful", "", None]
    batch = sentiment.predict_batch(texts)
    assert len(batch) == len(texts)
    for text, row in zip(texts, batch, strict=True):
        assert row == sentiment.predict(text)


def test_predict_batch_with_scores_probabilities_sum_to_one(baseline_model):
    rows = sentiment.predict_batch_with_scores(["great phone", "awful battery"])
    for row in rows:
        assert set(row["scores"]) == {"Negative", "Positive"}
        assert sum(row["scores"].values()) == pytest.approx(1.0, abs=1e-3)
        assert row["scores"][row["label"]] == row["confidence"]


def test_empty_batch_returns_empty_list(baseline_model):
    assert sentiment.predict_batch([]) == []
    assert sentiment.predict_batch_with_scores([]) == []


def test_missing_model_raises_actionable_error(no_baseline_model):
    with pytest.raises(FileNotFoundError, match="model"):
        sentiment.predict("hello")


def test_model_path_is_absolute_and_inside_repo():
    assert sentiment.MODEL_PATH.is_absolute()
    assert sentiment.MODEL_PATH.parts[-3:] == ("models", "baseline", "model.joblib")
