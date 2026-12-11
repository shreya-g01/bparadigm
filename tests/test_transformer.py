import importlib
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")


def test_import_does_not_load_model():
    sys.modules.pop("bparadigm.sentiment_transformer", None)
    mod = importlib.import_module("bparadigm.sentiment_transformer")
    assert mod._model is None
    assert mod.SENTIMENT_MODEL_PATH.is_absolute()
    assert mod.SENTIMENT_MODEL_PATH.name == "ft_model"


def test_missing_checkpoint_raises(transformer_module, tmp_path, monkeypatch):
    monkeypatch.setattr(transformer_module, "SENTIMENT_MODEL_PATH", tmp_path / "nope")
    with pytest.raises(FileNotFoundError, match="fine-tuned"):
        transformer_module.predict_sentiment("hello")


def test_single_and_batch_predictions(transformer_module):
    single = transformer_module.predict_sentiment("great phone love it")
    assert single["label"] in {"positive", "negative"}
    assert 0.5 <= single["confidence"] <= 1.0

    texts = ["great phone", None, "", float("nan"), "awful battery hate it"]
    batch = transformer_module.predict_sentiments(texts, batch_size=2)
    assert len(batch) == len(texts)
    assert batch[0] == transformer_module.predict_sentiment("great phone")


def test_batching_does_not_change_results(transformer_module):
    texts = ["great phone love it", "terrible service awful", "broken screen", "love it"]
    by_one = transformer_module.predict_sentiments(texts, batch_size=1)
    by_all = transformer_module.predict_sentiments(texts, batch_size=4)
    assert [r["label"] for r in by_one] == [r["label"] for r in by_all]
    for a, b in zip(by_one, by_all, strict=True):
        assert a["confidence"] == pytest.approx(b["confidence"], abs=1e-3)


def test_empty_input_and_bad_batch_size(transformer_module):
    assert transformer_module.predict_sentiments([]) == []
    with pytest.raises(ValueError):
        transformer_module.predict_sentiments(["x"], batch_size=0)


def test_rejects_non_binary_checkpoint(tmp_path, monkeypatch):
    import transformers

    import bparadigm.sentiment_transformer as mod

    config = transformers.RobertaConfig(vocab_size=20, hidden_size=8, num_hidden_layers=1,
                                        num_attention_heads=2, intermediate_size=16,
                                        max_position_embeddings=20, num_labels=3)
    path = tmp_path / "three"
    transformers.RobertaForSequenceClassification(config).save_pretrained(path)
    monkeypatch.setattr(mod, "_model", None)
    monkeypatch.setattr(mod, "AutoTokenizer", type("T", (), {"from_pretrained": staticmethod(lambda p: object())}))
    with pytest.raises(ValueError, match="2-label"):
        mod.load_model(path)
