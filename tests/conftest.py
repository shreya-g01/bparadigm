"""Shared fixtures.

The real model artifacts (models/baseline/model.joblib, models/sentiment/ft_model)
are not in the repository, so tests build small stand-ins with the SAME
architecture as the project code expects:

* baseline: TF-IDF + LogisticRegression pipeline (as in notebook 03),
  fitted on a handful of sentences.
* transformer: a tiny randomly initialised 2-label RoBERTa with a
  word-level tokenizer, saved with save_pretrained().

They verify wiring, shapes, label mapping and error handling, NOT model quality.
"""

from __future__ import annotations

import httpx
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import bparadigm.sentiment as sentiment

TRAIN_TEXTS = [
    "great phone love it",
    "excellent battery amazing camera",
    "fantastic fast delivery happy",
    "love the display brilliant",
    "terrible service awful",
    "worst phone ever broken",
    "awful battery hate it",
    "broken screen terrible support",
]
TRAIN_LABELS = [1, 1, 1, 1, 0, 0, 0, 0]


@pytest.fixture(autouse=True)
def isolated_model_registry(tmp_path, monkeypatch):
    """Training code called by tests must never append to models/registry.jsonl."""
    import bparadigm.run_metadata as run_metadata

    registry = tmp_path / "registry.jsonl"
    monkeypatch.setattr(run_metadata, "REGISTRY_PATH", registry)
    return registry


@pytest.fixture
def baseline_pipeline():
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pipe.fit(TRAIN_TEXTS, TRAIN_LABELS)
    return pipe


@pytest.fixture
def baseline_model(baseline_pipeline, monkeypatch):
    """Install the stand-in pipeline as the cached baseline model."""
    monkeypatch.setattr(sentiment, "_model", baseline_pipeline)
    yield baseline_pipeline


@pytest.fixture
def no_baseline_model(monkeypatch, tmp_path):
    """Simulate a fresh clone: no cached model and no file on disk."""
    monkeypatch.setattr(sentiment, "_model", None)
    missing = tmp_path / "missing" / "model.joblib"
    monkeypatch.setattr(sentiment, "MODEL_PATH", missing)
    # load_model's default argument was bound at import time; patch it too.
    monkeypatch.setattr(sentiment.load_model, "__defaults__", (missing,))
    yield missing


@pytest.fixture(scope="session")
def tiny_transformer_dir(tmp_path_factory):
    """Save a tiny 2-label RoBERTa checkpoint + tokenizer; skip without torch."""
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    for word in " ".join(TRAIN_TEXTS).split():
        vocab.setdefault(word, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    # Like real RoBERTa tokenizers: wrap every input in <s> ... </s>.
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 1), ("</s>", 2)],
    )
    fast = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>",
        model_max_length=64,
    )
    config = transformers.RobertaConfig(
        vocab_size=len(vocab) + 8, hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32, max_position_embeddings=80,
        num_labels=2, pad_token_id=0,
    )
    model = transformers.RobertaForSequenceClassification(config)
    out = tmp_path_factory.mktemp("sentiment") / "ft_model"
    model.save_pretrained(out)
    fast.save_pretrained(out)
    return out


@pytest.fixture
def transformer_module(tiny_transformer_dir, monkeypatch):
    import bparadigm.sentiment_transformer as st_mod

    monkeypatch.setattr(st_mod, "SENTIMENT_MODEL_PATH", tiny_transformer_dir)
    monkeypatch.setattr(st_mod, "_model", None)
    monkeypatch.setattr(st_mod, "_tokenizer", None)
    yield st_mod


@pytest.fixture
def route_api_client_to_app(monkeypatch):
    """Send dashboard api_client calls to the real FastAPI app, in-process.

    Starlette's TestClient may return responses from a vendored httpx copy, so
    each response is rebuilt as a real ``httpx.Response``: the client's
    production error handling (httpx.HTTPStatusError) is what gets exercised.
    Returns the list of JSON payloads sent.
    """
    from fastapi.testclient import TestClient

    from api.fast import app
    from dashboard.components import api_client

    test_client = TestClient(app)
    sent = []

    def fake_request(method, url, **kwargs):
        kwargs.pop("timeout", None)
        sent.append(kwargs.get("json"))
        r = test_client.request(method, url.removeprefix(api_client.API_BASE_URL), **kwargs)
        return httpx.Response(r.status_code, content=r.content, headers=dict(r.headers),
                              request=httpx.Request(method, url))

    monkeypatch.setattr(api_client.httpx, "request", fake_request)
    return sent


def _tiny_tokenizer(words):
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    for word in words:
        vocab.setdefault(word, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 1), ("</s>", 2)],
    )
    fast = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", bos_token="<s>", eos_token="</s>",
        unk_token="<unk>", model_max_length=64,
    )
    return fast, len(vocab)


@pytest.fixture
def tiny_model_loader():
    """model_loader(base_model, id2label) -> fresh tiny RoBERTa + word-level tokenizer.

    Replaces the Hugging Face download in training code: no network, no
    large files. Verifies wiring only, not model quality.
    """
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    words = ("great phone love good excellent amazing terrible awful bad hate refund "
             "delivery battery camera price design support service screen").split()

    def loader(_base_model, id2label):
        tokenizer, vocab_size = _tiny_tokenizer(words)
        config = transformers.RobertaConfig(
            vocab_size=vocab_size + 4, hidden_size=16, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=32, max_position_embeddings=140,
            num_labels=len(id2label), pad_token_id=0,
            id2label={int(k): v for k, v in id2label.items()},
            label2id={v: int(k) for k, v in id2label.items()},
        )
        return transformers.RobertaForSequenceClassification(config), tokenizer

    return loader
