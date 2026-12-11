"""BERTopic topic discovery (notebook 08 as code).

BERTopic is fitted for real, but with a small scikit-learn embedder
(TF-IDF + SVD) instead of the 90 MB all-MiniLM-L6-v2 download. The documents
are synthetic test fixtures: they check wiring, persistence and the output
contracts, not topic quality.
"""

import importlib.util
import json
import random
from pathlib import Path

import pandas as pd
import pytest

from bparadigm import topic_model as tm

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
GROUPS = {
    "battery": "galaxy samsung battery charge charging drains hours life power",
    "camera": "iphone apple camera photo night lens video pictures",
    "support": "samsung apple support refund service repair warranty store",
}


def _docs(n=40, seed=0):
    rng = random.Random(seed)
    rows = []
    for name, words in GROUPS.items():
        vocab = words.split()
        for i in range(n):
            rows.append({"text": " ".join(rng.choices(vocab, k=12)) + f" post {name} {i}",
                         "subreddit": "test", "sentiment": rng.choice(["positive", "negative"])})
    return pd.DataFrame(rows)


@pytest.fixture
def embedder():
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline

    return make_pipeline(TfidfVectorizer(), TruncatedSVD(10, random_state=0))


@pytest.fixture
def small_config():
    return tm.TopicModelConfig(umap_n_neighbors=10, umap_n_components=3,
                               vectorizer_min_df=1, min_topic_size=10)


# --- corpus (no BERTopic needed) -------------------------------------------

def test_brand_flags_follow_notebook_patterns():
    df = tm.add_brand_flags(pd.DataFrame({"text": ["My iPhone and Galaxy", "pineapple ios",
                                                   "Note 9 review", None]}))
    assert df["mentions_apple"].tolist() == [True, True, False, False]
    assert df["mentions_samsung"].tolist() == [True, False, True, False]
    assert df["len"].tolist()[3] == 0


def test_build_corpus_filters_and_deduplicates():
    df = pd.DataFrame({"text": [
        "Samsung Galaxy battery lasts all day long now",     # kept
        "Samsung Galaxy battery lasts all day long now",     # exact duplicate
        "samsung galaxy battery, lasts ALL day long now!",   # near duplicate
        "short iphone",                                      # < 30 chars
        "A long post about the weather and nothing else at all",  # no brand
    ]})
    corpus = tm.build_corpus(df)
    assert corpus["text"].tolist() == ["Samsung Galaxy battery lasts all day long now"]


def test_build_corpus_requires_text_column():
    with pytest.raises(ValueError, match="text"):
        tm.build_corpus(pd.DataFrame({"body": ["x"]}))


def test_config_round_trip_and_unknown_keys():
    cfg = tm.TopicModelConfig.from_dict({"min_topic_size": 5, "vectorizer_ngram_range": [1, 3]})
    assert cfg.vectorizer_ngram_range == (1, 3)
    assert tm.TopicModelConfig.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(ValueError, match="Unknown"):
        tm.TopicModelConfig.from_dict({"min_topic_sz": 5})


def test_notebook_names_match_research_record():
    root = Path(__file__).resolve().parents[1]
    names = tm.load_topic_names(root / "configs" / "topic_names_notebook08.json")
    assert len(names) == 39
    kept = {n for n in names.values() if n}
    results = root / "raw_data" / "processed" / "topic_results.csv"
    if results.exists():
        assert set(pd.read_csv(results)["topic"]) == kept


def test_topic_names_validation(tmp_path):
    path = tmp_path / "names.json"
    path.write_text(json.dumps({"_note": "x", "0": "Battery", "1": None, "2": " "}), encoding="utf-8")
    assert tm.load_topic_names(path) == {0: "Battery", 1: None, 2: None}
    path.write_text(json.dumps({"zero": "x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="integer"):
        tm.load_topic_names(path)
    info = pd.DataFrame({"topic_id": [-1, 0, 1]})
    with pytest.raises(ValueError, match="does not have"):
        tm.validate_topic_names({5: "x"}, info)


def test_results_contract_drops_outliers_and_unnamed():
    info = pd.DataFrame({"topic_id": [-1, 0, 1, 2], "count": [9, 5, 4, 3],
                         "auto_name": ["-1_a", "0_b", "1_c", "2_d"], "top_words": "",
                         "example": ["o", "e0", "e1", "e2"]})
    out = tm.topic_results_frame(info, {0: "Battery", 1: None, 2: "Camera"})
    assert out.to_dict("list") == {"topic": ["Battery", "Camera"], "count": [5, 3],
                                   "example": ["e0", "e2"]}


def test_load_missing_model_is_clear(tmp_path):
    with pytest.raises(tm.TopicModelUnavailable, match="run_topic_discovery"):
        tm.load_topic_model(tmp_path)


# --- real BERTopic fit with an offline embedder -----------------------------

def test_fit_save_load_assign(tmp_path, embedder, small_config):
    pytest.importorskip("bertopic")
    docs = _docs()["text"].tolist()
    model, topics = tm.fit_topic_model(docs, small_config, embedding_model=embedder)
    assert len(topics) == len(docs)
    info = tm.topic_info_frame(model)
    assert {"topic_id", "count", "auto_name", "top_words", "example"} == set(info.columns)
    assert info["count"].sum() == len(docs)
    names = tm.default_topic_names(info)
    tm.save_topic_model(model, tmp_path / "tm", names=names, embedding_model_name=False)
    assert (tmp_path / "tm" / "topics.json").exists()
    assigner = tm.TopicAssigner.from_dir(tmp_path / "tm", embedding_model=embedder)
    result = assigner.assign(["samsung refund repair warranty service store", ""])
    assert len(result) == 2
    assert set(result[0]) == {"topic_id", "topic", "probability"}
    assert result[0]["topic"] in set(names.values()) | {None}


def test_script_run_writes_outputs_and_metadata(tmp_path, embedder, small_config,
                                                isolated_model_registry):
    pytest.importorskip("bertopic")
    spec = importlib.util.spec_from_file_location("rtd", SCRIPTS / "run_topic_discovery.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    src = tmp_path / "posts.csv"
    _docs().to_csv(src, index=False)
    out_dir, model_dir = tmp_path / "out", tmp_path / "model"
    summary = module.run(pd.read_csv(src), config=small_config, out_dir=out_dir,
                         model_dir=model_dir, embedding_model=embedder, input_path=src,
                         save_embedding_model_name=False)
    expected = len(tm.build_corpus(pd.read_csv(src)))
    assert summary["documents"] == expected > 100
    for name in ("reddit_brand.csv", "reddit_topics.csv", "topic_info.csv",
                 "topic_results.csv", "topic_names_template.json"):
        assert (out_dir / name).exists(), name
    topics = pd.read_csv(out_dir / "reddit_topics.csv")
    assert {"topic", "topic_name", "sentiment", "mentions_apple"} <= set(topics.columns)
    meta = json.loads((model_dir / "run_metadata.json").read_text())
    assert meta["model_name"] == "topic-bertopic"
    assert meta["metrics"]["documents"] == expected
    assert meta["datasets"][0]["rows_used"] == 120
    assert meta["datasets"][0]["corpus_documents"] == expected


def test_script_refuses_to_overwrite_research_record(tmp_path, small_config):
    spec = importlib.util.spec_from_file_location("rtd2", SCRIPTS / "run_topic_discovery.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(SystemExit, match="research record"):
        module.run(_docs(), config=small_config, out_dir=module.TOPIC_RESULTS.parent,
                   model_dir=tmp_path / "m")


def test_script_missing_input_exits_cleanly(tmp_path):
    spec = importlib.util.spec_from_file_location("rtd3", SCRIPTS / "run_topic_discovery.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(SystemExit, match="Input not found"):
        module.main(["--input", str(tmp_path / "none.csv")])
