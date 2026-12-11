"""RoBERTa sentiment module (from the brandparadigm package), tested offline.

A tiny randomly initialised RoBERTa replaces the 500 MB
cardiffnlp/twitter-roberta-base-sentiment checkpoint. These tests prove the
data loading, transformers-5 training arguments, Trainer orchestration,
artifact saving, metadata and inference work; they say nothing about the
quality of a real RoBERTa model (full training is pending, see the guide).
"""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("datasets")

from bparadigm.roberta import labels, text  # noqa: E402
from bparadigm.roberta.data import load_labelled_split, load_tweeteval_binary  # noqa: E402
from bparadigm.roberta.train import build_training_arguments, validate_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def config(tmp_path):
    from bparadigm.utils import read_yaml

    cfg = read_yaml(ROOT / "configs" / "roberta_sentiment_config.yaml")
    cfg["training"]["output_dir"] = str(tmp_path / "rob")
    cfg["model"]["max_seq_length"] = 16
    cfg["training"]["profiles"]["smoke_test"].update(
        train_sample_size=24, eval_sample_size=8, per_device_train_batch_size=4,
        per_device_eval_batch_size=4, logging_steps=1)
    return cfg


@pytest.fixture
def amazon_split(tmp_path):
    texts = ["great phone love it", "terrible service awful", "excellent amazing delivery",
             "bad refund hate", "good battery", "awful screen"] * 6
    df = pd.DataFrame({"text": texts, "label": [1, 0, 1, 0, 1, 0] * 6})
    df.to_csv(tmp_path / "train.csv", index=False)
    df.head(12).to_csv(tmp_path / "test.csv", index=False)
    return tmp_path / "train.csv", tmp_path / "test.csv"


def test_tweeteval_mapping_drops_neutral():
    df = pd.DataFrame({"text": ["a", "b", "c", "d"], "label": [0, 1, 2, "Positive"]})
    out = labels.tweeteval_to_binary(df)
    assert out["text"].tolist() == ["a", "c", "d"]
    assert out["label"].tolist() == [0, 1, 1]
    with pytest.raises(ValueError):
        labels.tweeteval_to_binary(pd.DataFrame({"text": ["x"], "label": [7]}))


def test_html_cleaning_only_adds_tag_stripping():
    assert text.clean_text_html("<b>Great</b>&amp; fast  http://x.co ") == "Great & fast"
    assert text.clean_text_html(None) == ""


def test_data_loading_and_stratified_sampling(amazon_split):
    df = load_labelled_split(amazon_split[0], sample_size=10, seed=1)
    assert len(df) == 10 and set(df["label"]) == {0, 1}
    assert len(load_labelled_split(amazon_split[0])) == 36


def test_data_rejects_non_binary(tmp_path):
    pd.DataFrame({"text": ["a"], "label": [2]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="binary"):
        load_labelled_split(tmp_path / "bad.csv")
    with pytest.raises(FileNotFoundError, match="prepare_dataset"):
        load_labelled_split(tmp_path / "missing.csv")


def test_real_tweeteval_file_loads_if_present():
    path = ROOT / "raw_data" / "tweeteval" / "sentiment_test.csv"
    if not path.exists():
        pytest.skip("TweetEval not downloaded")
    df = load_tweeteval_binary(path, sample_size=50)
    assert len(df) == 50 and set(df["label"]) <= {0, 1}


def test_training_arguments_work_on_transformers_5(config, tmp_path):
    params = validate_config(config, "smoke_test")
    args = build_training_arguments(config["training"], params, tmp_path)
    assert args.warmup_steps == pytest.approx(0.06)   # ratio, not a step count
    assert args.metric_for_best_model == "f1"
    assert args.save_total_limit == 2


def test_validate_config_errors(config):
    with pytest.raises(ValueError, match="Unknown profile"):
        validate_config(config, "nope")
    config["training"]["profiles"]["smoke_test"]["warmup_ratio"] = 1.5
    with pytest.raises(ValueError, match="warmup_ratio"):
        validate_config(config, "smoke_test")


def test_train_evaluate_predict_end_to_end(config, amazon_split, tiny_model_loader, tmp_path,
                                           isolated_model_registry, monkeypatch):
    train_script = _load("train_roberta")
    cfg_path = tmp_path / "cfg.yaml"
    import yaml

    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    out = tmp_path / "rob"
    result = train_script.main(["--config", str(cfg_path), "--train", str(amazon_split[0]),
                                "--test", str(amazon_split[1]), "--output-dir", str(out)],
                               model_loader=tiny_model_loader)
    for name in ("config.json", "metrics.json", "evaluation_report.json",
                 "training_history.json", "run_metadata.json"):
        assert (out / name).exists(), name
    report = json.loads((out / "evaluation_report.json").read_text())
    assert report["labels"] == ["Negative", "Positive"] and report["n"] == 8
    meta = json.loads((out / "run_metadata.json").read_text())
    assert meta["model_name"] == "sentiment-roberta"
    assert meta["training_settings"]["profile"] == "smoke_test"
    assert meta["datasets"][0]["rows_used"] == 24
    assert "smoke test" in meta["notes"]
    assert result["metadata"]["version_id"] == meta["version_id"]

    evaluation = _load("evaluate_roberta").main(
        ["--config", str(cfg_path), "--model-dir", str(out), "--data", str(amazon_split[1])])
    assert evaluation["n"] == 12 and (out / "eval_amazon_test.json").exists()

    from bparadigm.roberta.predict import SentimentPredictor

    predictions = SentimentPredictor.from_pretrained_dir(out, batch_size=1).predict_batch(
        ["<p>great phone</p>", "awful"])
    assert [p["label"] in ("Negative", "Positive") for p in predictions] == [True, True]
    assert abs(sum(predictions[0]["scores"].values()) - 1) < 1e-3


def test_evaluate_without_model_exits_cleanly(tmp_path):
    with pytest.raises(SystemExit, match="train_roberta"):
        _load("evaluate_roberta").main(["--model-dir", str(tmp_path / "none")])


def test_warmup_steps_and_no_early_stopping_supported(config, tmp_path):
    profile = config["training"]["profiles"]["smoke_test"]
    profile.pop("warmup_ratio")
    profile["warmup_steps"] = 100
    profile.pop("early_stopping_patience")
    params = validate_config(config, "smoke_test")
    assert build_training_arguments(config["training"], params, tmp_path).warmup_steps == 100
    profile["warmup_ratio"] = 0.1
    with pytest.raises(ValueError, match="exactly one"):
        validate_config(config, "smoke_test")


def test_minilm_retraining_script(amazon_split, tiny_model_loader, tmp_path,
                                  isolated_model_registry):
    script = _load("train_minilm")
    with pytest.raises(SystemExit, match="verified model"):
        script.main(["--output-dir", str(script.VERIFIED_MODEL), "--train", str(amazon_split[0]),
                     "--test", str(amazon_split[1])])
    import yaml

    cfg = yaml.safe_load((ROOT / "configs" / "minilm_sentiment_config.yaml").read_text())
    cfg["model"]["max_seq_length"] = 16
    cfg["training"]["profiles"]["smoke_test"].update(train_sample_size=20, eval_sample_size=6)
    cfg_path = tmp_path / "m.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = tmp_path / "retrained" / "ft_model"
    result = script.main(["--profile", "smoke_test", "--config", str(cfg_path),
                          "--train", str(amazon_split[0]), "--test", str(amazon_split[1]),
                          "--output-dir", str(out)], model_loader=tiny_model_loader)
    assert (out / "config.json").exists()
    assert result["metadata"]["model_name"] == "sentiment-minilm"
    assert result["metadata"]["training_settings"]["warmup_steps"] == 0
