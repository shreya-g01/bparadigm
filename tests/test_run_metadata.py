"""Training-run metadata and the model registry (continuous-learning support)."""

import json
from datetime import timedelta

import pandas as pd
import pytest

import bparadigm.run_metadata as rm


def _meta(tmp_path, **overrides):
    model_dir = tmp_path / "model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "weights.bin").write_bytes(b"abc")
    data = tmp_path / "train.csv"
    pd.DataFrame({"text": ["a", "b"], "label": [0, 1]}).to_csv(data, index=False)
    start = rm.utc_now()
    kwargs = dict(model_name="demo", model_type="unit-test", model_dir=model_dir,
                  model_config={"layers": 1}, training_settings={"epochs": 2},
                  datasets=[rm.describe_dataset(data, "train", 2)],
                  started_at=start, finished_at=start + timedelta(seconds=3),
                  metrics={"accuracy": 0.5})
    kwargs.update(overrides)
    return kwargs


def test_metadata_has_every_required_section(tmp_path):
    meta = rm.build_run_metadata(**_meta(tmp_path))
    for key in ("version_id", "code_version", "library_versions", "environment", "model_config",
                "training_settings", "datasets", "timestamps", "metrics", "artifacts"):
        assert key in meta
    assert meta["timestamps"]["duration_seconds"] == 3.0
    assert meta["datasets"][0]["rows_used"] == 2
    assert len(meta["datasets"][0]["sha256"]) == 64
    assert meta["artifacts"][0]["path"].endswith("weights.bin")
    assert "pandas" in meta["library_versions"]
    assert meta["version_id"].startswith("demo-")
    json.dumps(meta)  # serialisable


def test_rejects_inverted_timestamps(tmp_path):
    kwargs = _meta(tmp_path)
    kwargs["finished_at"] = kwargs["started_at"] - timedelta(seconds=1)
    with pytest.raises(ValueError, match="earlier"):
        rm.build_run_metadata(**kwargs)


def test_code_version_outside_git(tmp_path):
    info = rm.get_code_version(cwd=tmp_path)
    assert info == {"in_git_repository": False, "commit": None, "branch": None,
                    "uncommitted_changes": None}


def test_record_writes_file_and_registry(tmp_path, isolated_model_registry):
    meta = rm.record_training_run(**_meta(tmp_path))
    assert (tmp_path / "model" / rm.METADATA_FILENAME).exists()
    runs = rm.list_registered_runs()
    assert [r["version_id"] for r in runs] == [meta["version_id"]]
    assert rm.latest_run("demo")["metrics"] == {"accuracy": 0.5}
    assert rm.load_run_metadata(tmp_path / "model")["version_id"] == meta["version_id"]


def test_single_file_model_metadata_goes_beside_file(tmp_path):
    model_file = tmp_path / "m" / "model.joblib"
    model_file.parent.mkdir()
    model_file.write_bytes(b"x")
    rm.record_training_run(**_meta(tmp_path, model_dir=model_file), registry_path=None)
    assert rm.load_run_metadata(model_file)["model_dir"].endswith("model.joblib")


def test_registry_skips_corrupt_lines(isolated_model_registry):
    isolated_model_registry.write_text('{"model_name": "a", "version_id": "1"}\nnot json\n\n',
                                       encoding="utf-8")
    assert [r["version_id"] for r in rm.list_registered_runs()] == ["1"]
    assert rm.list_registered_runs(model_name="b") == []


def test_missing_dataset_is_reported_not_hashed(tmp_path):
    info = rm.describe_dataset(tmp_path / "nope.csv", "train")
    assert info["exists"] is False and "sha256" not in info


def test_baseline_training_script_records_run(tmp_path, isolated_model_registry):
    import importlib.util
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    texts = ["great phone love it", "terrible service awful", "excellent battery",
             "worst phone ever", "love the screen", "awful support hate"] * 3
    labels = [1, 0, 1, 0, 1, 0] * 3
    pd.DataFrame({"text": texts, "label": labels}).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame({"text": texts[:6], "label": labels[:6]}).to_csv(tmp_path / "test.csv", index=False)
    spec = importlib.util.spec_from_file_location("ts", scripts / "train_sentiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = tmp_path / "out" / "model.joblib"
    module.main(["--train", str(tmp_path / "train.csv"), "--test", str(tmp_path / "test.csv"),
                 "--model", str(model)])
    meta = rm.load_run_metadata(model)
    assert meta["model_name"] == "sentiment-baseline"
    assert meta["provenance"] == "trained"
    assert meta["model_config"]["tfidf"]["min_df"] == 2
    assert {d["role"] for d in meta["datasets"]} == {"train", "evaluation"}
    assert rm.latest_run("sentiment-baseline")["version_id"] == meta["version_id"]
