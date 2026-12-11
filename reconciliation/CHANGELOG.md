# Reconciliation and completion change log

Base: local `bparadigm` (GitHub `shreya-g01/bparadigm`, branch `production-deploy`,
commit `5cf6f45`, plus the local datasets and models).
Incoming: `brandparadigm-master_2.zip` (identical to GitHub `shreya-g01/brandparadigm` master).
Nothing was committed, pushed or deployed. No file was deleted.
Every research output (datasets, notebooks, model files, `topic_results.csv`,
`reddit_enriched.csv`, `recent_voice.csv`) is byte-identical to the original
(SHA-256 checked).

`modified_files.diff` in this folder shows every line changed in the 18
original files listed below.

## Modified original files (18)

| File | Change | Reason |
|---|---|---|
| `bparadigm/utils.py` | Was empty; now logging, seed, JSON/YAML helpers | Finish placeholder; ported from `brandparadigm/utils` + `logging` |
| `bparadigm/topic_model.py` | Was empty; now the BERTopic module | D4: notebook 08 as reusable code |
| `bparadigm/config/settings.py` | + `model_roberta_path`, `api_enable_topic_model`, `api_enable_topic_classifier` | Configuration for the new components |
| `api/fast.py` | + `/models`, `/insights/{name}`; optional topic/category in `/analyze`; `version_id` and optional models in `/health` | Connect API to pipeline outputs and registry |
| `dashboard/components/model_results.py` | Reads only `raw_data/processed/`; validates tables; adds topic-sentiment table | D7: it preferred `dashboard/data/` (where sample CSVs would go) |
| `dashboard/components/data.py` | Removed `sentiment_baseline_results.csv` from the dataset candidates | D7: a 50-post sample must never be shown as the research data |
| `dashboard/pages/5_Reports.py` | Shows "Latest model results" and "Model versions" at the end | `model_results.py` was not used by any page |
| `scripts/train_sentiment.py` | Records run metadata | D3 |
| `scripts/predict.py` | `--backend minilm|roberta|baseline` | Lets RoBERTa feed the Reddit pipeline |
| `tests/conftest.py` | + registry isolation fixture, tiny transformer loader | Tests never write to `models/`; offline transformer tests |
| `tests/test_api.py` | `/health` test accepts the new `version_id` field | Contract extended |
| `tests/test_scripts.py` | + backend tests for `predict.py` | New option |
| `Makefile` | + pipeline targets, `test_cov` | Convenience |
| `requirements_ml.txt` | + `pyyaml` | Config files |
| `requirements_dev.txt` | + `pytest-cov` | D5 (from `brandparadigm`) |
| `.gitignore` | + patterns from `brandparadigm`; keep `.devcontainer/*.json`, `configs/*.json` | D5 |
| `README.md`, `PROJECT_COMPLETION_GUIDE.md` | Updated for every new component | Documentation |

## New files

| Area | Files |
|---|---|
| RoBERTa (D1) | `bparadigm/roberta/` (8 modules), `configs/roberta_sentiment_config.yaml`, `scripts/train_roberta.py`, `scripts/evaluate_roberta.py`, `tests/test_roberta.py` |
| MiniLM retraining | `configs/minilm_sentiment_config.yaml`, `scripts/train_minilm.py` |
| Topic classifier (D2) | `bparadigm/topic_classifier.py`, `configs/topic_classifier_config.yaml`, `scripts/train_topic_classifier.py`, `scripts/export_for_labelling.py`, `docs/topic_classifier.md`, `tests/test_topic_classifier.py` |
| Run metadata (D3) | `bparadigm/run_metadata.py`, `scripts/register_model.py`, `dashboard/components/model_versions.py`, `tests/test_run_metadata.py`; generated: `models/baseline/run_metadata.json`, `models/sentiment/ft_model/run_metadata.json`, `models/registry.jsonl` |
| BERTopic (D4) | `configs/topic_model_config.yaml`, `configs/topic_names_notebook08.json`, `scripts/run_topic_discovery.py`, `tests/test_topic_model.py` |
| Insights | `bparadigm/analytics.py`, `scripts/build_insights.py`, `tests/test_analytics.py`; generated from `reddit_enriched.csv`: `raw_data/processed/brand_results.csv`, `topic_sentiment.csv`, `topic_brand_sentiment.csv` |
| API / dashboard tests | `tests/test_api_pipeline.py`, `tests/dashboard/test_model_results.py` |
| Config (D5) | `.devcontainer/devcontainer.json` (adapted), `.env.sample` (adapted) |
| Original design (D6) | `docs/original_design/` (5 docs, model card, 2 original configs, status README) |

## Incoming files not integrated

Duplicate or older dashboard files from the 23 July push; the three
sample-derived CSVs (`dashboard/data/brand_results.csv`,
`dashboard/data/topic_results.csv`, `sentiment_baseline_results.csv`);
empty package folders; `brandparadigm/datasets/reddit_dataset.py`
(duplicate of the tested `bparadigm/reddit_loader.py`); the Amazon Review
Polarity loader (dataset not used); conflicting `pyproject.toml`, `setup.py`,
`requirements.txt` (`numpy<2.0`), `Dockerfile`, `Makefile` (targets for
missing scripts); thin notebooks 01–04 (never run). The full per-file
reasoning is in the reconciliation report.

## Testing

* 206 automated tests pass (141 before), including real-data checks: notebook 09
  figures reproduced; baseline and MiniLM metrics; TweetEval loading.
* API started with uvicorn and every endpoint exercised against the real model and data.
* All 7 dashboard pages render without errors (also when opened directly).
* Pending full-model runs (need downloads you have not approved): RoBERTa
  training, BERTopic fit with `all-MiniLM-L6-v2`, DistilBERT training (also needs
  labelled data).
