# Original design documents (brandparadigm repository, 14 July)

These files are copied unchanged from the `brandparadigm` repository, where
they were pushed by mistake. They describe the project as it was **planned**,
not as it was built. Kept for reference; do not follow their install or run
instructions — use the main `README.md` and `PROJECT_COMPLETION_GUIDE.md`.

| File | What it describes |
|---|---|
| `architecture.md` | Planned 3-model pipeline: RoBERTa sentiment, BERTopic, topic classifier |
| `dataset_guide.md` | Planned datasets, incl. Amazon Review Polarity (not used) |
| `developer_guide.md`, `installation.md` | Workflow for the `brandparadigm` package (not used) |
| `project_management.md` | Planned phases |
| `model_cards/roberta_sentiment.md` | RoBERTa model card (never filled: no run happened) |
| `sentiment_config.original.yaml`, `data_config.original.yaml` | Original configs |

## Plan versus what exists now

| Planned | Status in this repository |
|---|---|
| Training data: Amazon Review Polarity (millions of rows) | Not used. All sentiment models train on the Trustpilot "Amazon Reviews" export (`raw_data/Amazon_Reviews.csv` → `train.csv` / `test.csv`). |
| Model 1: fine-tuned RoBERTa | Code in `bparadigm/roberta/`, `scripts/train_roberta.py`; fixed for transformers 5 and tested with a tiny offline model. **Not trained** (needs the ~500 MB base model; hours on CPU). In practice the fine-tuned **MiniLM** (`models/sentiment/ft_model`) and the TF-IDF baseline fill this role. |
| Model 2: BERTopic | `bparadigm/topic_model.py`, `scripts/run_topic_discovery.py` (from notebook 08). Research results in `raw_data/processed/topic_results.csv`. Saved model pending a run (needs the ~90 MB embedding model). |
| Model 3: LogisticRegression vs DistilBERT → 7 business categories | Code in `bparadigm/topic_classifier.py`, `scripts/train_topic_classifier.py`. **Cannot be trained** until posts are labelled with the 7 categories (see `docs/topic_classifier.md`). |
| `brandparadigm.analytics` | `bparadigm/analytics.py`, `scripts/build_insights.py` (from notebook 09). |
| API / dashboard | `api/fast.py`, `dashboard/` (working). |
| Run metadata (`utils/metadata.py`) | Extended into `bparadigm/run_metadata.py` + `models/registry.jsonl`. |
