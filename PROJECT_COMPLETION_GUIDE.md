# BrandParadigm — Project Completion Guide

This guide explains what is in the project, how each stage of the pipeline
works, which parts still need your action, and exactly how to run everything
on Windows. It is written for someone who has not generated ML models before.

---

## 0. Status at a glance

The intended pipeline is **Data collection → Text cleaning → Sentiment
(RoBERTa) → Topic discovery (BERTopic) → Insights dashboard**, plus
continuous learning. Every stage now has working code in this folder.

| Stage | Code | State |
|---|---|---|
| 1. Data collection | `scripts/download_datasets.py`, `bparadigm/reddit_loader.py`, notebook 07 | Working. Amazon + TweetEval present; Reddit archive optional (5.6 GB) |
| 2. Text cleaning | `bparadigm/sentiment.py` (`clean_text`), `bparadigm/preprocessing.py`, `scripts/run_preprocessing.py` | Working |
| 3a. Sentiment: baseline | `bparadigm/baseline.py`, `scripts/train_sentiment.py` | Trained, verified, served by the API |
| 3b. Sentiment: MiniLM | `bparadigm/sentiment_transformer.py`, `scripts/train_minilm.py`, `scripts/evaluate_transformer.py` | Trained (your checkpoint), verified |
| 3c. Sentiment: **RoBERTa** | `bparadigm/roberta/`, `scripts/train_roberta.py`, `scripts/evaluate_roberta.py` | **Code complete and tested with a tiny offline model. Real training pending** (section 5) |
| 4. Topic discovery: **BERTopic** | `bparadigm/topic_model.py`, `scripts/run_topic_discovery.py` | **Code complete and tested offline. Research results present; saved model pending** (section 6) |
| 4b. Business categories (LR vs **DistilBERT**) | `bparadigm/topic_classifier.py`, `scripts/train_topic_classifier.py` | **Code complete and tested. Blocked on labelled data** (section 8) |
| 5. Insights | `bparadigm/analytics.py`, `scripts/build_insights.py` | Working; outputs generated from your data, identical to notebook 09 |
| API + dashboard | `api/fast.py`, `dashboard/` | Working, connected to the pipeline outputs and the model registry |
| Continuous learning | `bparadigm/run_metadata.py`, `models/registry.jsonl` | Run metadata recorded for every training run; baseline + MiniLM registered. No automatic retraining (by design) |

### Still requires your action

| # | What | Why it is not done | Time / size |
|---|---|---|---|
| 1 | Set up Python on your laptop (section 13) | — | 10 min |
| 2 | Train RoBERTa (section 5) | Needs your approval to download the 500 MB base model and hours of CPU (or a GPU) | smoke test ~10 min; full run several hours |
| 3 | Fit and save the BERTopic model (section 6) | Needs your approval to download the 90 MB embedding model | ~5 min |
| 4 | Label posts with the 7 business categories (section 8) | Labels must come from people; none exist | 2–4 hours of labelling |
| 5 | Decide the open questions in section 19 | Research choices | — |

## 1. What each folder contains

| Path | What it is |
|---|---|
| `bparadigm/` | The project's Python library (table below). |
| `api/fast.py` | The FastAPI backend: baseline sentiment, pipeline result tables, model registry, optional topics/categories. |
| `dashboard/` | The Streamlit app. `Home.py` is the start page; `pages/` holds Compare, Topics, Trends, Alerts, Reports and Live Analysis; `components/` holds shared code. |
| `scripts/` | Command-line versions of every pipeline step (section 12). |
| `configs/` | Settings files (YAML) for RoBERTa, MiniLM retraining, BERTopic and the topic classifier; the curated topic names from notebook 08. |
| `notebooks/` | The research notebooks, numbered in the order they were run. |
| `raw_data/` | Datasets. `raw_data/processed/` holds cleaned/derived files and the result tables. |
| `models/` | Trained models, each with `run_metadata.json`, plus `registry.jsonl`. |
| `docs/` | `topic_classifier.md` (labelling guide) and `original_design/` (the plans from the `brandparadigm` repository, with a status table). |
| `tests/` | Automated tests (`python -m pytest`). |
| `.devcontainer/`, `.env.sample` | Optional Codespaces setup; settings template. |
| `requirements*.txt` | Package lists (section 13). |

**Library modules (`bparadigm/`)**

| Module | Pipeline stage | What it does |
|---|---|---|
| `paths.py`, `config/settings.py` | all | File locations; settings from environment / `.env` |
| `utils.py` | all | Logging, seeding, JSON/YAML helpers |
| `reddit_loader.py` | 1 | Reads the Reddit `.zst` archive |
| `preprocessing.py`, `sentiment.py` | 2, 3 | Cleaning, Amazon split; baseline predictions |
| `baseline.py` | 3 | Baseline training and evaluation |
| `sentiment_transformer.py` | 3 | MiniLM predictions |
| `roberta/` | 3 | Transformer training (RoBERTa, MiniLM retraining, DistilBERT), evaluation, inference |
| `topic_model.py` | 4 | BERTopic corpus, fitting, naming, saving, loading, topic assignment |
| `topic_classifier.py` | 4b | Business-category classifier (scikit-learn and DistilBERT) |
| `analytics.py` | 5 | Brand and topic sentiment tables |
| `run_metadata.py` | learning | Run metadata and model registry |
| `model_store.py` | hosting | Downloads the baseline model for hosted deployments |

---

## 2. What the baseline model is, and what `model.joblib` does

**In plain words:** the baseline is a small, fast program that reads a
customer review and decides whether it is **Positive** or **Negative**.

It works in two steps, packed into one object called a *pipeline*:

1. **TF-IDF (the vectorizer)** turns text into numbers. It has a vocabulary of
   about 110,000 words and two-word phrases (for example "not good") learned
   from the training reviews, and gives each one a weight: words that are
   frequent in a review but rare overall count more.
2. **Logistic Regression (the classifier)** has learned, for each of those
   words and phrases, how much it pushes a review towards Positive or Negative
   ("great", "love", "fast" push up; "worst", "terrible", "refund" push down).
   It adds these up and outputs a probability.

`model.joblib` is that fitted pipeline saved to disk: the learned vocabulary,
the weights, and the settings. `joblib` is the standard tool for saving
scikit-learn models.

- **Who loads it:** `bparadigm/sentiment.py` (`load_model()`), used by `api/fast.py` for `/predict`, `/predict_batch`, `/analyze` and `/analyze_batch`. The dashboard's Live Analysis page calls the API, so it depends on this file indirectly.
- **Why an empty or made-up file will not work:** the file *is* the learned knowledge. An empty file cannot be loaded at all; a model trained on other data would give different, unvalidated answers. The API therefore reports "model unavailable" (HTTP 503) instead of guessing.
- **How it differs from the transformer checkpoint:** the baseline is about 3–6 MB, needs only scikit-learn, and answers in milliseconds. The fine-tuned transformer (section 4) is a neural network of about 90 MB that understands word order and context better, but needs PyTorch and much more memory. The two are separate files and are used by different parts of the project.

---

## 3. How `model.joblib` was made (the research pipeline)

Your notebooks did this in five steps. The scripts in section 14 repeat them
with identical settings.

| Step | Notebook | Script | Input | Output |
|---|---|---|---|---|
| 1. Clean | `notebooks/01_data_exploration.ipynb` | `scripts/prepare_dataset.py` | `raw_data/Amazon_Reviews.csv` | `raw_data/processed/amazon_clean.csv` |
| 2. Label + split | `notebooks/02_data_processing.ipynb` | same script | `amazon_clean.csv` | `raw_data/processed/train.csv`, `test.csv` |
| 3. Train | `notebooks/03_baseline_training.ipynb` | `scripts/train_sentiment.py` | `train.csv` | `models/baseline/model.joblib` |
| 4. Evaluate | `notebooks/04_baseline_evaluation.ipynb` | same script | `model.joblib` + `test.csv` | `models/baseline/metrics.json` |
| 5. Out-of-domain test | `notebooks/05_baseline_tweeteval.ipynb` | `scripts/evaluate_baseline.py` | `model.joblib` + `raw_data/tweeteval/sentiment_test.csv` | `models/baseline/tweeteval_metrics.json` |

**Details checked in the notebooks:**

- **Dataset:** Trustpilot reviews of Amazon (21,214 rows read). Text column `Review Text`; rating column `Rating` written like "Rated 4 out of 5 stars".
- **Cleaning:** Unicode normalisation, URLs removed, whitespace collapsed; empty and duplicate reviews dropped (20,406 left). The API cleans incoming text with the *same* function (`bparadigm.sentiment.clean_text`), so training and predictions match.
- **Labels:** 1–2 stars → 0 (Negative); 4–5 stars → 1 (Positive); 3 stars dropped as ambiguous (825 reviews). About 72% Negative, 28% Positive.
- **Split:** 80% train (15,664) / 20% test (3,917), stratified by label, `random_state=42`. Duplicates were removed before splitting, so no review appears in both. The model is fitted on train only; test is used once for metrics.
- **Model:** `TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=0.9, sublinear_tf=True)` + `LogisticRegression(max_iter=1000, class_weight="balanced")`. The whole pipeline is saved, so the API needs nothing else.
- **Original results:** test accuracy 0.952, macro-F1 0.940 (the "always say Negative" floor is 0.723); on TweetEval tweets macro-F1 0.623, a generalisation gap of 0.317.

No errors were found in the training logic. The only fixes were missing
scripts and broken file paths (section 18).

---

## 4. The fine-tuned transformer: MiniLM (`models/sentiment/ft_model/`)

`notebooks/fine_tuning_model.ipynb` fine-tunes **MiniLM**
(`nreimers/MiniLM-L6-H384-uncased`, 22 million parameters), a smaller relative
of BERT/RoBERTa chosen to run on a laptop CPU. This is the model behind the
research sentiment labels. RoBERTa (section 5) is the originally planned
model; its code is now in the project but it has not been trained.

- **What is in the folder:** `config.json` (6 layers, 2 labels), `model.safetensors` (91 MB of learned weights), `tokenizer.json` + `tokenizer_config.json`, `training_args.bin` (the training settings) and `run_metadata.json` (section 9).
- **Training data:** the same `raw_data/processed/train.csv` as the baseline, 3 epochs, 256-token limit, learning rate 5e-5, batch 16, 100 warm-up steps.
- **Used by:** `scripts/predict.py` (the default `--backend minilm`) to score Reddit posts. **Not** used by the API or the dashboard.
- **Verified:** `python scripts/evaluate_transformer.py` gives accuracy 0.9660 and macro-F1 0.9574 on the test split, identical to the notebook.
- **Retraining (new):** `python scripts/train_minilm.py` repeats the notebook with the same settings (`configs/minilm_sentiment_config.yaml`). It writes to `models/sentiment_retrained/ft_model` and refuses to overwrite your verified model unless you pass `--overwrite`. Needs a 90 MB download and about 1–2 hours on a CPU. `--profile smoke_test` checks the pipeline in minutes (not a usable model).

**Findings to know about (nothing was changed):**

1. **This checkpoint did not produce the dashboard's Reddit sentiment labels.** Re-scoring the 2,453 posts with it gives the same label for about 73% of them. The dashboard labels most likely came from an earlier fine-tuning run. The dashboard still shows the original research labels.
2. **Token limit:** training used 256 tokens, while `sentiment_transformer.py` reads up to 512 (accuracy 0.9660 vs 0.9671 on the test set).
3. The notebook selects the best epoch on the test set, which makes the reported test score slightly optimistic. `train_minilm.py` keeps this behaviour so that results stay comparable.
4. `sentiment_transformer.py` does not clean text itself. In the pipeline this makes no difference, because `scripts/run_preprocessing.py` cleans Reddit posts first and `train.csv` was cleaned before training.

---

## 5. RoBERTa sentiment model (`bparadigm/roberta/`)

**Where it came from:** the `brandparadigm` repository (14 July), where it
was never trained. It has been moved into this project and fixed:

- **transformers 5 fix:** the original code passed `warmup_ratio` to the trainer, which transformers 5 no longer accepts (it crashed). The ratio is now passed in the supported way, with the same effect.
- **Data:** it now trains on the project's own `train.csv` / `test.csv` (the same data as the baseline and MiniLM, so all three can be compared) instead of the "Amazon Review Polarity" dataset that neither repository has.
- **Cleaning:** shared `clean_text` plus HTML stripping (RoBERTa only; the verified models are unchanged).
- **Labels:** 0 = Negative, 1 = Positive; TweetEval neutral rows are dropped before evaluation.
- **Records:** every run writes `run_metadata.json` and a registry entry.

**Tested:** the full train → save → evaluate → predict cycle runs in the test
suite with a tiny randomly initialised RoBERTa built in memory (no download).
That proves the code works; it says nothing about the accuracy of a real
RoBERTa. **No RoBERTa results exist yet.**

**To train it** (needs `requirements_ml.txt`; first run downloads
`cardiffnlp/twitter-roberta-base-sentiment`, about 500 MB, into the Hugging
Face cache in your user folder):

```powershell
python scripts/train_roberta.py --profile smoke_test   # ~200 reviews, 1 epoch: checks everything works (minutes)
python scripts/train_roberta.py --profile full          # real model: GPU recommended, several hours on CPU
python scripts/evaluate_roberta.py                      # Amazon test split
python scripts/evaluate_roberta.py --dataset tweeteval  # out-of-domain check
python scripts/predict.py --backend roberta             # score Reddit posts with RoBERTa
```

Output: `models/sentiment_roberta/` (model, tokenizer, `metrics.json`,
`evaluation_report.json`, `training_history.json`, `run_metadata.json`).
Settings: `configs/roberta_sentiment_config.yaml`. Disk: about 500 MB cache
plus about 1 GB for the trained model and checkpoints.

**How the models relate:** RoBERTa and MiniLM do the **same** job (binary
sentiment) and are alternatives. DistilBERT is **not** a RoBERTa alternative:
in the design it is a candidate for the business-category classifier
(section 8).

---

## 6. BERTopic topic discovery (`bparadigm/topic_model.py`)

BERTopic groups posts that talk about the same thing (for example "Galaxy Fold
launch & delay"): each post becomes an embedding from a sentence model
(`all-MiniLM-L6-v2`), similar posts are clustered, and each cluster is
described by its most typical words. Notebook 08 found 39 topics in 2,453
posts; your team named 31 useful ones.

The notebook's code is now a reusable module and script, with the same
settings (`configs/topic_model_config.yaml`): the same Apple/Samsung keyword
filter, 30-character minimum, duplicate removal, UMAP / CountVectorizer /
`min_topic_size=15`. It adds model saving and loading, topic naming, and
topic assignment for new text (used by the API when enabled).

- **Research record kept:** `raw_data/processed/topic_results.csv` (from notebook 08) is never overwritten. New runs write to `raw_data/processed/topic_discovery/`.
- **Topic names:** topic numbers change every time the model is fitted, so names belong to one saved model. The notebook's names are kept in `configs/topic_names_notebook08.json` for reference. A new run uses automatic names (top words) and writes `topic_names_template.json` for you to edit; then rerun with `--names`.
- **Tested:** BERTopic is fitted, saved, reloaded and used for prediction in the tests, using a small offline embedder instead of `all-MiniLM-L6-v2`.
- **Pending:** the saved model in `models/topic_model/` (the notebook saved it on the original laptop only).

**To create it** (needs `requirements_ml.txt`; first run downloads
`all-MiniLM-L6-v2`, about 90 MB; fitting takes a few minutes on a CPU):

```powershell
# re-model the notebook-08 corpus already in the project:
python scripts/run_topic_discovery.py --input raw_data/processed/reddit_enriched.csv
# or, after the full Reddit pipeline (section 11):
python scripts/run_topic_discovery.py
```

Outputs: `models/topic_model/` (model, `topic_names.json`,
`run_metadata.json`) and in `raw_data/processed/topic_discovery/`:
`reddit_brand.csv`, `reddit_topics.csv`, `topic_info.csv`,
`topic_results.csv`, `topic_names_template.json`. A new fit will not match
the notebook exactly (BERTopic results vary between machines and library
versions), so check `topic_info.csv` before naming topics.

To show topics in the API's `/analyze`, set `API_ENABLE_TOPIC_MODEL=true` in
`.env` and restart the API.

---

## 7. Insights: brand and topic sentiment (`bparadigm/analytics.py`)

Notebook 09 joined sentiment with topics. `scripts/build_insights.py` does the
same and writes the tables the dashboard and API show:

```powershell
python scripts/build_insights.py
```

| File (in `raw_data/processed/`) | Contents |
|---|---|
| `brand_results.csv` | Positive share per brand: Apple 53.8% (1,090 posts), Samsung 55.8% (1,243) |
| `topic_sentiment.csv` | Positive share per named topic with at least 25 posts |
| `topic_brand_sentiment.csv` | The same per topic and brand, for topics discussed for both brands |

These were generated from your `reddit_enriched.csv` in this pass, and they
match the numbers printed in notebook 09 exactly (also checked by a test).
After a new topic run: `python scripts/build_insights.py --topics
raw_data/processed/topic_discovery/reddit_topics.csv --out-dir
raw_data/processed/topic_discovery`.

---

## 8. Business-category classifier (`bparadigm/topic_classifier.py`)

The original design planned a third model that sorts posts into seven
business categories (Product Quality, Battery, Customer Service, Delivery,
Pricing, Features, Design), comparing logistic regression with DistilBERT.

- **Code:** complete. It validates the labelled file, makes a stratified 80/20 split, trains both candidates, picks the one with the better macro-F1 (`models/topic_classifier/selection.json`), records metadata, and serves predictions (the API fills `category` once a model exists).
- **Why it is not trained:** there is no data labelled with these categories, and BERTopic topics do not map onto them one-to-one. Labels must come from people. No labels were generated.
- **Tested:** with a small synthetic test fixture inside the test suite only (never saved as data).

**To complete it:** follow `docs/topic_classifier.md`. In short:

```powershell
python scripts/export_for_labelling.py --per-topic 15    # worksheet of real posts
# fill the 'category' column in Excel, save as raw_data\labelled\topic_categories.csv
python scripts/train_topic_classifier.py                 # scikit-learn (seconds)
python scripts/train_topic_classifier.py --model both    # + DistilBERT (~250 MB download)
```

---

## 9. Training-run metadata and model versions (continuous learning)

Every training script now records its run. Beside each saved model it
writes `run_metadata.json` with:

- **Code version:** Git commit, branch, and whether there were uncommitted changes (empty when the folder is not a Git checkout, e.g. an unzipped copy).
- **Library versions** (numpy, scikit-learn, torch, transformers, BERTopic …), Python version and operating system.
- **Model configuration** and **training settings**.
- **Datasets:** file path, size, number of rows used and a SHA-256 fingerprint, so you can tell whether the data changed between runs.
- **Timestamps:** start, finish and duration (UTC).
- **Metrics**, and a list of the saved files with their fingerprints.

Each run also adds one line to `models/registry.jsonl`, the list of all model
versions. See it with `http://localhost:8000/models`, in the dashboard
(**Reports → Model versions**) or by opening the file.

The two existing models were registered with
`python scripts/register_model.py baseline` and `... minilm`. Their entries
say `"provenance": "registered"`: they hold what can be read from the files
(settings, metrics, hashes), and the timestamps are the file dates, not the
original training time.

**Retraining is always a command you run** (sections 4, 5, 6, 8, 14);
nothing retrains automatically.

---

## 10. Artifact inventory

| Artifact | State | Needed by | Source |
|---|---|---|---|
| `models/baseline/model.joblib` + metrics + `run_metadata.json` | Present, verified | API, Live Analysis | `scripts/train_sentiment.py` |
| `models/sentiment/ft_model/` + metrics + `run_metadata.json` | Present, verified | `scripts/predict.py` | Fine-tuning notebook / `scripts/train_minilm.py` |
| `models/registry.jsonl` | Present (2 registered models) | Model versions | Training scripts, `register_model.py` |
| `models/sentiment_roberta/` | **Not trained** (your approval needed) | `predict.py --backend roberta` | `scripts/train_roberta.py` |
| `models/topic_model/` | **Not saved** (your approval needed) | Optional API topics | `scripts/run_topic_discovery.py` |
| `models/topic_classifier/` | **Blocked: needs labelled data** | Optional API categories | `scripts/train_topic_classifier.py` |
| `raw_data/Amazon_Reviews.csv`, `processed/{amazon_clean,train,test}.csv` | Present | Training | Section 11 |
| `raw_data/tweeteval/*.csv` | Present | Evaluation | `scripts/download_datasets.py` |
| `raw_data/processed/reddit_enriched.csv`, `recent_voice.csv` | Present | Dashboard | Notebooks 07–09 |
| `raw_data/processed/topic_results.csv` | Present (research record) | Dashboard, API | Notebook 08 |
| `raw_data/processed/brand_results.csv`, `topic_sentiment.csv`, `topic_brand_sentiment.csv` | Present (generated in this pass from your data) | Dashboard, API | `scripts/build_insights.py` |
| `raw_data/reddit/RS_2019-04.zst` and its derived files | Not present (optional) | Redoing the Reddit research | Section 11 |

## 11. Datasets

| Dataset | Present? | Purpose | Required action |
|---|---|---|---|
| Amazon reviews, `raw_data/Amazon_Reviews.csv` (13.1 MB, 21,214 rows) | Yes | Trains the baseline and transformer | None |
| Amazon processed: `amazon_clean.csv`, `train.csv` (15,664), `test.csv` (3,917) | Yes | Training / evaluation | None (regenerated identically by `prepare_dataset.py`) |
| TweetEval sentiment test, `raw_data/tweeteval/sentiment_test.csv` (12,284) | Yes | Out-of-domain evaluation only (never trained on) | None |
| TweetEval train/validation (45,615 / 2,000) | Yes | Not used by the notebooks | None |
| Reddit April 2019, `raw_data/reddit/RS_2019-04.zst` (≈5.6 GB) | No | Source of the Reddit research data | Only to redo the research |
| Processed Reddit data, `raw_data/processed/reddit_enriched.csv` | Yes | Dashboard | None |

Quality checks on the files present: all UTF-8 with no garbled characters, no
duplicate texts, no missing values in required columns, sentiment labels
consistent (`label` always equals `sentiment`). The Reddit data covers
1–22 April 2019 (the loader stops after 20,000 matching posts).

**If you ever need `Amazon_Reviews.csv` again** (public, no account needed):

- **Automatic:** with your environment active (section 13), run `python scripts/download_datasets.py`. It saves the file to `raw_data/Amazon_Reviews.csv`, never overwrites existing files, and checks the row count.
- **Manual:** open https://huggingface.co/datasets/Data-Scientist-lucky/Amazon_Reviews, click **Files and versions**, click `Amazon_Reviews.csv`, click **download**, and move the file to `raw_data\Amazon_Reviews.csv` inside the project folder.
- **Check:** `python scripts/download_datasets.py --check` should say `21,214 rows; matches the notebooks`. A different count means a different version of the file. You can still train, but the results will not exactly match the original.

**Reddit archive (optional):** the Pushshift sample release on Zenodo
(https://zenodo.org/record/3608135) contains `RS_2019-04.zst`. Check your free
disk space first (about 6 GB for the file). Place it at
`raw_data\reddit\RS_2019-04.zst`, then run notebook 07, `scripts/run_preprocessing.py`,
`scripts/predict.py` (needs the transformer), `scripts/run_topic_discovery.py`
(or notebook 08) and `scripts/build_insights.py --topics ...` (or notebook 09),
in that order.

---

## 12. Files generated automatically

| Command | Creates | Needs |
|---|---|---|
| `python scripts/download_datasets.py` | `raw_data/Amazon_Reviews.csv`, `raw_data/tweeteval/sentiment_test.csv` | internet |
| `python scripts/prepare_dataset.py` | `raw_data/processed/amazon_clean.csv`, `train.csv`, `test.csv` | — |
| `python scripts/train_sentiment.py` | `models/baseline/model.joblib`, `metrics.json`, `run_metadata.json` | — |
| `python scripts/evaluate_baseline.py` | `models/baseline/tweeteval_metrics.json` | — |
| `python scripts/evaluate_transformer.py` | `models/sentiment/metrics.json` | ML extras |
| `python scripts/train_minilm.py` | `models/sentiment_retrained/ft_model/` | ML extras, 90 MB download |
| `python scripts/train_roberta.py` / `evaluate_roberta.py` | `models/sentiment_roberta/` | ML extras, 500 MB download |
| `python scripts/run_preprocessing.py` | `raw_data/processed/reddit/reddit_clean.csv` | Reddit CSV from notebook 07 |
| `python scripts/predict.py [--backend minilm\|roberta\|baseline]` | `raw_data/reddit/reddit_sentiment.csv` | a sentiment model |
| `python scripts/run_topic_discovery.py` | `models/topic_model/`, `raw_data/processed/topic_discovery/*` | ML extras, 90 MB download |
| `python scripts/build_insights.py` | `raw_data/processed/brand_results.csv`, `topic_sentiment.csv`, `topic_brand_sentiment.csv` | — |
| `python scripts/export_for_labelling.py` | `raw_data/labelled/to_label.csv` | — |
| `python scripts/train_topic_classifier.py` | `models/topic_classifier/` | labelled data |
| `python scripts/register_model.py baseline\|minilm` | `run_metadata.json` for an existing model | — |

The same steps are available as `make` targets (`make insights`, `make topics`
…) on macOS/Linux. Scripts never overwrite your research files:
`run_topic_discovery.py` writes to a sub-folder, `build_insights.py` refuses
to replace `reddit_enriched.csv`, `train_minilm.py` refuses to replace the
verified checkpoint, and `export_for_labelling.py` refuses to replace a
worksheet.

---

## 13. Setting up on Windows (PowerShell, VS Code)

1. **Install Python 3.12** from https://www.python.org/downloads/ (tick **"Add python.exe to PATH"** in the installer). Versions 3.10–3.13 work; 3.12 is recommended.
2. **Extract the ZIP** to a normal folder, e.g. `C:\Users\<you>\Projects\bparadigm-master`.
3. **Open it in VS Code:** File → Open Folder → `bparadigm-master`. Open a terminal: Terminal → New Terminal (it opens PowerShell in the project folder).
4. **Create and activate a virtual environment** (a private package folder for this project):

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   The prompt now starts with `(.venv)`. If PowerShell says running scripts is disabled, run this once, then activate again:

   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```

5. **Install the packages:**

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements_dev.txt
   pip install -e .
   ```

   `requirements_dev.txt` includes everything for the API, dashboard, scripts and tests. `pip install -e .` lets the notebooks import `bparadigm`.

6. **Select the interpreter in VS Code:** Ctrl+Shift+P → "Python: Select Interpreter" → choose `.venv`. Notebooks use the same environment as their kernel.

7. **Optional, only for transformer training/evaluation, RoBERTa, BERTopic and the DistilBERT classifier (1–3 GB of packages, no models):**

   ```powershell
   pip install -r requirements_ml.txt
   ```

Package files, for reference:

| File | Contains | Install when |
|---|---|---|
| `requirements.txt` | Core: pandas, scikit-learn, FastAPI, Streamlit, Plotly … | Always (included by the dev file) |
| `requirements_dev.txt` | Core + pytest, pytest-cov, ruff, ipykernel | Local development (recommended) |
| `requirements_ml.txt` | torch, transformers, datasets, BERTopic, PyYAML … | Transformer / RoBERTa / BERTopic / DistilBERT work |
| `dashboard/requirements.txt` | Dashboard-only subset | Only for hosting the dashboard on its own |
| `requirements_api.txt` | API-only subset | Only for the Docker image |

**Docker is not required.** Everything above runs directly in the virtual
environment. The `Dockerfile` only builds the API image for hosting.

**Optional: Dev Container / Codespaces.** If you use GitHub Codespaces or the
VS Code *Dev Containers* extension (which needs Docker Desktop), "Reopen in
Container" uses `.devcontainer/devcontainer.json`: Python 3.11, the dev
requirements installed, API and dashboard started automatically.

**Optional: settings file.** `copy .env.sample .env` creates a settings file
you can edit; every value in it is optional.

---

## 14. Generating the baseline model

**The model is already in `models/baseline/`.** Run these only to rebuild it
(for example after changing the training data). With `(.venv)` active, in
the project folder:

```powershell
python scripts/download_datasets.py
python scripts/prepare_dataset.py
python scripts/train_sentiment.py
python scripts/evaluate_baseline.py
```

What you should see (numbers from your original notebooks):

- `prepare_dataset.py`: `raw reviews: 21,214`, `after cleaning: 20,406`, `train / test: 15,664 / 3,917`, `test texts in train: 0`.
- `train_sentiment.py`: `vocabulary size: 110,597`, two `probe OK` lines, `saved and re-loaded`, then lines comparing the metrics with the notebook, e.g. `OK   accuracy: 0.9523 (notebook: 0.9523)`.
- `evaluate_baseline.py`: `OK   n: 6347`, macro-F1 about 0.623.

All `OK` means you have rebuilt the original model exactly. A `DIFF` line is
not an error: it means a different data file or library version; the model
still works, but its numbers are your new reference.

The notebooks (01 → 05, in VS Code) do the same thing step by step if you
prefer to see the intermediate tables.

Each run now also writes `models/baseline/run_metadata.json` and a line in
`models/registry.jsonl` (section 9).

---

## 15. Running the project locally

The API and the dashboard are two programs, so use **two terminals** (in VS
Code: the **+** button in the terminal panel). Activate the environment in
each one.

**Terminal 1: API**

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn api.fast:app --reload --port 8000
```

Leave it running. Open http://localhost:8000/docs to try it.

**Terminal 2: dashboard**

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run dashboard/Home.py
```

Your browser opens http://localhost:8501. Always start it from the project
folder (so the theme in `.streamlit/config.toml` is used). The **Reports**
page now ends with "Latest model results" (brand and topic tables) and
"Model versions".

**Terminal 3 (or either one, later): tests**

```powershell
python -m pytest -rs
```

`-rs` lists skipped tests with the reason. With `requirements_ml.txt`
installed, all 206 tests run. Without it, the tests that need PyTorch,
transformers or BERTopic are skipped ("could not import …"); that is
expected. `python -m pytest --cov=bparadigm --cov=api` adds a coverage report.

To stop a program: click its terminal and press Ctrl+C.

---

## 16. Verifying that everything works

1. **Baseline model directly:**

   ```powershell
   python -c "from bparadigm.sentiment import predict; print(predict('fast delivery and the product is fantastic')); print(predict('absolutely the worst service I have ever had'))"
   ```

   Expected: `Positive` then `Negative`, each with a confidence.

2. **API:** with Terminal 1 running, open http://localhost:8000/health: the sentiment model shows `"loaded": true` and a `version_id`; `topic_model` and `topic_classifier` show why they are not loaded. Then open http://localhost:8000/insights/brands (Apple 53.8, Samsung 55.8) and http://localhost:8000/models (two registered models). In http://localhost:8000/docs try `POST /analyze` with `{"text": "great prices and fast shipping"}`.
3. **Dashboard:** Live Analysis → *Check model connection* → "Sentiment model online"; Reports → the two new panels at the bottom.
4. **Insights reproduce notebook 09:** `python scripts/build_insights.py` prints 2,453 posts, 55.0% positive.
5. **Tests:** `python -m pytest -rs`.

---

## 17. Troubleshooting

| Message or symptom | Meaning | Fix |
|---|---|---|
| `Missing training data: raw_data\Amazon_Reviews.csv` | Dataset not downloaded | Section 11 |
| `download failed: ... 403` / no internet | Network or firewall blocks huggingface.co | Manual download, section 11 |
| `Missing raw_data\processed\train.csv` | Preparation not run | `python scripts/prepare_dataset.py` |
| API `/health` → `"loaded": false`, "No model at …" | `model.joblib` not built | Section 14 |
| `/health` → topic_model "disabled" | Normal: topics in the API are off by default | Section 6 (`API_ENABLE_TOPIC_MODEL=true`) |
| `/health` → topic_model "No saved topic model" | Topic model not created yet | Section 6 |
| `/health` → topic_classifier "needs labelled data" | Normal until section 8 is done | Section 8 |
| `/insights/...` → 404 "has not been generated" | Insight table missing | `python scripts/build_insights.py` |
| Reports: "Missing brand_results.csv" | Same | Same |
| `ModuleNotFoundError: No module named 'torch'` / `'bertopic'` / `'yaml'` | ML extras not installed | `pip install -r requirements_ml.txt` |
| `train_topic_classifier.py`: "No labelled category data" | Expected until you label posts | Section 8 |
| "Topic names refer to ids … that this model does not have" | Names written for a different fit | Use the new run's `topic_names_template.json` |
| `train_minilm.py`: "holds the verified model" | Protection against overwriting your checkpoint | Use another `--output-dir` |
| Dashboard: "API unreachable" | Terminal 1 (API) not running | Section 15 |
| Dashboard: "Demo dataset active" | `reddit_enriched.csv` missing or moved | Put it back in `raw_data\processed\` |
| `ModuleNotFoundError: No module named 'bparadigm'` in a notebook | Package not installed in the kernel's environment | `pip install -e .` and select the `.venv` kernel |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | PowerShell execution policy | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `InconsistentVersionWarning` when loading the model | Model saved with a different scikit-learn | Rebuild it in this environment (section 14) |
| Port already in use | An old API/dashboard is still running | Close that terminal or press Ctrl+C there |

---

## 18. What was changed in this pass (repository reconciliation)

Files pushed by mistake to the `brandparadigm` repository were compared with
this project file by file (the full table is in the reconciliation report).

**Brought in from `brandparadigm`:** the RoBERTa training code (fixed and
adapted, `bparadigm/roberta/`), the run-metadata helpers (extended into
`bparadigm/run_metadata.py`), logging/seed/IO helpers (`bparadigm/utils.py`),
the dev-container file, useful `.gitignore` patterns, an adapted `.env.sample`,
and the original design documents (`docs/original_design/`).

**Not brought in:** the duplicate 23 July dashboard push (older copies of
files already here); three CSVs computed from the 50-post sample
(`dashboard/data/brand_results.csv`, `topic_results.csv`,
`sentiment_baseline_results.csv`), so that sample figures can never appear as
results; empty package folders; a second Reddit loader; conflicting
package/requirements files (`numpy<2.0` would break the baseline model).

**Newly written:** BERTopic module and script (from notebook 08), insights
module and script (from notebook 09), business-category classifier with
labelling worksheet, MiniLM retraining script, `predict.py --backend`, API
endpoints `/models` and `/insights/{name}` plus optional topic/category
filling, dashboard "Latest model results" (now reads pipeline outputs only)
and "Model versions" panels, configs, 65 new tests (206 in total).

**Fixed in existing code:** `dashboard/components/model_results.py` preferred
`dashboard/data/` over the real pipeline outputs and was not shown anywhere;
`dashboard/components/data.py` listed the 50-post sample file as a fallback
dataset; the `/health` test was extended for the new `version_id` field.

**Preserved:** no file was deleted; all research outputs, notebooks and
models are unchanged (checked by SHA-256). Nothing was committed, pushed or
deployed.

Earlier passes fixed the baseline pipeline, the API/dashboard contract, page
crashes, the Reddit loader, packaging and Docker; see `README.md`.

## 19. Decisions that are yours

Nothing below blocks running the project.

1. **RoBERTa:** approve the 500 MB download and decide where to train (laptop smoke test, laptop full run, or a GPU machine) (section 5).
2. **BERTopic:** approve the 90 MB download to create `models/topic_model/`; then decide whether the dashboard should keep the notebook-08 topics or switch to a new run.
3. **Labelling** for the business-category classifier: who labels, and how many posts (section 8).
4. **Reddit labels vs the checkpoint (section 4):** keep the original labels (current state) or re-score the posts with the provided checkpoint.
5. **Token limit:** whether `scripts/predict.py` should use 256 tokens (as in training) instead of 512.
6. Whether to keep evaluating on the test set during training (section 4).
7. How to show posts without a topic name (currently "Topic -1", "Topic 29" …).
8. The brand rule counts any mention of "ios" as Apple.
9. Duplicate/empty notebooks: `08_reddit_loader.ipynb` is identical to `07_reddit_loader.ipynb` and `06_dashboard_testing.ipynb` is empty. Both were kept (nothing deleted); remove them if you agree.
