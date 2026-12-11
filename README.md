# BrandParadigm

BrandParadigm is an NLP brand analytics platform. It scores customer text for
sentiment, discovers conversation topics, and compares brands (Apple vs
Samsung) in an interactive dashboard built on historical Reddit data
(April 2019).

> **New here or setting up on Windows?** Start with
> [`PROJECT_COMPLETION_GUIDE.md`](PROJECT_COMPLETION_GUIDE.md): what every
> file is, how each pipeline stage runs, what is still pending, and exact
> PowerShell commands. Docker is **not** needed to run the project locally.

**Public application:** not deployed yet. URLs will be added here once both
services are live and verified.

| Service | URL |
|---|---|
| Dashboard (Streamlit Community Cloud) | _pending deployment_ |
| API (Render) | _pending deployment_ |
| API docs | _pending deployment_ (`<API URL>/docs`) |

---

## 1. Overview

| Component | What it does |
|---|---|
| Research pipeline (notebooks + scripts) | Cleans Amazon reviews and Reddit submissions, trains a TF-IDF + Logistic Regression baseline and fine-tuned transformers (MiniLM; RoBERTa code ready), evaluates on a test split and TweetEval, predicts sentiment for Reddit posts, models topics with BERTopic, joins sentiment and topics into brand/topic insight tables |
| Dashboard (`dashboard/Home.py`) | Shows the processed research data (`raw_data/processed/reddit_enriched.csv`) and the pipeline's result tables, lists model versions, and offers live analysis of new text through the API |
| API (`api/fast.py`) | Serves the baseline sentiment model, the pipeline result tables and the model registry over HTTP; optionally adds BERTopic topics and business categories |

**Pipeline at a glance**

| Stage | Code | Status |
|---|---|---|
| 1. Data collection | `scripts/download_datasets.py`, `bparadigm/reddit_loader.py` | Working (Reddit archive is an optional 5.6 GB download) |
| 2. Text cleaning | `bparadigm/sentiment.py::clean_text`, `bparadigm/preprocessing.py`, `scripts/run_preprocessing.py` | Working |
| 3. Sentiment | Baseline `bparadigm/baseline.py`; MiniLM `bparadigm/sentiment_transformer.py`, `scripts/train_minilm.py`; RoBERTa `bparadigm/roberta/`, `scripts/train_roberta.py` | Baseline + MiniLM trained and verified; RoBERTa implemented and tested offline, **training pending** (500 MB download) |
| 4. Topic discovery | `bparadigm/topic_model.py`, `scripts/run_topic_discovery.py` | Implemented and tested offline; research results in `topic_results.csv`; **saved model pending** (90 MB download) |
| 4b. Business categories | `bparadigm/topic_classifier.py`, `scripts/train_topic_classifier.py` | Implemented and tested; **blocked on human-labelled data** (`docs/topic_classifier.md`) |
| 5. Insights | `bparadigm/analytics.py`, `scripts/build_insights.py` | Working; reproduces notebook 09 |
| API / dashboard | `api/fast.py`, `dashboard/` | Working |
| Run metadata | `bparadigm/run_metadata.py`, `models/registry.jsonl` | Working; every training script records its run |

The dashboard always separates three kinds of data:

1. **Research data**: the processed Reddit dataset in the repository ("Analysis output connected").
2. **Demo data**: only if the research CSV is missing; every page then shows a "Demo dataset active" warning.
3. **Live analysis**: text or CSVs a visitor submits, labelled "Live analysis … not part of the research dataset" with the model version.

## 2. Technology stack

Python 3.10+, pandas, scikit-learn, Hugging Face Transformers, PyTorch,
BERTopic, FastAPI, Uvicorn, Streamlit, Plotly, Docker.

## 3. Repository structure

| Path | Purpose |
|---|---|
| `bparadigm/` | Library: paths, settings, baseline + transformer inference, Reddit loader, model download (`model_store.py`), `roberta/` (transformer training), `topic_model.py` (BERTopic), `topic_classifier.py`, `analytics.py`, `run_metadata.py`, `utils.py` |
| `configs/` | YAML settings for RoBERTa, MiniLM retraining, BERTopic, the topic classifier; curated notebook-08 topic names |
| `docs/` | `topic_classifier.md` (labelling guide); `original_design/` (plans from the brandparadigm repository, with a status table) |
| `.devcontainer/` | GitHub Codespaces / VS Code Dev Container setup (optional) |
| `.env.sample` | Template for local settings (copy to `.env`) |
| `api/fast.py` | FastAPI service (entry point `api.fast:app`) |
| `dashboard/Home.py`, `dashboard/pages/`, `dashboard/components/` | Streamlit app (entry point `dashboard/Home.py`) |
| `dashboard/requirements.txt` | Dependencies Streamlit Community Cloud installs |
| `scripts/` | Pipeline scripts: baseline (`download_datasets.py` → `prepare_dataset.py` → `train_sentiment.py` → `evaluate_baseline.py`), transformers (`evaluate_transformer.py`, `train_minilm.py`, `train_roberta.py`, `evaluate_roberta.py`), Reddit (`run_preprocessing.py`, `predict.py`), topics (`run_topic_discovery.py`), insights (`build_insights.py`), categories (`export_for_labelling.py`, `train_topic_classifier.py`), `register_model.py` |
| `notebooks/` | Research notebooks |
| `raw_data/processed/` | Processed research data used by the dashboard (tracked) |
| `models/` | Model artifacts: `baseline/model.joblib` + metrics, `sentiment/ft_model/`, each with `run_metadata.json`; `registry.jsonl` (git-ignored: present in the local project folder, never committed) |
| `requirements.txt` | Everything for local development (API + dashboard + pipeline) |
| `requirements_api.txt` | API container only (no Streamlit, no torch) |
| `requirements_ml.txt` | Optional: torch, transformers, BERTopic, PyYAML (training, topic discovery, notebooks, `scripts/predict.py`) |
| `Dockerfile`, `render.yaml` | API container and Render Blueprint |
| `.streamlit/config.toml` | Theme, upload limit, error display |
| `.streamlit/secrets.toml.example` | Template for dashboard secrets |

There is no separate `app.py`: the two entry points above are the application.

## 4. Local installation

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements_dev.txt
pip install -r requirements_ml.txt # optional: only for training/notebooks/scripts/predict.py
```

## 5. Local startup

All commands run from the repository root.

| Task | Command |
|---|---|
| API (dev, auto-reload) | `uvicorn api.fast:app --reload --port 8000` (or `make run_api`) |
| API (production-style) | `uvicorn api.fast:app --host 0.0.0.0 --port 8000 --workers 1 --proxy-headers` (or `make run_api_prod`) |
| Dashboard | `streamlit run dashboard/Home.py` (or `make run_dashboard`) |
| Tests | `python -m pytest` (or `make test`) |
| Lint | `make lint` |
| Docker build | `docker build -t bparadigm-api .` (or `make docker_build_local`) |
| Docker run | `docker run --rm -p 8000:8000 -e PORT=8000 -v "$PWD/models:/app/models:ro" bparadigm-api` (or `make docker_run_local`) |

Open http://localhost:8501 for the dashboard and http://localhost:8000/docs for the API.
Without `models/baseline/model.joblib` the API still starts; `/health` reports
the missing model and prediction endpoints return 503.

## 6. API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Liveness check (no model needed) |
| GET | `/health` | Model status and request limits (used by Render and the dashboard) |
| GET | `/docs` | Interactive OpenAPI documentation |
| GET | `/predict?text=...` | One text → `{label, label_id, confidence}` |
| POST | `/predict_batch` | `{"texts": [...]}` → list of predictions |
| POST | `/analyze` | One review (`text`, optional `brand`, `product`, `source`, `date`) → sentiment, confidence, class probabilities, `model_version` |
| POST | `/analyze_batch` | `{"reviews": [...]}` → `{"results": [...]}`, one result per input row in order; blank texts return `Unknown` |
| GET | `/models` | Training-run registry (`models/registry.jsonl`): version id, provenance, commit, metrics |
| GET | `/insights/{name}` | Pipeline result tables: `brands`, `topics`, `topic_sentiment`, `topic_brand_sentiment` |

Status codes: 400 empty input, 404 unknown or not-yet-generated table, 413 over
the limits (default 5,000 items per request, 20,000 characters per text), 422
malformed body, 503 model unavailable, 500 unexpected error (details only in
the server log). `/health` lists the sentiment model plus the optional topic
model and category classifier, each with its `version_id`.

`topic` is filled only when `API_ENABLE_TOPIC_MODEL=true` and a saved BERTopic
model exists (`scripts/run_topic_discovery.py`); `category` only once a
category classifier has been trained. Otherwise both are `null`, never
guessed.

## 7. Environment variables

Never commit `.env` or `.streamlit/secrets.toml` (both are git-ignored). Use
the platform's secret settings instead.

**API (Render)**

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | 8000 locally, 10000 on Render | Port to bind (set by Render) |
| `BASELINE_MODEL_URL` | unset | https URL of `model.joblib` in external storage |
| `BASELINE_MODEL_SHA256` | unset | Required with the URL: SHA-256 of the file (the model is a pickle, so only a pinned file is loaded) |
| `HF_TOKEN` | unset | Read token if the Hugging Face repo is private |
| `BASELINE_MODEL_PATH` | `models/baseline/model.joblib` | Local model path |
| `API_MAX_BATCH_SIZE` | 5000 | Max items per batch request |
| `API_MAX_TEXT_CHARS` | 20000 | Max characters per text |
| `API_ENABLE_TOPIC_MODEL` | false | Add BERTopic topics to `/analyze` (needs `requirements_ml.txt` + saved model) |
| `API_ENABLE_TOPIC_CLASSIFIER` | true | Add business categories once a classifier is trained |
| `MODEL_TOPIC_MODEL_PATH`, `MODEL_TOPIC_CLASSIFIER_PATH`, `MODEL_ROBERTA_PATH`, `MODEL_SENTIMENT_PATH` | `models/...` | Model folders |
| `LOG_LEVEL` | INFO | Log level |

For local runs, copy `.env.sample` to `.env`; every value is optional.

**Dashboard (Streamlit Community Cloud secrets)**

| Variable | Default | Purpose |
|---|---|---|
| `DASHBOARD_API_BASE_URL` | `http://localhost:8000` | Base URL of the API |
| `DASHBOARD_API_TIMEOUT` | 90 | Seconds to wait for analysis (covers a free-tier cold start) |
| `DASHBOARD_HEALTH_TIMEOUT` | 10 | Seconds for the "Check model connection" button |
| `DASHBOARD_MAX_CSV_ROWS` | 5000 | Max rows per uploaded CSV |

## 8. Model artifacts

| Artifact | Needed by | When | Produced by |
|---|---|---|---|
| `models/baseline/model.joblib` (≈3–6 MB) | **API** | Live inference | `scripts/train_sentiment.py` (= notebook 03) |
| `models/sentiment/ft_model/` (91 MB) | `scripts/predict.py` | Offline only | `notebooks/fine_tuning_model.ipynb` (or `scripts/train_minilm.py`); evaluate with `scripts/evaluate_transformer.py` |
| `models/sentiment_roberta/` | `scripts/predict.py --backend roberta` | Offline only | `scripts/train_roberta.py` (**not trained yet**) |
| `models/topic_model/` | Optional API topics | Offline / optional | `scripts/run_topic_discovery.py` (**not saved yet**) |
| `models/topic_classifier/` | Optional API categories | Optional | `scripts/train_topic_classifier.py` (**needs labelled data**) |
| `run_metadata.json` in each model folder, `models/registry.jsonl` | Traceability | Always | Written by every training script; `scripts/register_model.py` for older models |

The dashboard loads no model; it calls the API. Only `model.joblib` must be
reachable in production.

**Publishing the baseline model to Hugging Face Hub**

1. On huggingface.co, create a model repository (private is fine), e.g. `<you>/bparadigm-baseline`.
2. Upload `models/baseline/model.joblib` (Files → Add file → Upload files).
3. Compute its checksum locally:
   macOS/Linux `shasum -a 256 models/baseline/model.joblib`,
   Windows PowerShell `Get-FileHash models\baseline\model.joblib -Algorithm SHA256`.
4. For a private repo, create a read-only access token (Settings → Access Tokens).
5. Set on Render: `BASELINE_MODEL_URL=https://huggingface.co/<you>/bparadigm-baseline/resolve/main/model.joblib`,
   `BASELINE_MODEL_SHA256=<checksum>`, and `HF_TOKEN=<token>` if private.

The API downloads the file at startup, verifies the checksum, and refuses
anything that doesn't match. Before uploading, check that the file loads with
the pinned versions (`scikit-learn==1.7.2`, `numpy==2.2.6`):
`python -c "import joblib; print(joblib.load('models/baseline/model.joblib'))"`.

## 9. Datasets

| Dataset | Needed by | In the repo |
|---|---|---|
| `raw_data/processed/reddit_enriched.csv` (1.8 MB) | Dashboard | Yes (tracked) |
| `raw_data/processed/recent_voice.csv` | Dashboard | Yes (tracked) |
| `raw_data/tweeteval/*.csv` | Baseline evaluation | Local folder only (git-ignored); `scripts/download_datasets.py` |
| `raw_data/Amazon_Reviews.csv` (13.1 MB) + `raw_data/processed/{amazon_clean,train,test}.csv` | Baseline/transformer training | Local folder only (git-ignored); `scripts/download_datasets.py` + `scripts/prepare_dataset.py` |
| `raw_data/reddit/RS_2019-04.zst` (≈5.6 GB) | Reddit research pipeline | No (see the guide, section 7) |

`raw_data/` and `*.csv` are git-ignored; the two dashboard files are tracked
explicitly. When you regenerate them, add them with `git add -f`.

**Reddit pipeline:** notebook 07 → `scripts/run_preprocessing.py` →
`scripts/predict.py` → `scripts/run_topic_discovery.py` (notebook 08) →
`scripts/build_insights.py` (notebook 09) → insight tables.

## 10. Deployment architecture

```
GitHub (shreya-g01/bparadigm) ── source of truth
   │ auto-deploy on push                    │ auto-deploy on push
   ▼                                        ▼
Streamlit Community Cloud              Render (Docker, free plan)
dashboard/Home.py                      api.fast:app  (uvicorn, 1 worker)
reads raw_data/processed/*.csv         /health  /docs  /analyze ...
   │  HTTPS, server-side calls              ▲ downloads model.joblib at
   └──── DASHBOARD_API_BASE_URL ───────────►│ startup, SHA-256 verified
                                       Hugging Face Hub (model storage)
```

Measured resource needs (stand-in model of the same pipeline and vocabulary
size; see the audit report):

| Service | Memory | Notes |
|---|---|---|
| API with baseline model | 202 MB idle, 227 MB peak (5,000-row batch) | Fits Render Free (512 MB) |
| Dashboard | ≈275–360 MB | Fits Streamlit Community Cloud |
| Transformer (MiniLM) if it were served | ≈950 MB peak | Does **not** fit Render Free or Starter (512 MB) |

Render Free sleeps after 15 minutes without traffic; the first request then
takes about a minute. The dashboard reports this as "API waking up" and waits
up to 90 s for analysis.

## 11. Deploying the dashboard (Streamlit Community Cloud)

1. Deploy the API first (section 12) and copy its URL.
2. Sign in at https://share.streamlit.io with GitHub → **Create app** → **Deploy a public app from GitHub**.
3. Repository `shreya-g01/bparadigm`, branch `master`, main file path `dashboard/Home.py`.
4. **Advanced settings**: Python 3.12; Secrets:
   ```toml
   DASHBOARD_API_BASE_URL = "https://<your-service>.onrender.com"
   ```
5. Deploy. Community Cloud installs `dashboard/requirements.txt`, runs from
   the repository root (so `.streamlit/config.toml` applies), and apps sleep
   after 12 hours without visitors.

## 12. Deploying the API (Render)

1. Upload the model to Hugging Face Hub (section 8).
2. Sign in at https://render.com with GitHub → **New** → **Blueprint** → select `shreya-g01/bparadigm`.
3. Render reads `render.yaml` (Docker, Free plan, health check `/health`). When prompted, enter
   `BASELINE_MODEL_URL`, `BASELINE_MODEL_SHA256` and, for a private repo, `HF_TOKEN`.
4. Wait for the deploy, then check `https://<service>.onrender.com/health`
   shows `"loaded": true`, and open `/docs`.

## 13. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Dashboard: "API unreachable" | `DASHBOARD_API_BASE_URL` missing or wrong in Streamlit secrets; the URL must start with `https://` and have no trailing path |
| Dashboard: "API waking up" / timeout | Render Free cold start; retry after a minute |
| Dashboard: "not the BrandParadigm API" | The URL points at a different service |
| `/health` → `loaded: false`, "does not match BASELINE_MODEL_SHA256" | Wrong checksum or a different file was uploaded; recompute and update the variable |
| `/health` → "HTTP 401/403" | Private repo without a valid `HF_TOKEN` |
| `/health` → "No model at …" | `BASELINE_MODEL_URL` not set |
| Render log: `InconsistentVersionWarning` | The model was saved with a different scikit-learn version; retrain or pin the matching version in `requirements_api.txt` |
| "Demo dataset active" | `raw_data/processed/reddit_enriched.csv` is missing from the deployed branch |
| Upload rejected | Over 10 MB or 5,000 rows; split the file |
| Page shows a generic error | Details are in the Streamlit Cloud logs (Manage app); locally set `STREAMLIT_CLIENT_SHOW_ERROR_DETAILS=full` |

## Licence

See `LICENSE`.
