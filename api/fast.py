"""
api/fast.py — FastAPI wrapper around the baseline predict() function.

Contains NO machine-learning logic. It imports predict()/predict_batch() from
bparadigm.sentiment and exposes them over HTTP. Because the prediction logic
(including the text cleaning) lives in ONE place, the API can't drift out of
sync with training. When the model changes, this file does not.

Endpoints
---------
GET  /                health check (no model needed)
GET  /health          model status and request limits, used by the dashboard
GET  /docs            interactive OpenAPI documentation
GET  /predict         score one text            -> {label, label_id, confidence}
POST /predict_batch   score many texts          -> [{label, label_id, confidence}]
POST /analyze         score one review (dashboard contract)
POST /analyze_batch   score many reviews (dashboard contract)
GET  /models          training-run registry (model versions, provenance, metrics)
GET  /insights/{name} pipeline result tables: brands, topics, topic_sentiment,
                      topic_brand_sentiment (CSV files in raw_data/processed/)

/analyze also fills ``topic`` (BERTopic, when API_ENABLE_TOPIC_MODEL=true and a
saved model exists) and ``category`` (business-category classifier, when one
has been trained). Otherwise both stay null: never invented.

Run it (from the repo root):
    uvicorn api.fast:app --reload
Then open  http://localhost:8000/docs  for the interactive API docs.
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from bparadigm.config.settings import get_settings
from bparadigm import sentiment as sentiment_module
from bparadigm.model_store import ModelDownloadError, ensure_model_file
from bparadigm.paths import PROCESSED
from bparadigm.run_metadata import list_registered_runs, load_run_metadata
from bparadigm.sentiment import (
    load_model,
    predict,
    predict_batch,
    predict_batch_with_scores,
)

settings = get_settings()
logging.basicConfig(
    level=settings.log_level.upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("bparadigm.api")
# Surface warnings such as scikit-learn's InconsistentVersionWarning (model
# pickled with a different version) in the service log.
logging.captureWarnings(True)

MODEL_NAME = "sentiment"
MODEL_VERSION = "sentiment-baseline"

# Request safeguards (override with API_MAX_BATCH_SIZE / API_MAX_TEXT_CHARS).
MAX_BATCH_SIZE = settings.api_max_batch_size
MAX_TEXT_CHARS = settings.api_max_text_chars

# Last model-provisioning failure, reported by /health.
_provision_error: Optional[str] = None


def provision_model() -> None:
    """Download the model from external storage if configured, then load it."""
    global _provision_error
    _provision_error = None
    try:
        model_path = sentiment_module.MODEL_PATH  # single source of truth
        source = ensure_model_file(
            model_path,
            settings.baseline_model_url,
            settings.baseline_model_sha256,
            settings.hf_token.get_secret_value() if settings.hf_token else None,
        )
        started = time.perf_counter()
        load_model()
        logger.info(
            "Loaded sentiment model (%s) from %s in %.2fs",
            source, model_path, time.perf_counter() - started,
        )
    except (FileNotFoundError, ModelDownloadError) as exc:
        _provision_error = str(exc)
        logger.warning("Sentiment model unavailable: %s", exc)


# Optional models used by /analyze (None when not available).
_topic_assigner: Any = None
_category_classifier: Any = None
_optional_status: dict[str, dict] = {}


def provision_optional_models() -> None:
    """Load the topic model / category classifier if enabled and present.

    Failures are recorded for /health and never stop the API: sentiment
    keeps working and topic/category stay null.
    """
    global _topic_assigner, _category_classifier
    _topic_assigner = _category_classifier = None

    topic_dir = Path(settings.model_topic_model_path)
    if not settings.api_enable_topic_model:
        _optional_status["topic_model"] = {"loaded": False,
                                           "error": "disabled (set API_ENABLE_TOPIC_MODEL=true)"}
    else:
        try:
            from bparadigm.topic_model import TopicAssigner

            _topic_assigner = TopicAssigner.from_dir(topic_dir)
            _optional_status["topic_model"] = {"loaded": True, "error": None}
        except Exception as exc:  # missing model, missing bertopic, no embedder
            _optional_status["topic_model"] = {"loaded": False, "error": str(exc)}
            logger.warning("Topic model unavailable: %s", exc)

    classifier_dir = Path(settings.model_topic_classifier_path)
    if not settings.api_enable_topic_classifier:
        _optional_status["topic_classifier"] = {"loaded": False, "error": "disabled"}
    else:
        try:
            from bparadigm.topic_classifier import CategoryClassifier

            _category_classifier = CategoryClassifier.load(
                classifier_dir / "sklearn" / "model.joblib", classifier_dir / "distilbert")
            _optional_status["topic_classifier"] = {"loaded": True, "error": None,
                                                    "kind": _category_classifier.kind}
        except Exception as exc:
            _optional_status["topic_classifier"] = {"loaded": False, "error": str(exc)}
            logger.info("Category classifier unavailable: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Warm the model once, at boot — not on the first user request. A missing
    # model is logged instead of crashing the server, so "/" and "/health"
    # stay reachable and prediction endpoints answer 503 with a clear reason.
    provision_model()
    provision_optional_models()
    yield


app = FastAPI(title="BParadigm Sentiment API", lifespan=lifespan)


@app.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception):
    # Log the full traceback server-side; never send internals to clients.
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


def _check_text_length(texts: list[str]) -> None:
    longest = max((len(t) for t in texts), default=0)
    if longest > MAX_TEXT_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Each text must be at most {MAX_TEXT_CHARS} characters (got {longest}).",
        )


def _check_batch_size(n: int) -> None:
    if n > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"At most {MAX_BATCH_SIZE} items per request (got {n}). Split the file.",
        )


def _model_unavailable(exc: Exception) -> HTTPException:
    return HTTPException(status_code=503, detail=f"Sentiment model unavailable: {exc}")


@app.get("/")
def root():
    """Health check: confirms the service is up without running a prediction."""
    return {"status": "ok", "service": "sentiment-baseline"}


def _version_id(location: Path) -> Optional[str]:
    meta = load_run_metadata(location)
    return meta.get("version_id") if meta else None


@app.get("/health")
def health():
    """Model status in the shape the dashboard expects."""
    try:
        load_model()
        model = {"name": MODEL_NAME, "loaded": True, "version": MODEL_VERSION, "error": None,
                 "version_id": _version_id(Path(sentiment_module.MODEL_PATH))}
    except Exception as exc:  # report any load failure instead of raising
        model = {"name": MODEL_NAME, "loaded": False, "version": None,
                 "error": _provision_error or str(exc), "version_id": None}
    optional = []
    for name, location in (("topic_model", Path(settings.model_topic_model_path)),
                           ("topic_classifier", Path(settings.model_topic_classifier_path))):
        status = _optional_status.get(name, {"loaded": False, "error": "not provisioned"})
        optional.append({"name": name, "loaded": status["loaded"], "version": None,
                         "error": status.get("error"), "version_id": _version_id(location)})
    return {
        "status": "ok",
        "models": [model, *optional],
        "limits": {"max_batch_size": MAX_BATCH_SIZE, "max_text_chars": MAX_TEXT_CHARS},
    }


@app.get("/models")
def models_endpoint(model_name: Optional[str] = None):
    """Recorded training runs (models/registry.jsonl), oldest first."""
    return {"runs": list_registered_runs(model_name=model_name)}


# Pipeline result tables served as JSON (read-only; nothing is computed here).
INSIGHT_TABLES = {
    "brands": "brand_results.csv",
    "topics": "topic_results.csv",
    "topic_sentiment": "topic_sentiment.csv",
    "topic_brand_sentiment": "topic_brand_sentiment.csv",
}
INSIGHT_PRODUCERS = {
    "brands": "python scripts/build_insights.py",
    "topics": "notebooks/08_topic_modelling.ipynb or python scripts/run_topic_discovery.py",
    "topic_sentiment": "python scripts/build_insights.py",
    "topic_brand_sentiment": "python scripts/build_insights.py",
}


@app.get("/insights/{name}")
def insights_endpoint(name: str):
    """Rows of a pipeline output table, e.g. /insights/brands."""
    if name not in INSIGHT_TABLES:
        raise HTTPException(status_code=404,
                            detail=f"Unknown table '{name}'. Choose from {sorted(INSIGHT_TABLES)}.")
    path = PROCESSED / INSIGHT_TABLES[name]
    if not path.exists():
        raise HTTPException(status_code=404,
                            detail=f"{path.name} has not been generated. Run: {INSIGHT_PRODUCERS[name]}")
    table = pd.read_csv(path)
    records = table.astype(object).where(table.notna(), None).to_dict(orient="records")
    return {"name": name, "source": f"raw_data/processed/{path.name}", "rows": records}


@app.get("/predict")
def predict_endpoint(text: str):
    """Score a single text. Example: /predict?text=great service"""
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="Provide non-empty 'text'.")
    _check_text_length([text])
    try:
        return predict(text)
    except FileNotFoundError as exc:
        raise _model_unavailable(exc) from exc


class BatchIn(BaseModel):
    texts: list[str]


@app.post("/predict_batch")
def predict_batch_endpoint(batch: BatchIn):
    """Score many texts at once. POST body: {"texts": ["...", "..."]}
    POST (not GET) because a list of long texts doesn't belong in a URL."""
    if not batch.texts:
        raise HTTPException(status_code=400, detail="'texts' must be a non-empty list.")
    _check_batch_size(len(batch.texts))
    _check_text_length(batch.texts)
    try:
        return predict_batch(batch.texts)
    except FileNotFoundError as exc:
        raise _model_unavailable(exc) from exc


# --------------------------------------------------------------------------
# Dashboard contract (/analyze, /analyze_batch)
# --------------------------------------------------------------------------

class ReviewIn(BaseModel):
    text: Optional[str] = ""
    brand: Optional[str] = "Unknown"
    product: Optional[str] = "Unknown"
    source: Optional[str] = "Manual"
    date: Optional[str] = None


class ReviewOut(BaseModel):
    text: str
    brand: str
    product: str
    source: str
    date: Optional[str] = None
    sentiment: str
    sentiment_confidence: float
    sentiment_scores: dict[str, float] = Field(default_factory=dict)
    # Filled only by real models: BERTopic (API_ENABLE_TOPIC_MODEL=true and a
    # saved model) and the category classifier (once trained on labelled
    # data). Otherwise null, so the dashboard shows "Unavailable".
    topic: Optional[str] = None
    category: Optional[str] = None
    # Which model produced this prediction (traceability for live results).
    model_version: str = MODEL_VERSION


class AnalyzeBatchIn(BaseModel):
    reviews: list[ReviewIn]


class AnalyzeBatchOut(BaseModel):
    results: list[ReviewOut]


def _analyze(reviews: list[ReviewIn]) -> list[ReviewOut]:
    """Score reviews, keeping exactly one output row per input row, in order.

    Blank texts are not sent to the model; they come back as sentiment
    "Unknown" with confidence 0.0 so CSV rows stay aligned.
    """
    texts = [(r.text or "").strip() for r in reviews]
    _check_text_length(texts)
    scored_idx = [i for i, t in enumerate(texts) if t]
    try:
        predictions = predict_batch_with_scores([texts[i] for i in scored_idx])
    except FileNotFoundError as exc:
        raise _model_unavailable(exc) from exc
    by_index = dict(zip(scored_idx, predictions, strict=True))
    scored_texts = [texts[i] for i in scored_idx]
    topics = _optional_predictions(_topic_assigner, "assign", scored_texts, scored_idx, "topic")
    categories = _optional_predictions(_category_classifier, "predict", scored_texts,
                                       scored_idx, "category")

    out = []
    for i, review in enumerate(reviews):
        pred = by_index.get(i)
        out.append(ReviewOut(
            text=review.text or "",
            brand=review.brand or "Unknown",
            product=review.product or "Unknown",
            source=review.source or "Manual",
            date=review.date,
            sentiment=pred["label"] if pred else "Unknown",
            sentiment_confidence=pred["confidence"] if pred else 0.0,
            sentiment_scores=pred["scores"] if pred else {},
            topic=topics.get(i),
            category=categories.get(i),
        ))
    return out


def _optional_predictions(model, method: str, texts: list[str], indices: list[int],
                          key: str) -> dict[int, Optional[str]]:
    """Run an optional model; any failure leaves the field null (logged)."""
    if model is None or not texts:
        return {}
    try:
        results = getattr(model, method)(texts)
    except Exception:
        logger.exception("Optional %s model failed; returning null %s", key, key)
        return {}
    return {i: r.get(key) for i, r in zip(indices, results, strict=True)}


@app.post("/analyze", response_model=ReviewOut)
def analyze_endpoint(review: ReviewIn):
    """Score one review. POST body: {"text": "...", "brand": "...", ...}"""
    if not (review.text or "").strip():
        raise HTTPException(status_code=400, detail="Provide non-empty 'text'.")
    return _analyze([review])[0]


@app.post("/analyze_batch", response_model=AnalyzeBatchOut)
def analyze_batch_endpoint(batch: AnalyzeBatchIn):
    """Score many reviews. POST body: {"reviews": [{"text": "..."}, ...]}"""
    if not batch.reviews:
        raise HTTPException(status_code=400, detail="'reviews' must be a non-empty list.")
    _check_batch_size(len(batch.reviews))
    return {"results": _analyze(batch.reviews)}
