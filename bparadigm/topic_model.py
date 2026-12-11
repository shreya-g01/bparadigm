"""Topic discovery with BERTopic — notebook 08 as reusable functions.

Pipeline (each step reproduces a notebook-08 cell):

    Reddit posts with sentiment (scripts/predict.py -> raw_data/reddit/reddit_sentiment.csv)
      -> add_brand_flags()      Apple / Samsung keyword flags + text length    [cell 4]
      -> build_corpus()         brand posts, >= 30 chars, exact + normalised
                                duplicate removal                              [cells 5-7]
      -> fit_topic_model()      SentenceTransformer embeddings -> UMAP -> HDBSCAN
                                -> c-TF-IDF topic words                        [cells 8-10]
      -> topic_info_frame()     one row per topic: size, auto name, top words  [cell 11]
      -> apply_topic_names()    optional curated names; None = drop topic       [cells 14-15]
      -> topic_results_frame()  dashboard contract: topic, count, example      [cell 15]
      -> save_topic_model()     safetensors + topic names                      [cell 16]

Inference on new text uses :class:`TopicAssigner` (loads the saved model).

Heavy libraries (bertopic, umap, sentence-transformers) are imported lazily,
so importing this module is cheap and the API / dashboard never need them
unless a topic model is actually used.

Topic ids are only meaningful for the fit that produced them: re-fitting
renumbers topics. Curated names (e.g. configs/topic_names_notebook08.json)
therefore belong to one specific saved model and are stored inside that
model's directory (topic_names.json).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from bparadigm.utils import get_logger

logger = get_logger(__name__)

# --- notebook 08, cell 4 ---------------------------------------------------
APPLE_PATTERN = r"\b(apple|iphone|ipad|ios|macbook|airpods)\b"
SAMSUNG_PATTERN = r"\b(samsung|galaxy|note ?\d)\b"
# --- notebook 08, cell 7 (chosen from the length table in cell 5) -----------
MIN_CHARS = 30

OUTLIER_TOPIC = -1
TOPIC_NAMES_FILENAME = "topic_names.json"
EXAMPLE_CHARS = 200
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class TopicModelUnavailable(RuntimeError):
    """Raised when no saved topic model exists or BERTopic is not installed."""


# ---------------------------------------------------------------------------
# Corpus construction
# ---------------------------------------------------------------------------

def add_brand_flags(df: pd.DataFrame, text_column: str = "text") -> pd.DataFrame:
    """Add ``len``, ``mentions_apple`` and ``mentions_samsung`` columns."""
    if text_column not in df.columns:
        raise ValueError(f"Input must contain a '{text_column}' column; got {list(df.columns)}")
    out = df.copy()
    text = out[text_column].fillna("").astype(str)
    lowered = text.str.lower()
    out["len"] = text.str.len()
    out["mentions_apple"] = lowered.str.contains(APPLE_PATTERN, regex=True)
    out["mentions_samsung"] = lowered.str.contains(SAMSUNG_PATTERN, regex=True)
    return out


def _normalised_key(text: pd.Series) -> pd.Series:
    return (text.str.lower()
                .str.replace(r"[^a-z0-9 ]", " ", regex=True)
                .str.replace(r"\s+", " ", regex=True)
                .str.strip())


def build_corpus(df: pd.DataFrame, min_chars: int = MIN_CHARS,
                 text_column: str = "text") -> pd.DataFrame:
    """Brand-mentioning, de-duplicated posts of at least ``min_chars`` characters.

    Steps (notebook 08): keep posts mentioning Apple or Samsung; drop exact
    duplicate texts; drop posts shorter than ``min_chars``; drop near
    duplicates that differ only in case / punctuation / whitespace.
    """
    if min_chars < 0:
        raise ValueError("min_chars must be >= 0")
    flagged = df if {"mentions_apple", "mentions_samsung", "len"} <= set(df.columns) \
        else add_brand_flags(df, text_column)
    brand = flagged[flagged["mentions_apple"].astype(bool) | flagged["mentions_samsung"].astype(bool)]
    corpus = (brand.drop_duplicates(subset=text_column)
                   .loc[lambda d: d["len"] >= min_chars]
                   .reset_index(drop=True))
    key = _normalised_key(corpus[text_column].fillna("").astype(str))
    corpus = corpus.loc[~key.duplicated()].reset_index(drop=True)
    logger.info("Corpus: %d input posts -> %d brand posts -> %d documents",
                len(df), len(brand), len(corpus))
    return corpus


# ---------------------------------------------------------------------------
# Model configuration and fitting
# ---------------------------------------------------------------------------

@dataclass
class TopicModelConfig:
    """Hyper-parameters of notebook 08 (cells 8-9)."""

    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    umap_n_neighbors: int = 15
    umap_n_components: int = 5
    umap_min_dist: float = 0.0
    umap_metric: str = "cosine"
    random_state: int = 42
    vectorizer_stop_words: str | None = "english"
    vectorizer_min_df: int = 3
    vectorizer_ngram_range: tuple[int, int] = (1, 2)
    min_topic_size: int = 15
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TopicModelConfig":
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown topic-model settings: {sorted(unknown)}")
        values = dict(data)
        if "vectorizer_ngram_range" in values:
            values["vectorizer_ngram_range"] = tuple(values["vectorizer_ngram_range"])
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["vectorizer_ngram_range"] = list(self.vectorizer_ngram_range)
        return d


def _require_bertopic():
    try:
        from bertopic import BERTopic
    except ImportError as exc:
        raise TopicModelUnavailable(
            "BERTopic is not installed. Install the ML extras: pip install -r requirements_ml.txt"
        ) from exc
    return BERTopic


def build_topic_model(config: TopicModelConfig, embedding_model: Any = None):
    """Construct (unfitted) BERTopic exactly as notebook 08 does.

    ``embedding_model`` may be any object BERTopic accepts (a
    SentenceTransformer, a model name, or a scikit-learn pipeline). When
    None, ``config.embedding_model`` (a Sentence-Transformers model name) is
    used; the first use downloads it (~90 MB for all-MiniLM-L6-v2).
    """
    BERTopic = _require_bertopic()
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    umap_kwargs = dict(n_neighbors=config.umap_n_neighbors,
                       n_components=config.umap_n_components,
                       min_dist=config.umap_min_dist,
                       metric=config.umap_metric,
                       random_state=config.random_state)
    # umap-learn >= 0.6 changes its default layout algorithm; notebook 08 ran
    # on 0.5.x, so keep the 0.5 behaviour where the option exists.
    import inspect

    if "compatibility_layout" in inspect.signature(UMAP.__init__).parameters:
        umap_kwargs["compatibility_layout"] = True
    umap_model = UMAP(**umap_kwargs)
    vectorizer = CountVectorizer(stop_words=config.vectorizer_stop_words,
                                 min_df=config.vectorizer_min_df,
                                 ngram_range=tuple(config.vectorizer_ngram_range))
    return BERTopic(embedding_model=embedding_model or config.embedding_model,
                    umap_model=umap_model,
                    vectorizer_model=vectorizer,
                    min_topic_size=config.min_topic_size,
                    **config.extra)


def fit_topic_model(docs: list[str], config: TopicModelConfig | None = None, *,
                    topic_model: Any = None, embedding_model: Any = None,
                    embeddings: Any = None):
    """Fit BERTopic on ``docs``; returns ``(model, topics)``.

    Pass ``topic_model`` to fit a pre-built instance, or ``embeddings`` to
    reuse pre-computed document embeddings.
    """
    docs = [str(d) for d in docs]
    if not docs:
        raise ValueError("No documents to model.")
    config = config or TopicModelConfig()
    model = topic_model or build_topic_model(config, embedding_model)
    topics, _ = model.fit_transform(docs, embeddings=embeddings)
    n_topics = len({t for t in topics if t != OUTLIER_TOPIC})
    n_outliers = sum(1 for t in topics if t == OUTLIER_TOPIC)
    logger.info("Fitted %d topics; %d of %d documents are outliers (-1)",
                n_topics, n_outliers, len(docs))
    return model, list(topics)


# ---------------------------------------------------------------------------
# Topic description and naming
# ---------------------------------------------------------------------------

def _representative(model, topic_id: int) -> str:
    try:
        docs = model.get_representative_docs(topic_id) or []
    except (KeyError, TypeError):
        docs = []
    return str(docs[0])[:EXAMPLE_CHARS] if docs else ""


def topic_info_frame(model, top_n_words: int = 8) -> pd.DataFrame:
    """One row per topic: topic_id, count, auto_name, top_words, example."""
    info = model.get_topic_info()
    rows = []
    for record in info.itertuples(index=False):
        topic_id = int(record.Topic)
        words = model.get_topic(topic_id) or []
        rows.append({
            "topic_id": topic_id,
            "count": int(record.Count),
            "auto_name": str(record.Name),
            "top_words": ", ".join(w for w, _ in words[:top_n_words]),
            "example": _representative(model, topic_id),
        })
    return pd.DataFrame(rows, columns=["topic_id", "count", "auto_name", "top_words", "example"])


def load_topic_names(path: str | Path) -> dict[int, str | None]:
    """Read a {topic_id: name-or-null} JSON file. ``null`` marks a dropped topic.

    Keys starting with "_" (e.g. "_note") are documentation and ignored.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Topic-name file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must be a JSON object of topic_id -> name")
    names: dict[int, str | None] = {}
    for key, value in raw.items():
        if str(key).startswith("_"):
            continue
        try:
            topic_id = int(key)
        except ValueError as exc:
            raise ValueError(f"{path}: topic id {key!r} is not an integer") from exc
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{path}: name for topic {key} must be a string or null")
        names[topic_id] = value.strip() if isinstance(value, str) and value.strip() else None
    return names


def default_topic_names(info: pd.DataFrame) -> dict[int, str]:
    """Automatic names from BERTopic's top words (outlier topic excluded)."""
    return {int(r.topic_id): str(r.auto_name) for r in info.itertuples(index=False)
            if int(r.topic_id) != OUTLIER_TOPIC}


def validate_topic_names(names: Mapping[int, str | None], info: pd.DataFrame) -> None:
    """Fail when a name file does not match the fitted model's topic ids."""
    fitted = {int(t) for t in info["topic_id"] if int(t) != OUTLIER_TOPIC}
    unknown = set(names) - fitted
    if unknown:
        raise ValueError(
            f"Topic names refer to ids {sorted(unknown)} that this model does not have "
            f"(fitted ids: 0..{max(fitted) if fitted else -1}). Topic ids change on every "
            "fit, so names must be written for this specific model."
        )


def apply_topic_names(corpus: pd.DataFrame, topics: Iterable[int],
                      names: Mapping[int, str | None]) -> pd.DataFrame:
    """Add ``topic`` (id) and ``topic_name`` columns (NaN for outliers/dropped)."""
    topics = list(topics)
    if len(topics) != len(corpus):
        raise ValueError(f"{len(topics)} topic ids for {len(corpus)} documents")
    out = corpus.copy()
    out["topic"] = topics
    out["topic_name"] = out["topic"].map(lambda t: names.get(int(t)))
    return out


def topic_results_frame(info: pd.DataFrame, names: Mapping[int, str | None]) -> pd.DataFrame:
    """Dashboard contract (raw_data/processed/topic_results.csv): topic, count, example.

    Only named topics are kept; outliers and topics named ``None`` are dropped.
    """
    kept = info[info["topic_id"] != OUTLIER_TOPIC].copy()
    kept["topic"] = kept["topic_id"].map(lambda t: names.get(int(t)))
    kept = kept[kept["topic"].notna()]
    return kept[["topic", "count", "example"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Persistence and inference
# ---------------------------------------------------------------------------

def save_topic_model(model, model_dir: str | Path, names: Mapping[int, str | None] | None = None,
                     embedding_model_name: str | None = DEFAULT_EMBEDDING_MODEL) -> Path:
    """Save as safetensors (notebook 08, cell 16) plus topic_names.json.

    Storing the embedding model *name* (not its weights) keeps the folder
    small; loading needs that Sentence-Transformers model available locally
    or downloadable.
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(model_dir), serialization="safetensors", save_ctfidf=True,
               save_embedding_model=embedding_model_name or False)
    if names is not None:
        payload = {str(k): v for k, v in sorted(names.items())}
        (model_dir / TOPIC_NAMES_FILENAME).write_text(json.dumps(payload, indent=2),
                                                      encoding="utf-8")
    logger.info("Saved topic model to %s", model_dir)
    return model_dir


def load_topic_model(model_dir: str | Path, embedding_model: Any = None):
    """Load a saved BERTopic model. Raises TopicModelUnavailable if absent."""
    model_dir = Path(model_dir)
    if not (model_dir / "topics.json").exists():
        raise TopicModelUnavailable(
            f"No saved topic model at {model_dir}. Train one with: "
            "python scripts/run_topic_discovery.py"
        )
    BERTopic = _require_bertopic()
    if embedding_model is not None:
        return BERTopic.load(str(model_dir), embedding_model=embedding_model)
    return BERTopic.load(str(model_dir))


def load_saved_topic_names(model_dir: str | Path) -> dict[int, str | None]:
    path = Path(model_dir) / TOPIC_NAMES_FILENAME
    return load_topic_names(path) if path.exists() else {}


class TopicAssigner:
    """Assign saved-model topics to new texts (used by the API).

    Returns one dict per text: ``topic_id``, ``topic`` (name or None for
    outliers / dropped topics) and ``probability`` (None if unavailable).
    """

    def __init__(self, model, names: Mapping[int, str | None] | None = None):
        self.model = model
        self.names = dict(names or {})

    @classmethod
    def from_dir(cls, model_dir: str | Path, embedding_model: Any = None) -> "TopicAssigner":
        model = load_topic_model(model_dir, embedding_model=embedding_model)
        names = load_saved_topic_names(model_dir)
        if not names:
            names = default_topic_names(topic_info_frame(model))
        return cls(model, names)

    def assign(self, texts: list[str]) -> list[dict[str, Any]]:
        texts = [str(t) if t is not None else "" for t in texts]
        if not texts:
            return []
        topics, probs = self.model.transform(texts)
        results = []
        for i, topic_id in enumerate(topics):
            topic_id = int(topic_id)
            prob = None
            if probs is not None:
                p = probs[i]
                try:
                    prob = round(float(max(p)) if hasattr(p, "__len__") else float(p), 4)
                except (TypeError, ValueError):
                    prob = None
            results.append({
                "topic_id": topic_id,
                "topic": None if topic_id == OUTLIER_TOPIC else self.names.get(topic_id),
                "probability": prob,
            })
        return results
