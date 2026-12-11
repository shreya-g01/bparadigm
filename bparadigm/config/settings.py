"""Application settings, loaded from environment variables / .env.

All configurable runtime paths and service parameters are centralized here
so every module (API, dashboard, scripts) depends on a single source of
truth instead of reading `os.environ` directly.
"""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from bparadigm.config.paths import MODELS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    log_level: str = Field(default="INFO")

    raw_data_dir: str = Field(default=str(RAW_DATA_DIR))
    processed_data_dir: str = Field(default=str(PROCESSED_DATA_DIR))

    model_sentiment_path: str = Field(default=str(MODELS_DIR / "sentiment"))
    model_topic_model_path: str = Field(default=str(MODELS_DIR / "topic_model"))  # notebook 08 saves here
    model_topic_classifier_path: str = Field(default=str(MODELS_DIR / "topic_classifier"))
    model_roberta_path: str = Field(default=str(MODELS_DIR / "sentiment_roberta"))

    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    # Request safeguards for the public API.
    api_max_batch_size: int = Field(default=5000)
    api_max_text_chars: int = Field(default=20000)
    # Optional extra models in /analyze. Both default to off/auto so the API
    # stays light: BERTopic needs requirements_ml.txt and the embedding model
    # (all-MiniLM-L6-v2) locally; the category classifier is only used when a
    # trained one exists in models/topic_classifier/.
    api_enable_topic_model: bool = Field(default=False)
    api_enable_topic_classifier: bool = Field(default=True)

    # Baseline model in external storage (see bparadigm/model_store.py).
    baseline_model_url: str | None = Field(default=None)
    baseline_model_sha256: str | None = Field(default=None)
    hf_token: SecretStr | None = Field(default=None)

    dashboard_api_base_url: str = Field(default="http://localhost:8000")
    # Free hosting tiers cold-start in ~1 minute, so analysis waits longer
    # than the quick status checks shown while a page renders.
    dashboard_api_timeout: float = Field(default=90.0)
    dashboard_health_timeout: float = Field(default=10.0)
    dashboard_max_csv_rows: int = Field(default=5000)


@lru_cache
def get_settings() -> Settings:
    """Return a cached, process-wide Settings instance."""
    return Settings()
