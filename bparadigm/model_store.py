"""Fetch model artifacts from external storage (e.g. Hugging Face Hub).

Model files are not committed to Git. In production the API container
downloads the baseline model at startup when it is not already on disk:

    BASELINE_MODEL_URL     https URL of model.joblib, for example
                           https://huggingface.co/<user>/<repo>/resolve/<revision>/model.joblib
    BASELINE_MODEL_SHA256  required with BASELINE_MODEL_URL: hex SHA-256 of the file
    HF_TOKEN               optional bearer token for a private Hugging Face repo

Why the checksum is mandatory: model.joblib is a pickle, and loading a pickle
executes code. A pinned SHA-256 guarantees the server only ever loads the exact
file you trained and uploaded, never a modified or substituted one.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from pathlib import Path

import httpx

logger = logging.getLogger("bparadigm.model_store")

DOWNLOAD_TIMEOUT_SECONDS = 120
MAX_DOWNLOAD_BYTES = 500 * 1024 * 1024  # refuse anything absurdly large


class ModelDownloadError(RuntimeError):
    pass


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model_file(
    path: Path,
    url: str | None,
    sha256: str | None,
    token: str | None = None,
    timeout: float = DOWNLOAD_TIMEOUT_SECONDS,
) -> str:
    """Make sure ``path`` exists, downloading it from ``url`` if needed.

    Returns how the file was obtained: "local", "downloaded" or "missing"
    (no file and no URL configured). Raises ModelDownloadError when a
    download is configured but fails or does not match ``sha256``.
    """
    path = Path(path)
    expected = (sha256 or "").strip().lower() or None

    if path.exists():
        if expected and sha256_of(path) != expected:
            raise ModelDownloadError(
                f"{path} does not match BASELINE_MODEL_SHA256; refusing to load it."
            )
        return "local"

    if not url:
        return "missing"
    if not url.startswith("https://"):
        raise ModelDownloadError("BASELINE_MODEL_URL must be an https:// URL.")
    if not expected:
        raise ModelDownloadError(
            "BASELINE_MODEL_SHA256 must be set together with BASELINE_MODEL_URL "
            "(the model is a pickle; only a pinned file is loaded)."
        )

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".download-", suffix=".part")
    tmp = Path(tmp_name)
    digest = hashlib.sha256()
    received = 0
    try:
        with os.fdopen(fd, "wb") as out, httpx.stream(
            "GET", url, headers=headers, timeout=timeout, follow_redirects=True
        ) as response:
            if response.status_code != 200:
                raise ModelDownloadError(
                    f"Model download failed: HTTP {response.status_code} from {_redact(url)}"
                )
            for chunk in response.iter_bytes():
                received += len(chunk)
                if received > MAX_DOWNLOAD_BYTES:
                    raise ModelDownloadError("Model download exceeds the size limit.")
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != expected:
            raise ModelDownloadError(
                "Downloaded model does not match BASELINE_MODEL_SHA256; discarded."
            )
        os.replace(tmp, path)  # atomic: never leaves a half-written model
    except httpx.HTTPError as exc:
        raise ModelDownloadError(f"Model download failed: {type(exc).__name__}") from exc
    finally:
        tmp.unlink(missing_ok=True)

    logger.info("Downloaded model (%d bytes) to %s", received, path)
    return "downloaded"


def _redact(url: str) -> str:
    """Drop the query string, which may carry signed-URL credentials."""
    return url.split("?", 1)[0]
