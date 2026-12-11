"""Training-run metadata and model version tracking (continuous-learning support).

Every training script calls :func:`record_training_run` after saving a model.
It writes ``run_metadata.json`` next to the model and appends one line to the
project-wide registry ``models/registry.jsonl``, so any saved model can be
traced back to:

* the code version (Git commit, branch, uncommitted changes),
* the library versions and Python / OS it was trained with,
* the model configuration and training settings,
* the datasets used (path, size, row count, SHA-256 fingerprint),
* start / finish timestamps (UTC) and duration,
* the evaluation metrics written by the script.

This module records runs; it does not retrain anything automatically.
Retraining is always a deliberate command (see PROJECT_COMPLETION_GUIDE.md).

Pre-existing artifacts that were trained before tracking existed can be
registered with ``scripts/register_model.py``; their entries are marked
``"provenance": "registered"`` and only contain what can be read from the
artifact itself.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable

from bparadigm.paths import MODELS, PROJECT_ROOT
from bparadigm.utils import get_logger, write_json

logger = get_logger(__name__)

METADATA_FILENAME = "run_metadata.json"
REGISTRY_PATH = MODELS / "registry.jsonl"
SCHEMA_VERSION = 1

# Libraries whose versions matter for loading / reproducing models.
DEFAULT_LIBRARIES = (
    "numpy", "pandas", "scikit-learn", "joblib", "torch", "transformers",
    "tokenizers", "datasets", "accelerate", "bertopic", "umap-learn",
    "hdbscan", "sentence-transformers",
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).isoformat(timespec="seconds")


def _git(*args: str, cwd: Path = PROJECT_ROOT) -> str | None:
    try:
        result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                                check=True, timeout=5)
    except (subprocess.SubprocessError, OSError):
        return None
    return result.stdout.strip()


def get_code_version(cwd: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Git commit, branch and whether there are uncommitted changes.

    Never raises: outside a Git checkout (e.g. an unzipped copy) the fields
    are None and ``in_git_repository`` is False.
    """
    commit = _git("rev-parse", "HEAD", cwd=cwd)
    if commit is None:
        return {"in_git_repository": False, "commit": None, "branch": None,
                "uncommitted_changes": None}
    status = _git("status", "--porcelain", cwd=cwd)
    return {
        "in_git_repository": True,
        "commit": commit,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD", cwd=cwd),
        "uncommitted_changes": bool(status) if status is not None else None,
    }


def get_library_versions(packages: Iterable[str] = DEFAULT_LIBRARIES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in packages:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def get_environment() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def describe_dataset(path: str | Path, role: str, rows: int | None = None,
                     **extra: Any) -> dict[str, Any]:
    """Fingerprint a dataset file used in a run.

    ``rows`` is the number of rows actually used (after filtering/sampling);
    the file hash identifies exactly which version of the file was read.
    """
    path = Path(path)
    info: dict[str, Any] = {"role": role, "path": _relative(path), "exists": path.exists()}
    if path.exists() and path.is_file():
        info.update(size_bytes=path.stat().st_size, sha256=file_sha256(path))
    if rows is not None:
        info["rows_used"] = int(rows)
    info.update(extra)
    return info


def describe_artifacts(model_dir: str | Path) -> list[dict[str, Any]]:
    """List the files saved in a model directory, with sizes and hashes."""
    model_dir = Path(model_dir)
    if model_dir.is_file():
        files = [model_dir]
    else:
        files = sorted(p for p in model_dir.rglob("*") if p.is_file()
                       and p.name != METADATA_FILENAME and "checkpoints" not in p.parts)
    return [{"path": _relative(p), "size_bytes": p.stat().st_size, "sha256": file_sha256(p)}
            for p in files]


def make_version_id(model_name: str, finished_at: datetime) -> str:
    return f"{model_name}-{finished_at.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"


def build_run_metadata(
    *,
    model_name: str,
    model_type: str,
    model_dir: str | Path,
    model_config: dict[str, Any],
    training_settings: dict[str, Any],
    datasets: list[dict[str, Any]],
    started_at: datetime,
    finished_at: datetime,
    metrics: dict[str, Any] | None = None,
    libraries: Iterable[str] = DEFAULT_LIBRARIES,
    notes: str | None = None,
    provenance: str = "trained",
) -> dict[str, Any]:
    """Assemble the metadata dict for one training run (pure; writes nothing)."""
    if finished_at < started_at:
        raise ValueError("finished_at is earlier than started_at")
    if not model_name or not model_type:
        raise ValueError("model_name and model_type are required")
    return {
        "schema_version": SCHEMA_VERSION,
        "version_id": make_version_id(model_name, finished_at),
        "provenance": provenance,
        "model_name": model_name,
        "model_type": model_type,
        "model_dir": _relative(Path(model_dir)),
        "timestamps": {
            "started_at": _iso(started_at),
            "finished_at": _iso(finished_at),
            "duration_seconds": round((finished_at - started_at).total_seconds(), 2),
        },
        "code_version": get_code_version(),
        "library_versions": get_library_versions(libraries),
        "environment": get_environment(),
        "model_config": model_config,
        "training_settings": training_settings,
        "datasets": datasets,
        "metrics": metrics or {},
        "artifacts": describe_artifacts(model_dir) if Path(model_dir).exists() else [],
        "notes": notes,
    }


_DEFAULT = object()


def write_run_metadata(metadata: dict[str, Any], model_dir: str | Path,
                       registry_path: Any = _DEFAULT) -> Path:
    """Write run_metadata.json next to the model and append to the registry.

    For a single-file model (e.g. model.joblib) the metadata goes into the
    file's directory. ``registry_path=None`` skips the registry; the default
    is the module-level REGISTRY_PATH (models/registry.jsonl).
    """
    if registry_path is _DEFAULT:
        registry_path = REGISTRY_PATH
    model_dir = Path(model_dir)
    target_dir = model_dir.parent if model_dir.suffix else model_dir
    path = write_json(metadata, target_dir / METADATA_FILENAME)
    if registry_path is not None:
        registry_path = Path(registry_path)
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {k: metadata[k] for k in ("version_id", "model_name", "model_type",
                                          "model_dir", "provenance")}
        entry["finished_at"] = metadata["timestamps"]["finished_at"]
        entry["commit"] = metadata["code_version"]["commit"]
        entry["metrics"] = metadata.get("metrics", {})
        with open(registry_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
    logger.info("Recorded run %s -> %s", metadata["version_id"], path)
    return path


def record_training_run(**kwargs: Any) -> dict[str, Any]:
    """build_run_metadata() + write_run_metadata(); returns the metadata.

    Accepts every build_run_metadata() keyword plus ``registry_path``.
    """
    registry_path = kwargs.pop("registry_path", _DEFAULT)
    metadata = build_run_metadata(**kwargs)
    write_run_metadata(metadata, kwargs["model_dir"], registry_path=registry_path)
    return metadata


def load_run_metadata(model_dir: str | Path) -> dict[str, Any] | None:
    """Return the run_metadata.json for a model directory (or file), or None."""
    model_dir = Path(model_dir)
    target_dir = model_dir.parent if model_dir.suffix else model_dir
    path = target_dir / METADATA_FILENAME
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        logger.warning("Ignoring unreadable %s", path)
        return None


def list_registered_runs(registry_path: str | Path | None = None,
                         model_name: str | None = None) -> list[dict[str, Any]]:
    """All registry entries (oldest first), optionally for one model name.

    Corrupt lines are skipped with a warning rather than failing the caller.
    """
    registry_path = Path(registry_path) if registry_path is not None else REGISTRY_PATH
    if not registry_path.exists():
        return []
    runs = []
    for n, line in enumerate(registry_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            logger.warning("Skipping corrupt line %d in %s", n, registry_path)
            continue
        if model_name is None or entry.get("model_name") == model_name:
            runs.append(entry)
    return runs


def latest_run(model_name: str, registry_path: str | Path | None = None) -> dict | None:
    runs = list_registered_runs(registry_path, model_name)
    return runs[-1] if runs else None
