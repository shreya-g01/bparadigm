"""Small shared helpers: logging, seeding, JSON/YAML I/O, directories.

Ported from the original ``brandparadigm`` package (``utils/`` and
``logging/``) so every training script and module uses the same
implementation instead of re-writing it.
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_configured = False


def get_logger(name: str) -> logging.Logger:
    """Return a logger using the project format and the LOG_LEVEL setting.

    The root handler is configured once; later calls only return loggers.
    If another component (e.g. uvicorn) already configured logging, its
    handlers are left untouched.
    """
    global _configured
    if not _configured:
        level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
        if not logging.getLogger().handlers:
            logging.basicConfig(level=getattr(logging, level_name, logging.INFO),
                                format=_LOG_FORMAT, stream=sys.stdout)
        _configured = True
    return logging.getLogger(name)


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and (if installed) torch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (and parents) if needed and return it as a Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(data: Any, path: str | Path, indent: int = 2) -> Path:
    """Write ``data`` as UTF-8 JSON, creating parent folders. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=indent, default=str), encoding="utf-8")
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file. Requires PyYAML (in requirements_ml.txt)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "PyYAML is required to read config files: pip install -r requirements_ml.txt"
        ) from exc
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level.")
    return data
