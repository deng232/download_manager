from __future__ import annotations

from pathlib import Path
from urllib.parse import unquote, urlparse


MODEL_ROOT = Path("/models")


def model_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"destination path must be absolute: {value}")
    return path


def target_is_directory(value: str) -> bool:
    return value.endswith("/") or Path(value).suffix == ""


def fallback_filename_from_url(url: str, index: int) -> str:
    parsed = urlparse(url)
    name = unquote(Path(parsed.path).name)
    if name and "." in name:
        return name
    return f"entry-{index}.download"


def target_path(target: str, filename: str) -> Path:
    base = model_path(target)
    if target_is_directory(target):
        return base / filename
    return base
