from __future__ import annotations

import threading
from pathlib import Path


_LINK_LOCK = threading.Lock()


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def link_or_skip(source: Path, target: Path) -> None:
    with _LINK_LOCK:
        _link_or_skip(source, target)


def _link_or_skip(source: Path, target: Path) -> None:
    try:
        real_source = source.resolve(strict=True)
    except FileNotFoundError:
        raise FileNotFoundError(f"link source does not exist: {source}")
    if not real_source.exists():
        raise FileNotFoundError(
            f"resolved link source does not exist: {source} -> {real_source}"
        )
    ensure_parent(target)
    if target.is_symlink() and not target.exists():
        print(f"replace broken symlink: {target}", flush=True)
        target.unlink()
    elif target.exists() or target.is_symlink():
        print(f"skip existing target: {target}", flush=True)
        return
    target.symlink_to(real_source)
    print(f"linked {target} -> {real_source}", flush=True)


def move_or_skip(source: Path, target: Path) -> Path:
    with _LINK_LOCK:
        ensure_parent(target)
        if source == target:
            print(f"skip move to self: {target}", flush=True)
            return target
        if target.exists() or target.is_symlink():
            print(f"skip existing file: {target}", flush=True)
            return target
        source.replace(target)
        return target
