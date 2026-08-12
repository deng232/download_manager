from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

from huggingface_hub import hf_hub_download, snapshot_download
from returns.result import Failure, Result, Success, safe

from .errors import DownloadError
from .progress import DownloadProgress, rich_tqdm


def is_hf_url(url: str) -> bool:
    try:
        return urlparse(url).hostname == "huggingface.co"
    except ValueError:
        return False


def parse_hf_resolve_url(url: str) -> Result[tuple[str, str, str], DownloadError]:
    parsed = urlparse(url)
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 5 or parts[2] not in {"resolve", "blob"}:
        return Failure(DownloadError(f"unsupported Hugging Face URL shape: {url}"))
    repo_id = f"{parts[0]}/{parts[1]}"
    revision = parts[3]
    filename = "/".join(parts[4:])
    return Success((repo_id, revision, filename))


def configure_hf_performance() -> None:
    available = _available_memory_bytes()
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1" if available >= 60 * 1024**3 else "0"
    os.environ.setdefault("HF_HOME", "/models/.cache/huggingface")
    print(
        f"HF_XET_HIGH_PERFORMANCE={os.environ['HF_XET_HIGH_PERFORMANCE']} available_ram_bytes={available}",
        flush=True,
    )


def hf_download_repo(
    repo: str,
    progress: DownloadProgress,
    include_patterns: tuple[str, ...] = (),
    force_download: bool = False,
) -> Result[Path, DownloadError]:
    return _download_repo(repo, progress, include_patterns, force_download).alt(
        lambda exc: DownloadError(
            f"Hugging Face repository download failed: {repo}", cause=exc
        ),
    )


def hf_download_file(
    repo: str,
    revision: str,
    filename: str,
    progress: DownloadProgress,
) -> Result[Path, DownloadError]:
    return _download_file(repo, revision, filename, progress).alt(
        lambda exc: DownloadError(
            f"Hugging Face file download failed: {repo}/{filename} "
            f"(revision {revision})",
            cause=exc,
        ),
    )


@safe
def _download_repo(
    repo: str,
    progress: DownloadProgress,
    include_patterns: tuple[str, ...],
    force_download: bool,
) -> Path:
    return Path(
        snapshot_download(
            repo_id=repo,
            allow_patterns=list(include_patterns) or None,
            force_download=force_download,
            token=_hf_token(),
            tqdm_class=rich_tqdm(progress),
        )
    )


@safe
def _download_file(
    repo: str,
    revision: str,
    filename: str,
    progress: DownloadProgress,
) -> Path:
    return Path(
        hf_hub_download(
            repo_id=repo,
            filename=filename,
            revision=revision,
            token=_hf_token(),
            tqdm_class=rich_tqdm(progress),
        )
    )


def _hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or None


def _available_memory_bytes() -> int:
    proc_available = _proc_mem_available_bytes()
    cgroup_available = _cgroup_available_memory_bytes()
    if proc_available == 0:
        return cgroup_available
    if cgroup_available == 0:
        return proc_available
    return min(proc_available, cgroup_available)


def _cgroup_available_memory_bytes() -> int:
    cgroup_v2 = _cgroup_remaining_bytes(
        limit_path=Path("/sys/fs/cgroup/memory.max"),
        usage_path=Path("/sys/fs/cgroup/memory.current"),
    )
    if cgroup_v2 != 0:
        return cgroup_v2
    return _cgroup_remaining_bytes(
        limit_path=Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        usage_path=Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    )


def _cgroup_remaining_bytes(limit_path: Path, usage_path: Path) -> int:
    limit = _read_int_file(limit_path)
    usage = _read_int_file(usage_path)
    if limit is None or usage is None:
        return 0
    return max(limit - usage, 0)


def _read_int_file(path: Path) -> int | None:
    if not path.exists():
        return None
    value = path.read_text(encoding="utf-8").strip()
    if value == "max":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _proc_mem_available_bytes() -> int:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0
