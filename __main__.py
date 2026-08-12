from __future__ import annotations

import argparse
import os
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, TypeVar

from dotenv import dotenv_values
from returns.result import Failure, Result, Success, safe

from .aria import AriaDownloader
from .civitai import authenticated_civitai_url, is_civitai_url
from .config import DownloadConfig, DownloadEntry, load_config
from .errors import DownloadError
from .hf import (
    configure_hf_performance,
    hf_download_file,
    hf_download_repo,
    is_hf_url,
    parse_hf_resolve_url,
)
from .links import link_or_skip, move_or_skip
from .metadata import inspect_downloads, resolve_download_filename
from .paths import MODEL_ROOT, fallback_filename_from_url, target_path
from .progress import DownloadProgress


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_CREDENTIALS = ("HF_TOKEN", "CIVITAI_TOKEN")
_T = TypeVar("_T")


def load_local_credentials() -> None:
    values = dotenv_values(PROJECT_ROOT / ".env.secret")
    for name in MODEL_CREDENTIALS:
        value = values.get(name)
        if value and not os.environ.get(name):
            os.environ[name] = value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate configuration and display remote file metadata without downloading",
    )
    args = parser.parse_args()
    load_local_credentials()

    match execute(args.config, dry_run=args.dry_run):
        case Success(_):
            return 0
        case Failure(error):
            print(error, flush=True)
            return 1
    raise AssertionError("unreachable Result variant")


def execute(config_path: Path, dry_run: bool = False) -> Result[None, DownloadError]:
    config_result = load_config(config_path)
    match config_result:
        case Success(config):
            if dry_run:
                return inspect_downloads(config, auth_headers)
        case Failure(error):
            return Failure(error)

    return (
        _initialize_runtime(config)
        .alt(
            lambda exc: DownloadError(
                "failed to initialize downloader runtime", cause=exc
            ),
        )
        .bind(run_with_aria)
    )


@safe
def _initialize_runtime(config: DownloadConfig) -> DownloadConfig:
    configure_hf_performance()
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    return config


def run_with_aria(config: DownloadConfig) -> Result[None, DownloadError]:
    aria = AriaDownloader()
    try:
        aria.__enter__()
    except Exception as exc:
        return Failure(DownloadError("failed to start aria2 RPC service", cause=exc))

    try:
        with DownloadProgress() as progress:
            return run(config, aria, progress)
    except Exception as exc:
        return Failure(
            DownloadError("unexpected downloader execution failure", cause=exc)
        )
    finally:
        aria.__exit__(None, None, None)


def run(
    config: DownloadConfig,
    aria: AriaDownloader,
    progress: DownloadProgress,
) -> Result[None, DownloadError]:
    if not config.downloads:
        return Success(None)

    progress.log(
        f"Starting {len(config.downloads)} download jobs in parallel.",
    )
    failures: list[DownloadError] = []
    with ThreadPoolExecutor(
        max_workers=len(config.downloads),
        thread_name_prefix="download",
    ) as executor:
        futures: dict[Future[Result[None, DownloadError]], int] = {
            executor.submit(_run_entry, entry, index, aria, progress): index
            for index, entry in enumerate(config.downloads)
        }
        for future in as_completed(futures):
            index = futures[future]
            result = _future_result(future, index)
            match result:
                case Success(_):
                    progress.log(f"download entry {index}: complete")
                case Failure(error):
                    failures.append(error)

    if failures:
        failures.sort(key=lambda error: error.entry_index or -1)
        return Failure(
            DownloadError(
                "parallel download job(s) failed:\n"
                + "\n".join(str(error) for error in failures),
            ),
        )
    return Success(None)


def _run_entry(
    entry: DownloadEntry,
    index: int,
    aria: AriaDownloader,
    progress: DownloadProgress,
) -> Result[None, DownloadError]:
    progress.log(f"download entry {index}: started")
    return handle_entry(entry, index, aria, progress).alt(
        lambda error: error.at_entry(index),
    )


def _future_result(
    future: Future[Result[None, DownloadError]],
    index: int,
) -> Result[None, DownloadError]:
    try:
        return future.result()
    except Exception as exc:
        return Failure(
            DownloadError(
                "unexpected parallel download failure",
                entry_index=index,
                cause=exc,
            ),
        )


def handle_entry(
    entry: DownloadEntry,
    index: int,
    aria: AriaDownloader,
    progress: DownloadProgress,
) -> Result[None, DownloadError]:
    if entry.repo is not None:
        return handle_repo_entry(entry, index, progress)
    if entry.url is None:
        return Failure(DownloadError("entry is missing url"))
    if is_hf_url(entry.url):
        return handle_hf_url_entry(entry, index, progress)
    return handle_url_entry(entry, index, aria, progress)


def handle_repo_entry(
    entry: DownloadEntry,
    index: int,
    progress: DownloadProgress,
) -> Result[None, DownloadError]:
    if entry.repo is None:
        return Failure(DownloadError("repository entry is missing repo"))
    return (
        _with_pending_progress(
            progress,
            f"entry {index}: {entry.repo}",
            lambda: _download_repo_for_mapping(entry, progress),
        )
        .bind(
            lambda snapshot: _map_repo_snapshot(snapshot, entry),
        )
        .lash(
            lambda error: _retry_incomplete_repo_snapshot(
                entry,
                error,
                index,
                progress,
            ),
        )
    )


def _with_pending_progress(
    progress: DownloadProgress,
    description: str,
    operation: Callable[[], Result[_T, DownloadError]],
) -> Result[_T, DownloadError]:
    task_id = progress.add_pending(description)
    result = operation()
    match result:
        case Success(_):
            progress.finish_pending(task_id, f"{description} [green]complete")
        case Failure(_):
            progress.finish_pending(task_id, f"{description} [red]failed")
    return result


def _download_repo_for_mapping(
    entry: DownloadEntry,
    progress: DownloadProgress,
    force_download: bool = False,
) -> Result[Path, DownloadError]:
    if entry.repo is None:
        return Failure(DownloadError("repository entry is missing repo"))
    return hf_download_repo(
        entry.repo,
        progress,
        include_patterns=_repo_include_patterns(entry),
        force_download=force_download,
    )


def _repo_include_patterns(entry: DownloadEntry) -> tuple[str, ...]:
    return tuple(_repo_include_pattern(source) for source in entry.mapping)


def _repo_include_pattern(source: str) -> str:
    normalized = source.lstrip("/")
    if normalized.endswith("/") or Path(normalized).suffix == "":
        return f"{normalized.rstrip('/')}/**"
    return normalized


def _retry_incomplete_repo_snapshot(
    entry: DownloadEntry,
    error: DownloadError,
    index: int,
    progress: DownloadProgress,
) -> Result[None, DownloadError]:
    if entry.repo is None or not isinstance(error.cause, FileNotFoundError):
        return Failure(error)
    progress.log("repository snapshot is incomplete; retrying forced download")
    return _with_pending_progress(
        progress,
        f"entry {index}: {entry.repo} (forced retry)",
        lambda: _download_repo_for_mapping(entry, progress, force_download=True),
    ).bind(
        lambda snapshot: _map_repo_snapshot(snapshot, entry),
    )


def _map_repo_snapshot(
    snapshot: Path, entry: DownloadEntry
) -> Result[None, DownloadError]:
    return _map_repo_snapshot_safely(snapshot, entry).alt(
        lambda exc: DownloadError("failed to map repository snapshot", cause=exc),
    )


@safe
def _map_repo_snapshot_safely(snapshot: Path, entry: DownloadEntry) -> None:
    for source, targets in entry.mapping.items():
        source_path = snapshot / source.lstrip("/")
        if not source_path.exists() and not source_path.is_symlink():
            raise FileNotFoundError(f"repo source does not exist: {source_path}")
        for raw_target in targets:
            final_target = target_path(raw_target, source_path.name)
            link_or_skip(source_path, final_target)


def handle_hf_url_entry(
    entry: DownloadEntry,
    index: int,
    progress: DownloadProgress,
) -> Result[None, DownloadError]:
    if entry.url is None:
        return Failure(DownloadError("Hugging Face URL entry is missing url"))

    match parse_hf_resolve_url(entry.url):
        case Success((repo, revision, filename)):
            return _with_pending_progress(
                progress,
                f"entry {index}: {Path(filename).name}",
                lambda: hf_download_file(repo, revision, filename, progress),
            ).bind(
                lambda source: map_source_to_targets(source, entry, index),
            )
        case Failure(error):
            return Failure(error)
    raise AssertionError("unreachable Result variant")


def handle_url_entry(
    entry: DownloadEntry,
    index: int,
    aria: AriaDownloader,
    progress: DownloadProgress,
) -> Result[None, DownloadError]:
    if entry.url is None:
        return Failure(DownloadError("URL entry is missing url"))
    url = entry.url
    request_url = (
        authenticated_civitai_url(url, os.environ.get("CIVITAI_TOKEN", ""))
        if is_civitai_url(url)
        else url
    )
    request_headers = {} if is_civitai_url(url) else auth_headers(url)
    return (
        resolve_download_filename(
            url,
            entry,
            index,
            auth_headers(url),
        )
        .bind(
            lambda filename: _url_output(entry, filename),
        )
        .bind(
            lambda output: aria.download(
                request_url,
                output,
                request_headers,
                display_url=url,
                progress=progress,
            ),
        )
        .bind(
            lambda source: map_source_to_targets(source, entry, index),
        )
    )


def _url_output(
    entry: DownloadEntry,
    filename: str,
) -> Result[Path, DownloadError]:
    return _url_output_safely(entry, filename).alt(
        lambda exc: DownloadError("invalid URL download target", cause=exc),
    )


@safe
def _url_output_safely(
    entry: DownloadEntry,
    filename: str,
) -> Path:
    if entry.url is None:
        raise ValueError("URL entry is missing url")
    return (
        target_path(entry.real_path, filename)
        if entry.real_path is not None
        else target_path(entry.to[0], filename)
    )


def map_source_to_targets(
    source: Path,
    entry: DownloadEntry,
    index: int,
) -> Result[None, DownloadError]:
    return _map_source_to_targets_safely(source, entry, index).alt(
        lambda exc: DownloadError("failed to map downloaded file", cause=exc),
    )


@safe
def _map_source_to_targets_safely(
    source: Path, entry: DownloadEntry, index: int
) -> None:
    filename = (
        entry.filename
        or source.name
        or fallback_filename_from_url(entry.url or "", index)
    )
    real_source = source
    if entry.real_path is not None:
        real_source = move_or_skip(source, target_path(entry.real_path, filename))

    for raw_target in entry.to:
        final_target = target_path(raw_target, filename)
        if final_target == real_source:
            continue
        link_or_skip(real_source, final_target)


def auth_headers(url: str) -> dict[str, str]:
    if "huggingface.co" in url:
        token = os.environ.get("HF_TOKEN", "")
        return {"Authorization": f"Bearer {token}"} if token else {}
    if is_civitai_url(url):
        token = os.environ.get("CIVITAI_TOKEN", "")
        return {"Authorization": f"Bearer {token}"} if token else {}
    return {}


if __name__ == "__main__":
    raise SystemExit(main())
