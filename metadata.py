from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen

from returns.result import Failure, Result, Success, safe
from rich.console import Console
from rich.filesize import decimal
from rich.table import Table

from .civitai import authenticated_civitai_url, is_civitai_url
from .config import DownloadConfig, DownloadEntry
from .errors import DownloadError
from .hf import is_hf_url, parse_hf_resolve_url
from .paths import fallback_filename_from_url


@dataclass(frozen=True)
class FileMetadata:
    entry_index: int
    source: str
    filename: str
    revision: str
    size: int | None
    tool: str
    destinations: tuple[str, ...]


def inspect_downloads(
    config: DownloadConfig,
    headers_for_url: Callable[[str], dict[str, str]],
) -> Result[None, DownloadError]:
    metadata: list[FileMetadata] = []
    for index, entry in enumerate(config.downloads):
        result = _inspect_entry(entry, index, headers_for_url)
        match result:
            case Success(files):
                metadata.extend(files)
            case Failure(error):
                return Failure(error.at_entry(index))
    _display_metadata(metadata)
    return Success(None)


def _inspect_entry(
    entry: DownloadEntry,
    index: int,
    headers_for_url: Callable[[str], dict[str, str]],
) -> Result[tuple[FileMetadata, ...], DownloadError]:
    if entry.url is not None:
        if is_hf_url(entry.url):
            match parse_hf_resolve_url(entry.url):
                case Success(_):
                    tool = "hf CLI"
                case Failure(error):
                    return Failure(error)
        else:
            tool = "aria2"
        return _inspect_url(
            entry.url,
            entry,
            index,
            headers_for_url(entry.url),
            tool=tool,
        ).map(lambda item: (item,))
    if entry.repo is None:
        return Failure(DownloadError("entry is missing url or repo"))
    if not entry.mapping:
        return Failure(DownloadError("repository entry has no mapping to inspect"))

    inspected: list[FileMetadata] = []
    for source in entry.mapping:
        if source.endswith("/") or Path(source).suffix == "":
            repository_url = (
                f"https://huggingface.co/{entry.repo}/tree/main/{source.strip('/')}"
            )
            synthetic_entry = DownloadEntry(
                url=repository_url,
                filename=f"{source.rstrip('/')}/**",
                to=entry.mapping[source],
            )
            result = _inspect_url(
                repository_url,
                synthetic_entry,
                index,
                headers_for_url(repository_url),
                tool="hf CLI",
            )
            match result:
                case Success(item):
                    inspected.append(item)
                    continue
                case Failure(error):
                    return Failure(error)
        url = f"https://huggingface.co/{entry.repo}/resolve/main/{source.lstrip('/')}"
        synthetic_entry = DownloadEntry(
            url=url,
            filename=Path(source).name,
            to=entry.mapping[source],
        )
        result = _inspect_url(
            url,
            synthetic_entry,
            index,
            headers_for_url(url),
            tool="hf CLI",
        )
        match result:
            case Success(item):
                inspected.append(item)
            case Failure(error):
                return Failure(error)
    return Success(tuple(inspected))


def _inspect_url(
    url: str,
    entry: DownloadEntry,
    index: int,
    authenticated_headers: dict[str, str],
    tool: str,
) -> Result[FileMetadata, DownloadError]:
    anonymous = _request_metadata(url, {})
    match anonymous:
        case Success(response):
            return Success(_file_metadata(response, entry, index, tool))
        case Failure(error):
            if not _should_retry_authenticated(error, bool(authenticated_headers)):
                return Failure(error)
            if not authenticated_headers:
                return Failure(
                    DownloadError(
                        f"source requires authentication, but no credential is configured: {url}",
                        cause=error.cause,
                    ),
                )

    return _request_metadata(url, authenticated_headers).map(
        lambda response: _file_metadata(response, entry, index, tool),
    )


@dataclass(frozen=True)
class HttpMetadata:
    requested_url: str
    resolved_url: str
    content_disposition: str
    content_length: int | None


def resolve_download_filename(
    url: str,
    entry: DownloadEntry,
    index: int,
    authenticated_headers: dict[str, str],
) -> Result[str, DownloadError]:
    if entry.filename is not None:
        return Success(entry.filename)
    return _inspect_url(
        url,
        entry,
        index,
        authenticated_headers,
        tool="aria2",
    ).map(lambda metadata: metadata.filename)


def _request_metadata(
    url: str,
    headers: dict[str, str],
) -> Result[HttpMetadata, DownloadError]:
    return _request_metadata_safely(url, headers).alt(
        lambda exc: DownloadError(f"failed to inspect source URL: {url}", cause=exc),
    )


@safe
def _request_metadata_safely(url: str, headers: dict[str, str]) -> HttpMetadata:
    request_url = url
    request_headers = {"User-Agent": "vast-comfyui-downloader/1", **headers}
    civitai_token = ""
    if is_civitai_url(url):
        authorization = request_headers.pop("Authorization", "")
        civitai_token = authorization.removeprefix("Bearer ").strip()
        request_url = authenticated_civitai_url(url, civitai_token)
    try:
        request = Request(request_url, headers=request_headers, method="HEAD")
        with urlopen(request, timeout=30) as response:
            return _metadata_from_response(url, response)
    except HTTPError as exc:
        civitai_head_rejected = bool(civitai_token) and exc.code == 403
        if exc.code not in {400, 405, 501} and not civitai_head_rejected:
            raise

    if not civitai_token:
        request_headers["Range"] = "bytes=0-0"
    request = Request(request_url, headers=request_headers, method="GET")
    with urlopen(request, timeout=30) as response:
        return _metadata_from_response(url, response)


def _metadata_from_response(url: str, response: object) -> HttpMetadata:
    headers = getattr(response, "headers")
    content_length = headers.get("Content-Length")
    content_range = headers.get("Content-Range", "")
    range_match = re.search(r"/(\d+)$", content_range)
    size = int(range_match.group(1)) if range_match is not None else None
    if size is None and content_length is not None:
        size = int(content_length)
    return HttpMetadata(
        requested_url=url,
        resolved_url=str(getattr(response, "geturl")()),
        content_disposition=headers.get("Content-Disposition", ""),
        content_length=size,
    )


def _should_retry_authenticated(
    error: DownloadError,
    credentials_available: bool,
) -> bool:
    if not isinstance(error.cause, HTTPError):
        return False
    return error.cause.code in {401, 403} or (
        error.cause.code == 404 and credentials_available
    )


def _file_metadata(
    response: HttpMetadata,
    entry: DownloadEntry,
    index: int,
    tool: str,
) -> FileMetadata:
    parsed_hf = parse_hf_resolve_url(response.requested_url)
    revision = "-"
    match parsed_hf:
        case Success((_, resolved_revision, _)):
            revision = resolved_revision
        case Failure(_):
            pass

    filename = (
        entry.filename
        or _filename_from_content_disposition(response.content_disposition)
        or _filename_from_url(response.resolved_url)
        or fallback_filename_from_url(response.requested_url, index)
    )
    destinations = entry.to
    if entry.real_path is not None:
        destinations = (entry.real_path, *destinations)
    return FileMetadata(
        entry_index=index,
        source=response.requested_url,
        filename=filename,
        revision=revision,
        size=response.content_length,
        tool=tool,
        destinations=destinations,
    )


def _filename_from_content_disposition(value: str) -> str | None:
    match = re.search(
        r"filename\*?=(?:UTF-8''|\"?)([^\";]+)", value, flags=re.IGNORECASE
    )
    return unquote(match.group(1).strip()) if match is not None else None


def _filename_from_url(url: str) -> str | None:
    filename = unquote(Path(urlparse(url).path).name)
    return filename or None


def _display_metadata(files: list[FileMetadata]) -> None:
    table = Table(title="Download dry run")
    table.add_column("Entry", justify="right")
    table.add_column("File")
    table.add_column("Size", justify="right")
    table.add_column("Revision")
    table.add_column("Tool")
    table.add_column("Destination")
    table.add_column("Source")
    for item in files:
        table.add_row(
            str(item.entry_index),
            item.filename,
            decimal(item.size) if item.size is not None else "unknown",
            item.revision,
            item.tool,
            "\n".join(item.destinations),
            item.source,
        )
    Console().print(table)
