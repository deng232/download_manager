from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml
from returns.result import Failure, Result, Success, safe

from .errors import DownloadError


@dataclass(frozen=True)
class DownloadEntry:
    url: str | None = None
    repo: str | None = None
    filename: str | None = None
    real_path: str | None = None
    to: tuple[str, ...] = ()
    mapping: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class DownloadConfig:
    basedir: str | None
    downloads: tuple[DownloadEntry, ...]


def _as_tuple(value: object) -> Result[tuple[str, ...], DownloadError]:
    if value is None:
        return Success(())
    if isinstance(value, str):
        return Success((value,))
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return Success(tuple(value))
    return Failure(DownloadError(f"expected string or list of strings, got {value!r}"))


def _parse_mapping(value: object) -> Result[dict[str, tuple[str, ...]], DownloadError]:
    if value is None:
        return Success({})
    if not isinstance(value, dict):
        return Failure(DownloadError("'mapping' must be an object"))

    mapping: dict[str, tuple[str, ...]] = {}
    for source, targets in value.items():
        targets_result = _as_tuple(targets)
        match targets_result:
            case Success(parsed_targets):
                mapping[str(source)] = parsed_targets
            case Failure(error):
                return Failure(error)
    return Success(mapping)


def parse_config(data: object) -> Result[DownloadConfig, DownloadError]:
    if not isinstance(data, dict):
        return Failure(DownloadError("download config must be a YAML object"))
    basedir_result = _parse_basedir(data)
    match basedir_result:
        case Success(basedir):
            pass
        case Failure(error):
            return Failure(error)

    raw_downloads = data.get("downloads", [])
    if not isinstance(raw_downloads, list):
        return Failure(DownloadError("'downloads' must be a list"))

    downloads: list[DownloadEntry] = []
    for index, item in enumerate(raw_downloads):
        entry_result = _parse_entry(item, index, basedir)
        match entry_result:
            case Success(entry):
                downloads.append(entry)
            case Failure(error):
                return Failure(error.at_entry(index))
    return Success(DownloadConfig(basedir=basedir, downloads=tuple(downloads)))


def _parse_basedir(data: dict[object, object]) -> Result[str | None, DownloadError]:
    value = data.get("basedir")
    if value is None:
        return Success(None)
    if not isinstance(value, str):
        return Failure(DownloadError("'basedir' must be an absolute path"))
    path = Path(value)
    if not path.is_absolute():
        return Failure(DownloadError("'basedir' must be an absolute path"))
    return Success(str(path))


def _parse_entry(
    value: object,
    index: int,
    basedir: str | None,
) -> Result[DownloadEntry, DownloadError]:
    if not isinstance(value, dict):
        return Failure(DownloadError("download entry must be an object"))

    to_result = _as_tuple(value.get("to"))
    mapping_result = _parse_mapping(value.get("mapping"))
    match (to_result, mapping_result):
        case (Success(targets), Success(mapping)):
            pass
        case (Failure(error), _):
            return Failure(error)
        case (_, Failure(error)):
            return Failure(error)

    raw_entry = DownloadEntry(
        url=_optional_string(value, "url"),
        repo=_optional_string(value, "repo"),
        filename=_optional_string(value, "filename"),
        real_path=_optional_string(value, "real_path"),
        to=targets,
        mapping=mapping,
    )
    validation_error = _entry_validation_error(raw_entry, index)
    if validation_error is not None:
        return Failure(validation_error)
    return _resolve_entry_destinations(raw_entry, basedir)


def _resolve_entry_destinations(
    entry: DownloadEntry,
    basedir: str | None,
) -> Result[DownloadEntry, DownloadError]:
    to_result = _resolve_destinations(entry.to, basedir)
    real_path_result = _resolve_optional_destination(entry.real_path, basedir)
    mapping_result = _resolve_mapping_destinations(entry.mapping, basedir)
    match (to_result, real_path_result, mapping_result):
        case (Success(targets), Success(real_path), Success(mapping)):
            return Success(
                DownloadEntry(
                    url=entry.url,
                    repo=entry.repo,
                    filename=entry.filename,
                    real_path=real_path,
                    to=targets,
                    mapping=mapping,
                )
            )
        case (Failure(error), _, _):
            return Failure(error)
        case (_, Failure(error), _):
            return Failure(error)
        case (_, _, Failure(error)):
            return Failure(error)
    raise AssertionError("unreachable Result variant")


def _resolve_destinations(
    values: tuple[str, ...],
    basedir: str | None,
) -> Result[tuple[str, ...], DownloadError]:
    resolved: list[str] = []
    for value in values:
        path_result = _resolve_destination(value, basedir)
        match path_result:
            case Success(path):
                resolved.append(path)
            case Failure(error):
                return Failure(error)
    return Success(tuple(resolved))


def _resolve_optional_destination(
    value: str | None,
    basedir: str | None,
) -> Result[str | None, DownloadError]:
    if value is None:
        return Success(None)
    return _resolve_destination(value, basedir)


def _resolve_mapping_destinations(
    mapping: dict[str, tuple[str, ...]],
    basedir: str | None,
) -> Result[dict[str, tuple[str, ...]], DownloadError]:
    resolved: dict[str, tuple[str, ...]] = {}
    for source, targets in mapping.items():
        targets_result = _resolve_destinations(targets, basedir)
        match targets_result:
            case Success(parsed_targets):
                resolved[source] = parsed_targets
            case Failure(error):
                return Failure(error)
    return Success(resolved)


def _resolve_destination(
    value: str,
    basedir: str | None,
) -> Result[str, DownloadError]:
    path = Path(value)
    if path.is_absolute():
        return Success(_preserve_directory_marker(path, value))
    if basedir is None:
        return Failure(
            DownloadError(
                f"relative destination path requires top-level 'basedir': {value}"
            )
        )
    return Success(_preserve_directory_marker(Path(basedir) / path, value))


def _preserve_directory_marker(path: Path, original: str) -> str:
    rendered = str(path)
    if original.endswith("/") and rendered != "/":
        return f"{rendered}/"
    return rendered


def _optional_string(value: dict[object, object], key: str) -> str | None:
    candidate = value.get(key)
    return candidate if isinstance(candidate, str) else None


def _entry_validation_error(entry: DownloadEntry, index: int) -> DownloadError | None:
    if entry.url is None and entry.repo is None:
        return DownloadError(f"download entry {index} must set 'url' or 'repo'")
    if entry.url is not None and entry.repo is not None:
        return DownloadError(
            f"download entry {index} must not set both 'url' and 'repo'"
        )
    if entry.url is not None and entry.real_path is None and len(entry.to) > 1:
        return DownloadError(
            f"url download entry {index} has multiple targets and must set 'real_path'",
        )
    if entry.url is not None and entry.real_path is None and not entry.to:
        return DownloadError(f"url download entry {index} must set 'to' or 'real_path'")
    return None


def load_config(path: Path) -> Result[DownloadConfig, DownloadError]:
    return (
        _read_yaml(path)
        .alt(
            lambda exc: DownloadError(f"failed to read {path}", cause=exc),
        )
        .bind(parse_config)
    )


@safe
def _read_yaml(path: Path) -> object:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)
