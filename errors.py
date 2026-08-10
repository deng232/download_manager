from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DownloadError(Exception):
    message: str
    entry_index: int | None = None
    cause: Exception | None = field(default=None, repr=False, compare=False)

    def at_entry(self, index: int) -> "DownloadError":
        if self.entry_index is not None:
            return self
        return DownloadError(self.message, entry_index=index, cause=self.cause)

    def __str__(self) -> str:
        prefix = (
            f"download entry {self.entry_index}: "
            if self.entry_index is not None
            else ""
        )
        cause = f": {self.cause}" if self.cause is not None else ""
        return f"{prefix}{self.message}{cause}"
