from __future__ import annotations

from rich.console import Console, RenderableType
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TaskID,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.text import Text


class DownloadOnlyColumn(ProgressColumn):
    def __init__(self, column: ProgressColumn) -> None:
        super().__init__()
        self._column = column

    def render(self, task: Task) -> RenderableType:
        if task.fields.get("pending", False):
            return Text("")
        return self._column.render(task)


class DownloadProgress:
    def __init__(self) -> None:
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            DownloadOnlyColumn(BarColumn()),
            DownloadOnlyColumn(DownloadColumn()),
            DownloadOnlyColumn(TransferSpeedColumn()),
            DownloadOnlyColumn(TimeRemainingColumn()),
            console=Console(stderr=True),
            refresh_per_second=2,
            transient=False,
        )

    def __enter__(self) -> "DownloadProgress":
        self._progress.start()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self._progress.stop()

    def add(self, filename: str, total: int) -> TaskID:
        return self._progress.add_task(
            filename,
            total=total or None,
            pending=False,
        )

    def add_pending(self, description: str) -> TaskID:
        return self._progress.add_task(
            description,
            total=None,
            pending=True,
        )

    def log(self, message: str) -> None:
        self._progress.console.print(message)

    def update(self, task_id: TaskID, completed: int, total: int) -> None:
        self._progress.update(
            task_id,
            completed=completed,
            total=total or None,
            refresh=True,
        )

    def finish(self, task_id: TaskID, total: int) -> None:
        if total > 0:
            self._progress.update(task_id, completed=total, total=total, refresh=True)
        else:
            self._progress.stop_task(task_id)

    def finish_pending(self, task_id: TaskID, description: str) -> None:
        self._progress.update(
            task_id,
            description=description,
            completed=1,
            total=1,
            refresh=True,
        )
