from __future__ import annotations

import contextlib
import subprocess
import time
from pathlib import Path

import aria2p
from returns.result import Failure, Result, Success
from rich.progress import TaskID

from .errors import DownloadError
from .progress import DownloadProgress


class AriaDownloader:
    def __init__(self, port: int = 6800) -> None:
        self.port = port
        self.process: subprocess.Popen[str] | None = None
        self.api = aria2p.API(
            aria2p.Client(host="http://localhost", port=port, secret="")
        )

    def __enter__(self) -> "AriaDownloader":
        self.process = subprocess.Popen(
            [
                "aria2c",
                "--enable-rpc=true",
                "--rpc-listen-all=false",
                f"--rpc-listen-port={self.port}",
                "--quiet=true",
            ],
            text=True,
        )
        self._wait_until_ready()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        with contextlib.suppress(Exception):
            self.api.client.shutdown()
        if self.process is not None:
            with contextlib.suppress(Exception):
                self.process.terminate()
                self.process.wait(timeout=5)

    def download(
        self,
        url: str,
        output: Path,
        headers: dict[str, str],
        display_url: str | None = None,
        progress: DownloadProgress | None = None,
    ) -> Result[Path, DownloadError]:
        safe_url = display_url or url
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.exists() or output.is_symlink():
                print(f"skip existing download: {output}", flush=True)
                return Success(output)

            options: dict[str, str | list[str]] = {
                "dir": str(output.parent),
                "out": output.name,
                "continue": "true",
                "max-tries": "5",
                "retry-wait": "5",
                "max-connection-per-server": "16",
                "split": "16",
                "min-split-size": "1M",
                "auto-file-renaming": "false",
                "allow-overwrite": "true",
            }
            if headers:
                options["header"] = [
                    f"{key}: {value}" for key, value in headers.items()
                ]

            download = self.api.add_uris([url], options=options)
            download.update()
            if progress is None:
                with DownloadProgress() as local_progress:
                    task_id = local_progress.add(
                        output.name,
                        int(download.total_length),
                    )
                    self._wait_for_download(
                        download,
                        task_id,
                        local_progress,
                        safe_url,
                    )
            else:
                task_id = progress.add(output.name, int(download.total_length))
                self._wait_for_download(download, task_id, progress, safe_url)
            return Success(output)
        except Exception as exc:
            return Failure(
                DownloadError(f"aria2 download failed: {safe_url}", cause=exc)
            )

    def _wait_for_download(
        self,
        download: aria2p.Download,
        task_id: TaskID,
        progress: DownloadProgress,
        url: str,
    ) -> None:
        while not download.is_complete:
            download.update()
            progress.update(
                task_id,
                int(download.completed_length),
                int(download.total_length),
            )
            if download.has_failed:
                raise RuntimeError(
                    download.error_message or f"aria2 download failed: {url}"
                )
            time.sleep(1)
        download.update()
        progress.finish(task_id, int(download.total_length))

    def _wait_until_ready(self) -> None:
        for _ in range(50):
            try:
                self.api.client.get_global_stat()
                return
            except Exception:
                time.sleep(0.1)
        raise RuntimeError("aria2 RPC did not become ready")
