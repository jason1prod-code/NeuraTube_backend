from __future__ import annotations

import os
import signal
import subprocess
from threading import Lock
from typing import Callable, Sequence


class ProcessCancelledError(RuntimeError):
    pass


_ACTIVE_PROCESSES: dict[str, set[subprocess.Popen]] = {}
_ACTIVE_PROCESSES_LOCK = Lock()


def _register_process(job_id: str | None, process: subprocess.Popen) -> None:
    if not job_id:
        return

    with _ACTIVE_PROCESSES_LOCK:
        _ACTIVE_PROCESSES.setdefault(job_id, set()).add(process)


def _unregister_process(job_id: str | None, process: subprocess.Popen) -> None:
    if not job_id:
        return

    with _ACTIVE_PROCESSES_LOCK:
        processes = _ACTIVE_PROCESSES.get(job_id)

        if processes is None:
            return

        processes.discard(process)

        if not processes:
            _ACTIVE_PROCESSES.pop(job_id, None)


def terminate_process_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return

    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return

    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except ProcessLookupError:
        return


def terminate_job_processes(job_id: str) -> None:
    with _ACTIVE_PROCESSES_LOCK:
        processes = list(_ACTIVE_PROCESSES.get(job_id, set()))

    for process in processes:
        terminate_process_tree(process)


def terminate_all_job_processes() -> None:
    with _ACTIVE_PROCESSES_LOCK:
        job_ids = list(_ACTIVE_PROCESSES.keys())

    for job_id in job_ids:
        terminate_job_processes(job_id)


def run_cancellable_command(
    command: Sequence[str],
    *,
    job_id: str | None = None,
    cancel_checker: Callable[[], bool] | None = None,
    timeout_poll_seconds: float = 0.5,
    capture_output: bool = True,
    text: bool = True,
    encoding: str = "utf-8",
    errors: str = "replace",
) -> subprocess.CompletedProcess:
    stdout_target = subprocess.PIPE if capture_output else None
    stderr_target = subprocess.PIPE if capture_output else None
    creationflags = 0
    start_new_session = False

    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        start_new_session = True

    process = subprocess.Popen(
        list(command),
        stdout=stdout_target,
        stderr=stderr_target,
        text=text,
        encoding=encoding if text else None,
        errors=errors if text else None,
        creationflags=creationflags,
        start_new_session=start_new_session,
    )
    _register_process(job_id, process)

    try:
        while True:
            if cancel_checker is not None and cancel_checker():
                terminate_process_tree(process)

                try:
                    process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    terminate_process_tree(process)

                raise ProcessCancelledError("Job was canceled.")

            try:
                stdout, stderr = process.communicate(timeout=timeout_poll_seconds)
                return subprocess.CompletedProcess(
                    args=list(command),
                    returncode=process.returncode,
                    stdout=stdout,
                    stderr=stderr,
                )
            except subprocess.TimeoutExpired:
                continue
    finally:
        _unregister_process(job_id, process)
