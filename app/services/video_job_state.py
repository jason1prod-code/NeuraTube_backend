from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

from app.core.paths import BACKEND_DIR, OUTPUT_DIR, TEMP_DIR, UPLOADS_DIR


VIDEO_JOBS_STATE_PATH = BACKEND_DIR / "storage" / "settings" / "video_jobs.json"

JOB_KIND_PIPELINE = "pipeline"
JOB_KIND_TRANSCRIPT = "transcript"

JOB_STATUS_PENDING = "pending"
JOB_STATUS_RUNNING = "running"
JOB_STATUS_SUCCEEDED = "succeeded"
JOB_STATUS_FAILED = "failed"
JOB_STATUS_CANCELING = "canceling"
JOB_STATUS_CANCELED = "canceled"

ACTIVE_JOB_STATUSES = {
    JOB_STATUS_PENDING,
    JOB_STATUS_RUNNING,
    JOB_STATUS_CANCELING,
}

TERMINAL_JOB_STATUSES = {
    JOB_STATUS_SUCCEEDED,
    JOB_STATUS_FAILED,
    JOB_STATUS_CANCELED,
}

_JOBS_LOCK = Lock()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_jobs_state(state: Any) -> dict[str, Any]:
    if not isinstance(state, dict):
        return {
            "latest_job_id": None,
            "latest_job_ids": {},
            "jobs": {},
        }

    jobs = state.get("jobs")

    if not isinstance(jobs, dict):
        jobs = {}

    latest_job_ids = state.get("latest_job_ids")

    if not isinstance(latest_job_ids, dict):
        latest_job_ids = {}

    latest_job_id = state.get("latest_job_id")

    if latest_job_id is not None:
        latest_job_id = str(latest_job_id)

    return {
        "latest_job_id": latest_job_id,
        "latest_job_ids": latest_job_ids,
        "jobs": jobs,
    }


def load_jobs_state_unlocked() -> dict[str, Any]:
    if not VIDEO_JOBS_STATE_PATH.exists():
        return normalize_jobs_state(None)

    try:
        with VIDEO_JOBS_STATE_PATH.open("r", encoding="utf-8") as file:
            return normalize_jobs_state(json.load(file))
    except (json.JSONDecodeError, OSError):
        return normalize_jobs_state(None)


def save_jobs_state_unlocked(state: dict[str, Any]) -> None:
    VIDEO_JOBS_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)

    with VIDEO_JOBS_STATE_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            normalize_jobs_state(state),
            file,
            ensure_ascii=False,
            indent=2,
        )


def get_job_output_dir(job_id: str) -> Path:
    return OUTPUT_DIR / "jobs" / job_id


def get_job_temp_dir(job_id: str) -> Path:
    return TEMP_DIR / "jobs" / job_id


def get_job_upload_dir(job_id: str) -> Path:
    return UPLOADS_DIR / "jobs" / job_id


def create_video_job(
    kind: str,
    settings: dict[str, Any],
    original_filename: str,
) -> dict[str, Any]:
    if kind not in {JOB_KIND_PIPELINE, JOB_KIND_TRANSCRIPT}:
        raise ValueError(f"Unsupported job kind: {kind}")

    job_id = uuid4().hex
    now = utc_now_iso()
    job = {
        "id": job_id,
        "kind": kind,
        "status": JOB_STATUS_PENDING,
        "message": "Задача поставлена в очередь.",
        "created_at": now,
        "updated_at": now,
        "started_at": None,
        "finished_at": None,
        "settings": settings,
        "file": {
            "original_filename": original_filename,
            "stored_filename": None,
            "upload_path": None,
            "reaction_original_filename": None,
            "reaction_stored_filename": None,
            "reaction_upload_path": None,
            "watermark_original_filename": None,
            "watermark_stored_filename": None,
            "watermark_upload_path": None,
            "final_output_path": None,
            "final_output_paths": [],
            "final_archive_path": None,
            "transcripts_dir": None,
        },
        "download_url": None,
        "transcript_download_url": None,
        "pipeline_steps": [],
        "cancel_requested_at": None,
        "error": None,
    }

    with _JOBS_LOCK:
        state = load_jobs_state_unlocked()
        state["jobs"][job_id] = job
        state["latest_job_id"] = job_id
        state["latest_job_ids"][kind] = job_id
        save_jobs_state_unlocked(state)

    return job


def update_video_job(job_id: str, **fields: Any) -> dict[str, Any] | None:
    with _JOBS_LOCK:
        state = load_jobs_state_unlocked()
        job = state["jobs"].get(job_id)

        if not isinstance(job, dict):
            return None

        job.update(fields)
        job["updated_at"] = utc_now_iso()
        state["jobs"][job_id] = job
        save_jobs_state_unlocked(state)

    return job


def update_video_job_file(job_id: str, **fields: Any) -> dict[str, Any] | None:
    with _JOBS_LOCK:
        state = load_jobs_state_unlocked()
        job = state["jobs"].get(job_id)

        if not isinstance(job, dict):
            return None

        file_payload = job.get("file")

        if not isinstance(file_payload, dict):
            file_payload = {}

        file_payload.update(fields)
        job["file"] = file_payload
        job["updated_at"] = utc_now_iso()
        state["jobs"][job_id] = job
        save_jobs_state_unlocked(state)

    return job


def get_video_job(job_id: str) -> dict[str, Any] | None:
    with _JOBS_LOCK:
        state = load_jobs_state_unlocked()
        job = state["jobs"].get(job_id)

    return job if isinstance(job, dict) else None


def get_latest_video_job(kind: str | None = None) -> dict[str, Any] | None:
    with _JOBS_LOCK:
        state = load_jobs_state_unlocked()

        if kind:
            latest_job_id = state["latest_job_ids"].get(kind)
        else:
            latest_job_id = state.get("latest_job_id")

        job = state["jobs"].get(latest_job_id) if latest_job_id else None

    return job if isinstance(job, dict) else None


def is_video_job_cancel_requested(job_id: str) -> bool:
    job = get_video_job(job_id)

    if job is None:
        return False

    return job.get("status") in {JOB_STATUS_CANCELING, JOB_STATUS_CANCELED}


def request_video_job_cancel(job_id: str) -> dict[str, Any] | None:
    now = utc_now_iso()

    with _JOBS_LOCK:
        state = load_jobs_state_unlocked()
        job = state["jobs"].get(job_id)

        if not isinstance(job, dict):
            return None

        if job.get("status") in TERMINAL_JOB_STATUSES:
            return job

        job["status"] = JOB_STATUS_CANCELING
        job["message"] = "Остановка запрошена."
        job["cancel_requested_at"] = now
        job["updated_at"] = now
        state["jobs"][job_id] = job
        save_jobs_state_unlocked(state)

    return job


def mark_video_job_canceled(
    job_id: str,
    message: str = "Задача остановлена.",
) -> dict[str, Any] | None:
    return update_video_job(
        job_id,
        status=JOB_STATUS_CANCELED,
        message=message,
        error=None,
        finished_at=utc_now_iso(),
    )


def cancel_unfinished_jobs_on_shutdown() -> None:
    now = utc_now_iso()

    with _JOBS_LOCK:
        state = load_jobs_state_unlocked()
        has_changes = False

        for job in state["jobs"].values():
            if not isinstance(job, dict):
                continue

            if job.get("status") not in ACTIVE_JOB_STATUSES:
                continue

            job["status"] = JOB_STATUS_CANCELED
            job["message"] = "Задача остановлена при выключении backend."
            job["error"] = None
            job["finished_at"] = now
            job["updated_at"] = now
            has_changes = True

        if has_changes:
            save_jobs_state_unlocked(state)


def mark_unfinished_jobs_interrupted() -> None:
    now = utc_now_iso()

    with _JOBS_LOCK:
        state = load_jobs_state_unlocked()
        has_changes = False

        for job in state["jobs"].values():
            if not isinstance(job, dict):
                continue

            if job.get("status") not in ACTIVE_JOB_STATUSES:
                continue

            job["status"] = JOB_STATUS_FAILED
            job["message"] = "Task was interrupted by backend restart."
            job["error"] = "Backend restarted before the task finished."
            job["finished_at"] = now
            job["updated_at"] = now
            has_changes = True

        if has_changes:
            save_jobs_state_unlocked(state)
