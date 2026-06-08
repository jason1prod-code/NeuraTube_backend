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
        "message": "Task queued.",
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
            "final_output_path": None,
            "final_output_paths": [],
            "final_archive_path": None,
            "transcripts_dir": None,
        },
        "download_url": None,
        "transcript_download_url": None,
        "pipeline_steps": [],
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


def mark_unfinished_jobs_interrupted() -> None:
    now = utc_now_iso()

    with _JOBS_LOCK:
        state = load_jobs_state_unlocked()
        has_changes = False

        for job in state["jobs"].values():
            if not isinstance(job, dict):
                continue

            if job.get("status") not in {JOB_STATUS_PENDING, JOB_STATUS_RUNNING}:
                continue

            job["status"] = JOB_STATUS_FAILED
            job["message"] = "Task was interrupted by backend restart."
            job["error"] = "Backend restarted before the task finished."
            job["finished_at"] = now
            job["updated_at"] = now
            has_changes = True

        if has_changes:
            save_jobs_state_unlocked(state)
