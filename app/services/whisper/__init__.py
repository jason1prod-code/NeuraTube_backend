from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from app.services.whisper.worker_runner import (
    transcribe_audio_with_word_timestamps_in_subprocess,
)


def extract_text_from_audio(
    *,
    audio_path: str | Path,
    output_dir: str | Path,
    model_name: str,
    device: str,
    compute_type: str,
    batch_size: int,
    language: str | None,
    backend: str,
    output_basename: str = "source",
    job_id: str | None = None,
    cancel_checker: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    return transcribe_audio_with_word_timestamps_in_subprocess(
        audio_path=audio_path,
        output_dir=output_dir,
        model_name=model_name,
        device=device,
        compute_type=compute_type,
        batch_size=batch_size,
        language=language,
        backend=backend,
        output_basename=output_basename,
        job_id=job_id,
        cancel_checker=cancel_checker,
    )
