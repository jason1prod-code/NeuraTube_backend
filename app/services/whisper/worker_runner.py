from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Callable

from app.services.process_control import run_cancellable_command


def transcribe_audio_with_word_timestamps_in_subprocess(
    *,
    audio_path: str | Path,
    output_dir: str | Path,
    model_name: str,
    device: str,
    compute_type: str,
    batch_size: int,
    language: str | None,
    backend: str,
    output_basename: str,
    job_id: str | None = None,
    cancel_checker: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    args_path = output_dir / f"{output_basename}_whisper_args.json"
    result_path = output_dir / f"{output_basename}_whisper_worker_result.json"
    args_payload = {
        "audio_path": str(audio_path),
        "output_dir": str(output_dir),
        "model_name": model_name,
        "device": device,
        "compute_type": compute_type,
        "batch_size": batch_size,
        "language": language,
        "backend": backend,
        "output_basename": output_basename,
    }

    with args_path.open("w", encoding="utf-8") as file:
        json.dump(args_payload, file, ensure_ascii=False, indent=2)

    command = [
        sys.executable,
        "-m",
        "app.services.whisper.worker",
        str(args_path),
        str(result_path),
    ]
    completed = run_cancellable_command(
        command,
        job_id=job_id,
        cancel_checker=cancel_checker,
    )

    if completed.returncode != 0:
        error_text = completed.stderr or completed.stdout or "Whisper worker failed."

        if result_path.exists():
            try:
                with result_path.open("r", encoding="utf-8") as file:
                    payload = json.load(file)

                error_text = payload.get("traceback") or payload.get("error") or error_text
            except (OSError, json.JSONDecodeError):
                pass

        raise RuntimeError(error_text)

    with result_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if not payload.get("ok"):
        raise RuntimeError(payload.get("traceback") or payload.get("error") or "Whisper worker failed.")

    result = payload.get("result")

    if not isinstance(result, dict):
        raise RuntimeError("Whisper worker returned invalid result.")

    return result
