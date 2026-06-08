from __future__ import annotations

from pathlib import Path
import gc
import importlib
import json
import os
import site
from typing import Any


# Needed for compatibility between PyTorch 2.6+ and some trusted
# Pyannote/WhisperX checkpoint files.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


DEFAULT_TRANSCRIPT_BASENAME = "source"
WHISPER_BACKEND_WHISPERX = "whisperx"
WHISPER_BACKEND_FASTER_WHISPER = "faster-whisper"
WHISPER_BACKEND_AUTO = "auto"

SUPPORTED_WHISPER_BACKENDS = {
    WHISPER_BACKEND_WHISPERX,
    WHISPER_BACKEND_FASTER_WHISPER,
    "faster_whisper",
    WHISPER_BACKEND_AUTO,
}

_DLL_DIRECTORY_HANDLES: list[Any] = []


def add_nvidia_dll_paths() -> None:
    """
    Adds CUDA/cuDNN DLL directories from pip packages to PATH on Windows.
    This helps CTranslate2 / faster-whisper find GPU runtime libraries.
    """
    if os.name != "nt":
        return

    candidate_dirs: list[Path] = []

    for site_packages_dir in site.getsitepackages():
        site_packages_path = Path(site_packages_dir)

        candidate_dirs.extend(
            [
                site_packages_path / "nvidia" / "cudnn" / "bin",
                site_packages_path / "nvidia" / "cublas" / "bin",
                site_packages_path / "torch" / "lib",
            ]
        )

    for directory in candidate_dirs:
        if not directory.exists():
            continue

        directory_text = str(directory)

        if hasattr(os, "add_dll_directory"):
            _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(directory_text))

        os.environ["PATH"] = directory_text + os.pathsep + os.environ.get("PATH", "")


add_nvidia_dll_paths()


def _import_torch():
    return importlib.import_module("torch")


def resolve_device(requested_device: str = "auto") -> str:
    requested_device = (requested_device or "auto").strip().lower()

    if requested_device not in {"auto", "cuda", "cpu"}:
        raise ValueError("requested_device must be 'auto', 'cuda', or 'cpu'")

    torch = _import_torch()
    cuda_is_available = bool(torch.cuda.is_available())

    if requested_device == "auto":
        return "cuda" if cuda_is_available else "cpu"

    if requested_device == "cuda" and not cuda_is_available:
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")

    return requested_device


def resolve_compute_type(device: str, requested_compute_type: str = "auto") -> str:
    requested_compute_type = (requested_compute_type or "auto").strip().lower()

    if requested_compute_type != "auto":
        return requested_compute_type

    if device == "cuda":
        return "float16"

    return "int8"


def resolve_backend(requested_backend: str = WHISPER_BACKEND_AUTO) -> str:
    requested_backend = (requested_backend or WHISPER_BACKEND_AUTO).strip().lower()

    if requested_backend not in SUPPORTED_WHISPER_BACKENDS:
        raise ValueError(
            "requested_backend must be 'whisperx', 'faster-whisper', or 'auto'"
        )

    if requested_backend == "faster_whisper":
        return WHISPER_BACKEND_FASTER_WHISPER

    return requested_backend


def cleanup_cuda(device: str | None) -> None:
    gc.collect()

    if device != "cuda":
        return

    try:
        torch = _import_torch()
    except ImportError:
        return

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def normalize_words(aligned_segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []

    for segment_index, segment in enumerate(aligned_segments):
        for word in segment.get("words", []):
            start = word.get("start")
            end = word.get("end")
            text = (word.get("word") or "").strip()

            if start is None or end is None or not text:
                continue

            item = {
                "word": text,
                "start": float(start),
                "end": float(end),
                "segment_index": segment_index,
            }

            if word.get("score") is not None:
                item["score"] = float(word["score"])

            words.append(item)

    return words


def normalize_segments(aligned_segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []

    for index, segment in enumerate(aligned_segments):
        segments.append(
            {
                "index": index,
                "text": (segment.get("text") or "").strip(),
                "start": (
                    float(segment["start"])
                    if segment.get("start") is not None
                    else None
                ),
                "end": (
                    float(segment["end"])
                    if segment.get("end") is not None
                    else None
                ),
            }
        )

    return segments


def normalize_faster_whisper_result(raw_segments: list[Any]) -> tuple[list[dict], list[dict]]:
    segments: list[dict[str, Any]] = []
    words: list[dict[str, Any]] = []

    for segment_index, segment in enumerate(raw_segments):
        segments.append(
            {
                "index": segment_index,
                "text": (segment.text or "").strip(),
                "start": float(segment.start) if segment.start is not None else None,
                "end": float(segment.end) if segment.end is not None else None,
            }
        )

        for word in segment.words or []:
            text = (word.word or "").strip()

            if word.start is None or word.end is None or not text:
                continue

            item = {
                "word": text,
                "start": float(word.start),
                "end": float(word.end),
                "segment_index": segment_index,
            }

            probability = getattr(word, "probability", None)

            if probability is not None:
                item["score"] = float(probability)

            words.append(item)

    return segments, words


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def build_transcript_paths(
    output_dir: str | Path,
    output_basename: str = DEFAULT_TRANSCRIPT_BASENAME,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_basename = (output_basename or DEFAULT_TRANSCRIPT_BASENAME).strip()

    if not output_basename:
        raise ValueError("output_basename must not be empty")

    return {
        "words": output_dir / f"{output_basename}_words.json",
        "segments": output_dir / f"{output_basename}_segments.json",
        "full": output_dir / f"{output_basename}_transcript_full.json",
    }


def transcribe_with_whisperx(
    audio_path: Path,
    model_name: str,
    device: str,
    compute_type: str,
    batch_size: int,
    language: str | None,
) -> dict[str, Any]:
    whisperx = importlib.import_module("whisperx")

    model = None
    align_model = None

    try:
        model = whisperx.load_model(
            model_name,
            device,
            compute_type=compute_type,
        )

        audio = whisperx.load_audio(str(audio_path))

        transcribe_kwargs: dict[str, Any] = {
            "batch_size": batch_size,
        }

        if language:
            transcribe_kwargs["language"] = language

        result = model.transcribe(audio, **transcribe_kwargs)
        detected_language = result.get("language") or language

        del model
        model = None
        cleanup_cuda(device)

        if not detected_language:
            raise RuntimeError("WhisperX could not detect audio language for alignment.")

        align_model, metadata = whisperx.load_align_model(
            language_code=detected_language,
            device=device,
        )

        aligned_result = whisperx.align(
            result["segments"],
            align_model,
            metadata,
            audio,
            device,
            return_char_alignments=False,
        )

        aligned_segments = aligned_result["segments"]

        return {
            "backend": WHISPER_BACKEND_WHISPERX,
            "language": detected_language,
            "segments": normalize_segments(aligned_segments),
            "words": normalize_words(aligned_segments),
        }
    finally:
        if model is not None:
            del model

        if align_model is not None:
            del align_model

        cleanup_cuda(device)


def transcribe_with_faster_whisper(
    audio_path: Path,
    model_name: str,
    device: str,
    compute_type: str,
    language: str | None,
) -> dict[str, Any]:
    faster_whisper = importlib.import_module("faster_whisper")
    model = None

    try:
        model = faster_whisper.WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
        )

        transcribe_kwargs: dict[str, Any] = {
            "word_timestamps": True,
        }

        if language:
            transcribe_kwargs["language"] = language

        raw_segments_iter, info = model.transcribe(str(audio_path), **transcribe_kwargs)
        raw_segments = list(raw_segments_iter)

        segments, words = normalize_faster_whisper_result(raw_segments)

        return {
            "backend": WHISPER_BACKEND_FASTER_WHISPER,
            "language": getattr(info, "language", None) or language,
            "segments": segments,
            "words": words,
        }
    finally:
        if model is not None:
            del model

        cleanup_cuda(device)


def run_transcription_backend(
    audio_path: Path,
    model_name: str,
    backend: str,
    device: str,
    compute_type: str,
    batch_size: int,
    language: str | None,
) -> dict[str, Any]:
    if backend == WHISPER_BACKEND_WHISPERX:
        return transcribe_with_whisperx(
            audio_path=audio_path,
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            batch_size=batch_size,
            language=language,
        )

    if backend == WHISPER_BACKEND_FASTER_WHISPER:
        return transcribe_with_faster_whisper(
            audio_path=audio_path,
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            language=language,
        )

    try:
        return transcribe_with_whisperx(
            audio_path=audio_path,
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            batch_size=batch_size,
            language=language,
        )
    except (ImportError, OSError, RuntimeError) as exc:
        fallback_result = transcribe_with_faster_whisper(
            audio_path=audio_path,
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            language=language,
        )
        fallback_result["fallback_reason"] = str(exc)
        return fallback_result


def transcribe_audio_with_word_timestamps(
    audio_path: str | Path,
    output_dir: str | Path,
    model_name: str = "large-v3",
    device: str = "auto",
    compute_type: str = "auto",
    batch_size: int = 4,
    language: str | None = None,
    backend: str = WHISPER_BACKEND_AUTO,
    output_basename: str = DEFAULT_TRANSCRIPT_BASENAME,
) -> dict:
    audio_path = Path(audio_path)
    output_dir = Path(output_dir)

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")

    resolved_backend = resolve_backend(backend)
    resolved_device = resolve_device(device)
    resolved_compute_type = resolve_compute_type(
        device=resolved_device,
        requested_compute_type=compute_type,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    transcript_paths = build_transcript_paths(
        output_dir=output_dir,
        output_basename=output_basename,
    )

    transcription_result = run_transcription_backend(
        audio_path=audio_path,
        model_name=model_name,
        backend=resolved_backend,
        device=resolved_device,
        compute_type=resolved_compute_type,
        batch_size=batch_size,
        language=language,
    )

    segments = transcription_result["segments"]
    words = transcription_result["words"]

    full_result = {
        "audio_path": str(audio_path),
        "model_name": model_name,
        "backend": transcription_result["backend"],
        "device": resolved_device,
        "compute_type": resolved_compute_type,
        "batch_size": batch_size,
        "language": transcription_result.get("language"),
        "segments": segments,
        "words": words,
    }

    if transcription_result.get("fallback_reason"):
        full_result["fallback_reason"] = transcription_result["fallback_reason"]

    save_json(transcript_paths["words"], words)
    save_json(transcript_paths["segments"], segments)
    save_json(transcript_paths["full"], full_result)

    return {
        "status": "ok",
        "audio_path": str(audio_path),
        "model_name": model_name,
        "backend": full_result["backend"],
        "device": resolved_device,
        "compute_type": resolved_compute_type,
        "batch_size": batch_size,
        "language": full_result["language"],
        "words_count": len(words),
        "segments_count": len(segments),
        "words_json_path": str(transcript_paths["words"]),
        "segments_json_path": str(transcript_paths["segments"]),
        "full_json_path": str(transcript_paths["full"]),
    }
