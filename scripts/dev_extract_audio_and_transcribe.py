from __future__ import annotations

from pathlib import Path

from app.core.config import get_settings
from app.core.paths import FFMPEG_BIN_PATH, TEMP_DIR, UPLOADS_DIR
from app.services.ffmpeg.audio import extract_audio_to_wav
from app.services.whisper.transcribe import transcribe_audio_with_word_timestamps


VIDEO_EXTENSIONS = {
    ".avi",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".webm",
}

SOURCE_VIDEO_NOT_FOUND_MESSAGE = "Source video not found. Run upload pipeline first."


def find_source_video(upload_dir: Path = UPLOADS_DIR) -> Path:
    if not upload_dir.exists():
        raise FileNotFoundError(SOURCE_VIDEO_NOT_FOUND_MESSAGE)

    candidates = [
        path
        for path in upload_dir.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]

    if not candidates:
        raise FileNotFoundError(SOURCE_VIDEO_NOT_FOUND_MESSAGE)

    return sorted(candidates, key=lambda path: path.name.lower())[0]


def main() -> None:
    settings = get_settings()

    input_video_path = find_source_video()

    audio_dir = TEMP_DIR / "audio"
    transcripts_dir = TEMP_DIR / "transcripts"

    audio_path = audio_dir / "source.wav"

    print(f"Source video: {input_video_path}")
    print("Extracting source audio...")
    audio_result = extract_audio_to_wav(
        input_video_path=input_video_path,
        output_audio_path=audio_path,
        ffmpeg_bin_path=FFMPEG_BIN_PATH,
        sample_rate=16000,
    )
    print(audio_result)

    print()
    print("Transcribing source audio...")
    transcription_result = transcribe_audio_with_word_timestamps(
        audio_path=audio_path,
        output_dir=transcripts_dir,
        model_name=settings.whisper_model_name,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
        batch_size=settings.whisper_batch_size,
        language=settings.whisper_language or None,
        backend=settings.whisper_backend,
        output_basename="source",
    )
    print(transcription_result)


if __name__ == "__main__":
    main()
