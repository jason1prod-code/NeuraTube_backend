from pathlib import Path
import subprocess

from app.core.paths import FFMPEG_BIN_PATH


DEFAULT_AUDIO_SAMPLE_RATE = 16000


def _format_command(command: list[str]) -> str:
    return " ".join(command)


def extract_audio_to_wav(
    input_video_path: str | Path,
    output_audio_path: str | Path,
    ffmpeg_bin_path: str = FFMPEG_BIN_PATH,
    sample_rate: int = DEFAULT_AUDIO_SAMPLE_RATE,
) -> dict:
    input_video_path = Path(input_video_path)
    output_audio_path = Path(output_audio_path)

    if not input_video_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_video_path}")

    if sample_rate <= 0:
        raise ValueError("sample_rate must be greater than 0")

    output_audio_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        ffmpeg_bin_path,
        "-y",
        "-i",
        str(input_video_path),

        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",

        str(output_audio_path),
    ]

    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if completed.returncode != 0:
        raise RuntimeError(
            "FFmpeg audio extraction failed. "
            "Ensure the source video has at least one audio stream.\n\n"
            f"Command:\n{_format_command(command)}\n\n"
            f"STDOUT:\n{completed.stdout}\n\n"
            f"STDERR:\n{completed.stderr}"
        )

    return {
        "input_video_path": str(input_video_path),
        "output_audio_path": str(output_audio_path),
        "sample_rate": sample_rate,
        "channels": 1,
        "codec": "pcm_s16le",
        "ffmpeg_command": command,
    }
