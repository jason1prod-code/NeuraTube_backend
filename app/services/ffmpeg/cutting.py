from pathlib import Path
import subprocess


def build_video_encoder_args() -> list[str]:
    return [
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p5",
        "-rc",
        "vbr",
        "-cq",
        "18",
        "-b:v",
        "0",
        "-pix_fmt",
        "yuv420p",
    ]


def cut_video_by_time(
    input_path: str | Path,
    output_path: str | Path,
    start_seconds: float,
    end_seconds: float,
    ffmpeg_bin_path: str,
) -> dict:
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    if start_seconds < 0:
        raise ValueError("start_seconds must be >= 0")

    if end_seconds <= start_seconds:
        raise ValueError("end_seconds must be greater than start_seconds")

    duration_seconds = end_seconds - start_seconds

    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        ffmpeg_bin_path,
        "-y",
        "-ss",
        str(start_seconds),
        "-i",
        str(input_path),
        "-t",
        str(duration_seconds),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        *build_video_encoder_args(),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(output_path),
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
            "FFmpeg cut failed.\n\n"
            f"Command:\n{' '.join(command)}\n\n"
            f"STDOUT:\n{completed.stdout}\n\n"
            f"STDERR:\n{completed.stderr}"
        )

    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "start_seconds": start_seconds,
        "end_seconds": end_seconds,
        "duration_seconds": duration_seconds,
        "ffmpeg_command": command,
    }