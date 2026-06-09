from pathlib import Path
from typing import Any, Callable

from app.services.process_control import run_cancellable_command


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
    job_id: str | None = None,
    cancel_checker: Callable[[], bool] | None = None,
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
        "0:a:0?",
        *build_video_encoder_args(),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    completed = run_cancellable_command(
        command,
        job_id=job_id,
        cancel_checker=cancel_checker,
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


def escape_concat_file_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "'\\''")


def write_concat_file(segment_paths: list[Path], concat_file_path: Path) -> None:
    concat_file_path.parent.mkdir(parents=True, exist_ok=True)
    concat_file_path.write_text(
        "".join(
            f"file '{escape_concat_file_path(segment_path)}'\n"
            for segment_path in segment_paths
        ),
        encoding="utf-8",
    )


def cut_video_by_ranges(
    input_path: str | Path,
    output_path: str | Path,
    ranges: list[dict[str, float]],
    ffmpeg_bin_path: str,
    work_dir: str | Path,
    job_id: str | None = None,
    cancel_checker: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    if not ranges:
        raise ValueError("At least one trim range is required")

    if len(ranges) == 1:
        trim_range = ranges[0]
        result = cut_video_by_time(
            input_path=input_path,
            output_path=output_path,
            start_seconds=float(trim_range["start_seconds"]),
            end_seconds=float(trim_range["end_seconds"]),
            ffmpeg_bin_path=ffmpeg_bin_path,
            job_id=job_id,
            cancel_checker=cancel_checker,
        )
        result["ranges"] = ranges
        result["segments"] = [result["output_path"]]
        return result

    input_path = Path(input_path)
    output_path = Path(output_path)
    work_dir = Path(work_dir)
    segments_dir = work_dir / "segments"
    concat_file_path = work_dir / "concat.txt"

    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    segments_dir.mkdir(parents=True, exist_ok=True)

    segment_paths: list[Path] = []
    segment_results: list[dict[str, Any]] = []

    for index, trim_range in enumerate(ranges, start=1):
        start_seconds = float(trim_range["start_seconds"])
        end_seconds = float(trim_range["end_seconds"])
        segment_path = segments_dir / f"segment_{index:03d}.mp4"

        segment_result = cut_video_by_time(
            input_path=input_path,
            output_path=segment_path,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            ffmpeg_bin_path=ffmpeg_bin_path,
            job_id=job_id,
            cancel_checker=cancel_checker,
        )
        segment_paths.append(segment_path)
        segment_results.append(segment_result)

    write_concat_file(segment_paths, concat_file_path)

    command = [
        ffmpeg_bin_path,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file_path),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    completed = run_cancellable_command(
        command,
        job_id=job_id,
        cancel_checker=cancel_checker,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            "FFmpeg concat failed.\n\n"
            f"Command:\n{' '.join(command)}\n\n"
            f"STDOUT:\n{completed.stdout}\n\n"
            f"STDERR:\n{completed.stderr}"
        )

    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "ranges": ranges,
        "segments": [str(path) for path in segment_paths],
        "segment_results": segment_results,
        "concat_file_path": str(concat_file_path),
        "ffmpeg_command": command,
    }
