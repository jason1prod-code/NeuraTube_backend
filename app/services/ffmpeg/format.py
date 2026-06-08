from pathlib import Path
import subprocess

from app.core.paths import FFPROBE_BIN_PATH


VIDEO_LAYOUT_VERTICAL_CROP_CENTER = "vertical_crop_center"
VIDEO_LAYOUT_VERTICAL_BLUR_BACKGROUND = "vertical_blur_background"
VIDEO_LAYOUT_ORIGINAL_ASPECT = "original_aspect"
VIDEO_LAYOUT_VERTICAL_REACTION_SPLIT = "vertical_reaction_split"

SUPPORTED_VIDEO_LAYOUT_PRESETS = {
    VIDEO_LAYOUT_VERTICAL_CROP_CENTER,
    VIDEO_LAYOUT_VERTICAL_BLUR_BACKGROUND,
    VIDEO_LAYOUT_ORIGINAL_ASPECT,
    VIDEO_LAYOUT_VERTICAL_REACTION_SPLIT,
}

REACTION_VIDEO_LAYOUT_PRESETS = {
    VIDEO_LAYOUT_VERTICAL_REACTION_SPLIT,
}


def is_reaction_video_layout(video_layout_preset: str) -> bool:
    return video_layout_preset in REACTION_VIDEO_LAYOUT_PRESETS


def build_video_encoder_args() -> list[str]:
    """
    NVIDIA NVENC encoder.
    Использует видеокарту для финального кодирования H.264.
    """
    return [
        "-c:v",
        "h264_nvenc",

        # p1 быстрее, p7 качественнее. p5 — нормальный баланс.
        "-preset",
        "p5",

        # VBR + CQ: удобный режим качества для локального пайплайна.
        "-rc",
        "vbr",
        "-cq",
        "20",
        "-b:v",
        "0",

        "-pix_fmt",
        "yuv420p",
    ]


def build_video_filter(
    video_layout_preset: str,
    target_width: int = 1080,
    target_height: int = 1920,
) -> tuple[str, bool]:
    """
    Возвращает:
    - filter string
    - True, если нужен -filter_complex
    """

    if video_layout_preset == VIDEO_LAYOUT_VERTICAL_CROP_CENTER:
        video_filter = (
            f"scale={target_width}:{target_height}:"
            f"force_original_aspect_ratio=increase,"
            f"crop={target_width}:{target_height},"
            f"setsar=1"
        )
        return video_filter, False

    if video_layout_preset == VIDEO_LAYOUT_VERTICAL_BLUR_BACKGROUND:
        video_filter = (
            f"[0:v]"
            f"scale={target_width}:{target_height}:force_original_aspect_ratio=increase,"
            f"crop={target_width}:{target_height},"
            f"boxblur=30:1"
            f"[bg];"
            f"[0:v]"
            f"scale={target_width}:{target_height}:force_original_aspect_ratio=decrease"
            f"[fg];"
            f"[bg][fg]"
            f"overlay=(W-w)/2:(H-h)/2,"
            f"setsar=1"
            f"[v]"
        )
        return video_filter, True

    if video_layout_preset == VIDEO_LAYOUT_ORIGINAL_ASPECT:
        video_filter = "scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1"
        return video_filter, False

    if video_layout_preset == VIDEO_LAYOUT_VERTICAL_REACTION_SPLIT:
        raise ValueError(
            "vertical_reaction_split requires apply_reaction_video_layout"
        )

    raise ValueError(f"Unsupported video_layout_preset: {video_layout_preset}")


def probe_video_duration_seconds(
    input_path: str | Path,
    ffprobe_bin_path: str = FFPROBE_BIN_PATH,
) -> float:
    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    command = [
        ffprobe_bin_path,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(input_path),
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
            "FFprobe duration read failed.\n\n"
            f"Command:\n{' '.join(command)}\n\n"
            f"STDOUT:\n{completed.stdout}\n\n"
            f"STDERR:\n{completed.stderr}"
        )

    try:
        duration_seconds = float(completed.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(
            f"FFprobe returned invalid duration: {completed.stdout!r}"
        ) from exc

    if duration_seconds <= 0:
        raise RuntimeError(f"Invalid video duration: {duration_seconds}")

    return duration_seconds


def build_reaction_video_filter(
    target_width: int = 1080,
    target_height: int = 1920,
) -> str:
    reaction_height = 720
    main_height = target_height - reaction_height

    return (
        f"[0:v]"
        f"scale={target_width}:{main_height}:force_original_aspect_ratio=increase,"
        f"crop={target_width}:{main_height},setsar=1"
        f"[main];"
        f"[1:v]"
        f"scale={target_width}:{reaction_height}:force_original_aspect_ratio=increase,"
        f"crop={target_width}:{reaction_height},setsar=1"
        f"[reaction];"
        f"[main][reaction]vstack=inputs=2,setsar=1"
        f"[v]"
    )


def apply_reaction_video_layout(
    input_path: str | Path,
    reaction_input_path: str | Path,
    output_path: str | Path,
    ffmpeg_bin_path: str,
    duration_seconds: float | None = None,
    target_width: int = 1080,
    target_height: int = 1920,
) -> dict:
    input_path = Path(input_path)
    reaction_input_path = Path(reaction_input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    if not reaction_input_path.exists():
        raise FileNotFoundError(f"Reaction video not found: {reaction_input_path}")

    if duration_seconds is None:
        duration_seconds = probe_video_duration_seconds(input_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    video_filter = build_reaction_video_filter(
        target_width=target_width,
        target_height=target_height,
    )

    command = [
        ffmpeg_bin_path,
        "-y",
        "-i",
        str(input_path),
        "-stream_loop",
        "-1",
        "-i",
        str(reaction_input_path),
        "-filter_complex",
        video_filter,
        "-map",
        "[v]",
        "-map",
        "0:a?",
        "-t",
        str(duration_seconds),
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
            "FFmpeg reaction layout failed.\n\n"
            f"Command:\n{' '.join(command)}\n\n"
            f"STDOUT:\n{completed.stdout}\n\n"
            f"STDERR:\n{completed.stderr}"
        )

    return {
        "input_path": str(input_path),
        "reaction_input_path": str(reaction_input_path),
        "output_path": str(output_path),
        "video_layout_preset": VIDEO_LAYOUT_VERTICAL_REACTION_SPLIT,
        "duration_seconds": duration_seconds,
        "target_width": target_width,
        "target_height": target_height,
        "ffmpeg_command": command,
    }


def apply_video_layout(
    input_path: str | Path,
    output_path: str | Path,
    video_layout_preset: str,
    ffmpeg_bin_path: str,
    target_width: int = 1080,
    target_height: int = 1920,
) -> dict:
    input_path = Path(input_path)
    output_path = Path(output_path)

    if video_layout_preset not in SUPPORTED_VIDEO_LAYOUT_PRESETS:
        raise ValueError(f"Unsupported video_layout_preset: {video_layout_preset}")

    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    video_filter, is_complex = build_video_filter(
        video_layout_preset=video_layout_preset,
        target_width=target_width,
        target_height=target_height,
    )

    if is_complex:
        command = [
            ffmpeg_bin_path,
            "-y",
            "-i",
            str(input_path),
            "-filter_complex",
            video_filter,
            "-map",
            "[v]",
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
    else:
        command = [
            ffmpeg_bin_path,
            "-y",
            "-i",
            str(input_path),
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-vf",
            video_filter,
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
            "FFmpeg failed.\n\n"
            f"Command:\n{' '.join(command)}\n\n"
            f"STDOUT:\n{completed.stdout}\n\n"
            f"STDERR:\n{completed.stderr}"
        )

    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "video_layout_preset": video_layout_preset,
        "target_width": target_width,
        "target_height": target_height,
        "ffmpeg_command": command,
    }
