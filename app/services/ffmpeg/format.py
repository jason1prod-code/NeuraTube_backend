from pathlib import Path
import random
import subprocess
from typing import Callable
from dataclasses import asdict, dataclass

from PIL import Image, ImageDraw, ImageFont

from app.core.paths import FFPROBE_BIN_PATH
from app.services.process_control import run_cancellable_command


VIDEO_LAYOUT_VERTICAL_CROP_CENTER = "vertical_crop_center"
VIDEO_LAYOUT_VERTICAL_BLUR_BACKGROUND = "vertical_blur_background"
VIDEO_LAYOUT_ORIGINAL_ASPECT = "original_aspect"
VIDEO_LAYOUT_VERTICAL_REACTION_SPLIT = "vertical_reaction_split"
VIDEO_LAYOUT_VERTICAL_REACTION_WIDE_SPLIT = "vertical_reaction_wide_split"
VIDEO_LAYOUT_VERTICAL_REACTION_WIDE_TEXT_SPLIT = "vertical_reaction_wide_text_split"
VIDEO_LAYOUT_VERTICAL_REACTION_WIDE_TEXT_MAIN_SPLIT = (
    "vertical_reaction_wide_text_main_split"
)

SUPPORTED_VIDEO_LAYOUT_PRESETS = {
    VIDEO_LAYOUT_VERTICAL_CROP_CENTER,
    VIDEO_LAYOUT_VERTICAL_BLUR_BACKGROUND,
    VIDEO_LAYOUT_ORIGINAL_ASPECT,
    VIDEO_LAYOUT_VERTICAL_REACTION_SPLIT,
    VIDEO_LAYOUT_VERTICAL_REACTION_WIDE_SPLIT,
    VIDEO_LAYOUT_VERTICAL_REACTION_WIDE_TEXT_SPLIT,
    VIDEO_LAYOUT_VERTICAL_REACTION_WIDE_TEXT_MAIN_SPLIT,
}

REACTION_VIDEO_LAYOUT_PRESETS = {
    VIDEO_LAYOUT_VERTICAL_REACTION_SPLIT,
    VIDEO_LAYOUT_VERTICAL_REACTION_WIDE_SPLIT,
    VIDEO_LAYOUT_VERTICAL_REACTION_WIDE_TEXT_SPLIT,
    VIDEO_LAYOUT_VERTICAL_REACTION_WIDE_TEXT_MAIN_SPLIT,
}

REACTION_TEXT_VIDEO_LAYOUT_PRESETS = {
    VIDEO_LAYOUT_VERTICAL_REACTION_WIDE_TEXT_SPLIT,
    VIDEO_LAYOUT_VERTICAL_REACTION_WIDE_TEXT_MAIN_SPLIT,
}


BACKEND_DIR = Path(__file__).resolve().parents[3]
PROJECT_FONTS_DIR = BACKEND_DIR / "fonts"
WINDOWS_FONTS_DIR = Path("C:/Windows/Fonts")

FONT_STYLE_REGULAR = "regular"
FONT_STYLE_BOLD = "bold"
FONT_STYLE_UPPERCASE = "uppercase"
FONT_STYLE_POP = "subtitle_pop"

_FONT_CACHE: dict[tuple[str, int, str], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

WATERMARK_POSITIONS = {
    "top_left",
    "top_right",
    "bottom_left",
    "bottom_right",
}


@dataclass(frozen=True)
class FrameHeadlineStyle:
    font_family: str = "Arial"
    font_style: str = FONT_STYLE_BOLD
    font_color: str = "#ffffff"
    font_size: int = 58
    outline_enabled: bool = False
    outline_color: str = "#000000"
    outline_width: int = 0


@dataclass(frozen=True)
class VideoEffectsSettings:
    mirror_enabled: bool = False
    grain_enabled: bool = False
    grain_strength_percent: int = 0
    speed_variation_enabled: bool = False
    speed_variation_strength_percent: int = 0
    watermark_enabled: bool = False
    watermark_size_percent: int = 14
    watermark_position: str = "top_right"
    watermark_opacity_percent: int = 0
    watermark_remove_background_enabled: bool = False
    watermark_background_color: str = "#ffffff"
    watermark_background_similarity_percent: int = 12


def is_reaction_video_layout(video_layout_preset: str) -> bool:
    return video_layout_preset in REACTION_VIDEO_LAYOUT_PRESETS


def is_reaction_text_video_layout(video_layout_preset: str) -> bool:
    return video_layout_preset in REACTION_TEXT_VIDEO_LAYOUT_PRESETS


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

    if video_layout_preset in REACTION_VIDEO_LAYOUT_PRESETS:
        raise ValueError(
            f"{video_layout_preset} requires apply_reaction_video_layout"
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


def probe_video_dimensions(
    input_path: str | Path,
    ffprobe_bin_path: str = FFPROBE_BIN_PATH,
) -> tuple[int, int]:
    input_path = Path(input_path)

    command = [
        ffprobe_bin_path,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "csv=p=0:s=x",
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
            "FFprobe dimensions read failed.\n\n"
            f"Command:\n{' '.join(command)}\n\n"
            f"STDOUT:\n{completed.stdout}\n\n"
            f"STDERR:\n{completed.stderr}"
        )

    try:
        raw_dimensions = completed.stdout.strip().splitlines()[0]
        width_raw, height_raw = raw_dimensions.split("x", 1)
        width = int(width_raw)
        height = int(height_raw)
    except (IndexError, ValueError) as exc:
        raise RuntimeError(
            f"FFprobe returned invalid dimensions: {completed.stdout!r}"
        ) from exc

    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video dimensions: {width}x{height}")

    return width, height


def video_has_audio_stream(
    input_path: str | Path,
    ffprobe_bin_path: str = FFPROBE_BIN_PATH,
) -> bool:
    command = [
        ffprobe_bin_path,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=index",
        "-of",
        "csv=p=0",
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
        return False

    return bool(completed.stdout.strip())


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    value = hex_color.strip()

    if not value.startswith("#") or len(value) != 7:
        raise ValueError(f"Invalid HEX color: {hex_color}")

    return (
        int(value[1:3], 16),
        int(value[3:5], 16),
        int(value[5:7], 16),
    )


def headline_style_is_bold(style: FrameHeadlineStyle) -> bool:
    return style.font_style in {
        FONT_STYLE_BOLD,
        FONT_STYLE_UPPERCASE,
        FONT_STYLE_POP,
    }


def headline_text_for_style(text: str, style: FrameHeadlineStyle) -> str:
    text = " ".join(text.split())

    if style.font_style in {FONT_STYLE_UPPERCASE, FONT_STYLE_POP}:
        return text.upper()

    return text


def get_default_font_filenames(style: FrameHeadlineStyle) -> list[str]:
    bold = headline_style_is_bold(style)
    mapping = {
        "Arial": ("arialbd.ttf", "arial.ttf"),
        "Arial Black": ("ariblk.ttf", "ariblk.ttf"),
        "Impact": ("impact.ttf", "impact.ttf"),
        "Segoe UI": ("segoeuib.ttf", "segoeui.ttf"),
        "Tahoma": ("tahomabd.ttf", "tahoma.ttf"),
        "Verdana": ("verdanab.ttf", "verdana.ttf"),
        "Trebuchet MS": ("trebucbd.ttf", "trebuc.ttf"),
        "Georgia": ("georgiab.ttf", "georgia.ttf"),
        "Times New Roman": ("timesbd.ttf", "times.ttf"),
        "Courier New": ("courbd.ttf", "cour.ttf"),
    }

    bold_filename, regular_filename = mapping.get(
        style.font_family,
        ("arialbd.ttf", "arial.ttf"),
    )

    return [bold_filename if bold else regular_filename, regular_filename]


def resolve_headline_font_path(style: FrameHeadlineStyle) -> Path | None:
    for filename in get_default_font_filenames(style):
        project_font_path = PROJECT_FONTS_DIR / filename

        if project_font_path.exists():
            return project_font_path

        windows_font_path = WINDOWS_FONTS_DIR / filename

        if windows_font_path.exists():
            return windows_font_path

    return None


def get_headline_font(
    style: FrameHeadlineStyle,
    font_size: int | None = None,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    resolved_size = int(font_size or style.font_size)
    cache_key = (style.font_family, resolved_size, style.font_style)

    if cache_key in _FONT_CACHE:
        return _FONT_CACHE[cache_key]

    font_path = resolve_headline_font_path(style)

    try:
        if font_path is not None:
            font = ImageFont.truetype(str(font_path), resolved_size)
        else:
            font = ImageFont.truetype(style.font_family, resolved_size)
    except OSError:
        font = ImageFont.load_default()

    _FONT_CACHE[cache_key] = font
    return font


def text_bbox_size(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    stroke_width: int = 0,
) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def wrap_text_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    stroke_width: int = 0,
) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current_line = ""

    for word in words:
        candidate = f"{current_line} {word}".strip()
        candidate_width, _ = text_bbox_size(
            draw=draw,
            text=candidate,
            font=font,
            stroke_width=stroke_width,
        )

        if candidate_width <= max_width or not current_line:
            current_line = candidate
            continue

        lines.append(current_line)
        current_line = word

    if current_line:
        lines.append(current_line)

    return lines or [""]


def build_headline_text_image(
    text: str,
    style: FrameHeadlineStyle,
    output_path: str | Path,
    width: int,
    height: int,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    image = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(image)
    display_text = headline_text_for_style(text=text, style=style)
    padding_x = 48
    padding_y = 34
    max_text_width = width - padding_x * 2
    max_text_height = height - padding_y * 2
    stroke_width = style.outline_width if style.outline_enabled else 0
    selected_font = get_headline_font(style)
    selected_lines: list[str] = []
    selected_spacing = 8

    for font_size in range(style.font_size, 23, -2):
        font = get_headline_font(style, font_size=font_size)
        spacing = max(6, int(font_size * 0.18))
        lines = wrap_text_to_width(
            draw=draw,
            text=display_text,
            font=font,
            max_width=max_text_width,
            stroke_width=stroke_width,
        )
        multiline_text = "\n".join(lines)
        bbox = draw.multiline_textbbox(
            (0, 0),
            multiline_text,
            font=font,
            spacing=spacing,
            stroke_width=stroke_width,
            align="center",
        )
        text_height = int(bbox[3] - bbox[1])

        selected_font = font
        selected_lines = lines
        selected_spacing = spacing

        if text_height <= max_text_height:
            break

    multiline_text = "\n".join(selected_lines)
    bbox = draw.multiline_textbbox(
        (0, 0),
        multiline_text,
        font=selected_font,
        spacing=selected_spacing,
        stroke_width=stroke_width,
        align="center",
    )
    text_width = int(bbox[2] - bbox[0])
    text_height = int(bbox[3] - bbox[1])
    text_x = (width - text_width) / 2 - bbox[0]
    text_y = (height - text_height) / 2 - bbox[1]
    text_y_shift = int(height * 0.08)
    max_text_y = height - padding_y - text_height - bbox[1]
    text_y = min(text_y + text_y_shift, max_text_y)

    draw.multiline_text(
        (text_x, text_y),
        multiline_text,
        font=selected_font,
        fill=hex_to_rgb(style.font_color),
        spacing=selected_spacing,
        align="center",
        stroke_width=stroke_width,
        stroke_fill=hex_to_rgb(style.outline_color),
    )
    image.save(output_path)

    return output_path


def build_reaction_video_filter(
    video_layout_preset: str = VIDEO_LAYOUT_VERTICAL_REACTION_SPLIT,
    target_width: int = 1080,
    target_height: int = 1920,
) -> str:
    reaction_height = 720
    main_height = target_height - reaction_height
    preserve_main_aspect = video_layout_preset == VIDEO_LAYOUT_VERTICAL_REACTION_WIDE_SPLIT
    main_filter = (
        f"scale={target_width}:{main_height}:force_original_aspect_ratio=decrease,"
        f"pad={target_width}:{main_height}:(ow-iw)/2:(oh-ih):black,setsar=1"
        if preserve_main_aspect
        else (
            f"scale={target_width}:{main_height}:force_original_aspect_ratio=increase,"
            f"crop={target_width}:{main_height},setsar=1"
        )
    )

    return (
        f"[0:v]"
        f"{main_filter}"
        f"[main];"
        f"[1:v]"
        f"scale={target_width}:{reaction_height}:force_original_aspect_ratio=increase,"
        f"crop={target_width}:{reaction_height},setsar=1"
        f"[reaction];"
        f"[main][reaction]vstack=inputs=2,setsar=1"
        f"[v]"
    )


def build_reaction_text_video_filter(
    video_layout_preset: str = VIDEO_LAYOUT_VERTICAL_REACTION_WIDE_TEXT_SPLIT,
    target_width: int = 1080,
    target_height: int = 1920,
) -> str:
    if video_layout_preset == VIDEO_LAYOUT_VERTICAL_REACTION_WIDE_TEXT_MAIN_SPLIT:
        text_height = 500
        main_height = 860
        main_pad_y = "(oh-ih)"
    else:
        text_height = 500
        main_height = 608
        main_pad_y = "(oh-ih)/2"

    reaction_height = target_height - text_height - main_height

    return (
        f"[2:v]scale={target_width}:{text_height},setsar=1[top];"
        f"[0:v]"
        f"scale={target_width}:{main_height}:force_original_aspect_ratio=decrease,"
        f"pad={target_width}:{main_height}:(ow-iw)/2:{main_pad_y}:black,setsar=1"
        f"[main];"
        f"[1:v]"
        f"scale={target_width}:{reaction_height}:force_original_aspect_ratio=increase,"
        f"crop={target_width}:{reaction_height},setsar=1"
        f"[reaction];"
        f"[top][main][reaction]vstack=inputs=3,setsar=1"
        f"[v]"
    )


def apply_reaction_video_layout(
    input_path: str | Path,
    reaction_input_path: str | Path,
    output_path: str | Path,
    ffmpeg_bin_path: str,
    video_layout_preset: str = VIDEO_LAYOUT_VERTICAL_REACTION_SPLIT,
    duration_seconds: float | None = None,
    target_width: int = 1080,
    target_height: int = 1920,
    job_id: str | None = None,
    cancel_checker: Callable[[], bool] | None = None,
    headline_text: str | None = None,
    headline_style: FrameHeadlineStyle | None = None,
    work_dir: str | Path | None = None,
) -> dict:
    input_path = Path(input_path)
    reaction_input_path = Path(reaction_input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    if not reaction_input_path.exists():
        raise FileNotFoundError(f"Reaction video not found: {reaction_input_path}")

    if video_layout_preset not in REACTION_VIDEO_LAYOUT_PRESETS:
        raise ValueError(f"Unsupported reaction video_layout_preset: {video_layout_preset}")

    if duration_seconds is None:
        duration_seconds = probe_video_duration_seconds(input_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    headline_image_path: Path | None = None

    if is_reaction_text_video_layout(video_layout_preset):
        if not headline_text or not headline_text.strip():
            raise ValueError("headline_text is required for selected layout.")

        if headline_style is None:
            raise ValueError("headline_style is required for selected layout.")

        if work_dir is None:
            work_dir = output_path.parent

        headline_image_path = build_headline_text_image(
            text=headline_text,
            style=headline_style,
            output_path=Path(work_dir) / f"{output_path.stem}_headline.png",
            width=target_width,
            height=500,
        )
        video_filter = build_reaction_text_video_filter(
            video_layout_preset=video_layout_preset,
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
            "-loop",
            "1",
            "-i",
            str(headline_image_path),
            "-filter_complex",
            video_filter,
            "-map",
            "[v]",
            "-map",
            "0:a:0?",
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
    else:
        video_filter = build_reaction_video_filter(
            video_layout_preset=video_layout_preset,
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
            "0:a:0?",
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

    completed = run_cancellable_command(
        command,
        job_id=job_id,
        cancel_checker=cancel_checker,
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
        "video_layout_preset": video_layout_preset,
        "duration_seconds": duration_seconds,
        "target_width": target_width,
        "target_height": target_height,
        "headline_image_path": str(headline_image_path) if headline_image_path else None,
        "headline_style": asdict(headline_style) if headline_style else None,
        "ffmpeg_command": command,
    }


def has_enabled_video_effects(settings: VideoEffectsSettings) -> bool:
    return (
        settings.mirror_enabled
        or (settings.grain_enabled and settings.grain_strength_percent > 0)
        or (
            settings.speed_variation_enabled
            and settings.speed_variation_strength_percent > 0
        )
        or settings.watermark_enabled
    )


def build_watermark_overlay_position(position: str, margin: int = 32) -> tuple[str, str]:
    if position == "top_left":
        return str(margin), str(margin)

    if position == "top_right":
        return f"W-w-{margin}", str(margin)

    if position == "bottom_left":
        return str(margin), f"H-h-{margin}"

    return f"W-w-{margin}", f"H-h-{margin}"


def build_ffmpeg_color(value: str) -> str:
    color = str(value or "#ffffff").strip()

    if color.startswith("#"):
        color = color[1:]

    if len(color) != 6 or any(char not in "0123456789abcdefABCDEF" for char in color):
        color = "ffffff"

    return f"0x{color.lower()}"


def build_speed_variation_segments(
    duration_seconds: float,
    strength_percent: int,
    seed: str,
) -> list[tuple[float, float, float]]:
    normalized_strength = min(100, max(0, int(strength_percent)))

    if normalized_strength <= 0:
        return []

    segment_duration = max(2.5, duration_seconds / 120)
    amplitude = 0.025 + normalized_strength * 0.00225
    rng = random.Random(seed)
    segments: list[tuple[float, float, float]] = []
    start_seconds = 0.0
    index = 0

    while start_seconds < duration_seconds:
        end_seconds = min(duration_seconds, start_seconds + segment_duration)

        if end_seconds - start_seconds < 0.05:
            break

        direction = 1 if index % 2 == 0 else -1

        if rng.random() > 0.5:
            direction *= -1

        offset = amplitude * rng.uniform(0.45, 1.0)
        speed = 1.0 + direction * offset
        speed = min(1.35, max(0.65, speed))
        segments.append((start_seconds, end_seconds, speed))
        start_seconds = end_seconds
        index += 1

    return segments


def apply_speed_variation_effect(
    input_path: str | Path,
    output_path: str | Path,
    ffmpeg_bin_path: str,
    strength_percent: int,
    job_id: str | None = None,
    cancel_checker: Callable[[], bool] | None = None,
) -> dict:
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    duration_seconds = probe_video_duration_seconds(input_path)
    segments = build_speed_variation_segments(
        duration_seconds=duration_seconds,
        strength_percent=strength_percent,
        seed=f"{input_path}:{duration_seconds:.3f}:{strength_percent}",
    )

    if not segments:
        raise ValueError("speed variation strength must be greater than 0.")

    has_audio = video_has_audio_stream(input_path)
    filter_parts: list[str] = []
    concat_inputs: list[str] = []

    for index, (start_seconds, end_seconds, speed) in enumerate(segments):
        filter_parts.append(
            f"[0:v]trim=start={start_seconds:.6f}:end={end_seconds:.6f},"
            f"setpts=(PTS-STARTPTS)/{speed:.6f}[v{index}]"
        )
        concat_inputs.append(f"[v{index}]")

        if has_audio:
            filter_parts.append(
                f"[0:a:0]atrim=start={start_seconds:.6f}:end={end_seconds:.6f},"
                f"asetpts=PTS-STARTPTS,atempo={speed:.6f}[a{index}]"
            )
            concat_inputs.append(f"[a{index}]")

    concat_filter = (
        f"{''.join(concat_inputs)}"
        f"concat=n={len(segments)}:v=1:a={1 if has_audio else 0}"
        f"{'[v][a]' if has_audio else '[v]'}"
    )
    filter_complex = ";".join([*filter_parts, concat_filter])
    command = [
        ffmpeg_bin_path,
        "-y",
        "-i",
        str(input_path),
        "-filter_complex",
        filter_complex,
        "-map",
        "[v]",
    ]

    if has_audio:
        command.extend(["-map", "[a]"])

    command.extend(
        [
            *build_video_encoder_args(),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )

    completed = run_cancellable_command(
        command,
        job_id=job_id,
        cancel_checker=cancel_checker,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            "FFmpeg speed variation failed.\n\n"
            f"Command:\n{' '.join(command)}\n\n"
            f"STDOUT:\n{completed.stdout}\n\n"
            f"STDERR:\n{completed.stderr}"
        )

    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "strength_percent": strength_percent,
        "segments": [
            {
                "start_seconds": start_seconds,
                "end_seconds": end_seconds,
                "speed": speed,
            }
            for start_seconds, end_seconds, speed in segments
        ],
        "ffmpeg_command": command,
    }


def apply_visual_effects(
    input_path: str | Path,
    output_path: str | Path,
    ffmpeg_bin_path: str,
    settings: VideoEffectsSettings,
    watermark_image_path: str | Path | None = None,
    job_id: str | None = None,
    cancel_checker: Callable[[], bool] | None = None,
) -> dict:
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    video_filters: list[str] = []

    if settings.mirror_enabled:
        video_filters.append("hflip")

    if settings.grain_enabled and settings.grain_strength_percent > 0:
        noise_strength = max(1, round(settings.grain_strength_percent * 0.45))
        video_filters.append(f"noise=alls={noise_strength}:allf=t+u")

    video_filters.append("setsar=1")
    base_filter = ",".join(video_filters)
    command = [
        ffmpeg_bin_path,
        "-y",
        "-i",
        str(input_path),
    ]

    if settings.watermark_enabled:
        if watermark_image_path is None:
            raise ValueError("watermark_image_path is required when watermark is enabled.")

        watermark_image_path = Path(watermark_image_path)

        if not watermark_image_path.exists():
            raise FileNotFoundError(f"Watermark image not found: {watermark_image_path}")

        video_width, _ = probe_video_dimensions(input_path)
        watermark_width = max(
            16,
            round(video_width * min(60, max(1, settings.watermark_size_percent)) / 100),
        )
        overlay_x, overlay_y = build_watermark_overlay_position(
            settings.watermark_position
            if settings.watermark_position in WATERMARK_POSITIONS
            else "top_right"
        )
        watermark_filters = [
            "format=rgba",
            f"scale={watermark_width}:-1",
        ]

        if settings.watermark_remove_background_enabled:
            similarity = min(
                1.0,
                max(0.0, settings.watermark_background_similarity_percent / 100),
            )
            watermark_filters.append(
                f"colorkey={build_ffmpeg_color(settings.watermark_background_color)}:"
                f"{similarity:.4f}:0.0200"
            )

        opacity = 1.0 - min(100, max(0, settings.watermark_opacity_percent)) / 100

        if opacity < 1:
            watermark_filters.append(f"colorchannelmixer=aa={opacity:.4f}")

        watermark_filter = ",".join(watermark_filters)
        command.extend(["-loop", "1", "-i", str(watermark_image_path)])
        filter_complex = (
            f"[0:v]{base_filter}[base];"
            f"[1:v]{watermark_filter}[wm];"
            f"[base][wm]overlay={overlay_x}:{overlay_y}:format=auto:shortest=1,setsar=1[v]"
        )
        command.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                "[v]",
                "-map",
                "0:a:0?",
                *build_video_encoder_args(),
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
    else:
        filter_complex = f"[0:v]{base_filter}[v]"
        command.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                "[v]",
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
        )

    completed = run_cancellable_command(
        command,
        job_id=job_id,
        cancel_checker=cancel_checker,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            "FFmpeg visual effects failed.\n\n"
            f"Command:\n{' '.join(command)}\n\n"
            f"STDOUT:\n{completed.stdout}\n\n"
            f"STDERR:\n{completed.stderr}"
        )

    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "mirror_enabled": settings.mirror_enabled,
        "grain_enabled": settings.grain_enabled,
        "grain_strength_percent": settings.grain_strength_percent,
        "watermark_enabled": settings.watermark_enabled,
        "watermark_image_path": str(watermark_image_path) if watermark_image_path else None,
        "watermark_size_percent": settings.watermark_size_percent,
        "watermark_position": settings.watermark_position,
        "watermark_opacity_percent": settings.watermark_opacity_percent,
        "watermark_remove_background_enabled": (
            settings.watermark_remove_background_enabled
        ),
        "watermark_background_color": settings.watermark_background_color,
        "watermark_background_similarity_percent": (
            settings.watermark_background_similarity_percent
        ),
        "ffmpeg_command": command,
    }


def apply_video_effects(
    input_path: str | Path,
    output_path: str | Path,
    ffmpeg_bin_path: str,
    settings: VideoEffectsSettings,
    watermark_image_path: str | Path | None = None,
    work_dir: str | Path | None = None,
    job_id: str | None = None,
    cancel_checker: Callable[[], bool] | None = None,
) -> dict:
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not has_enabled_video_effects(settings):
        raise ValueError("No enabled video effects.")

    work_dir = Path(work_dir or output_path.parent)
    work_dir.mkdir(parents=True, exist_ok=True)
    steps: list[dict] = []
    current_input_path = input_path
    needs_visual_effects = (
        settings.mirror_enabled
        or (settings.grain_enabled and settings.grain_strength_percent > 0)
        or settings.watermark_enabled
    )

    if settings.speed_variation_enabled and settings.speed_variation_strength_percent > 0:
        speed_output_path = (
            work_dir / f"{output_path.stem}_speed.mp4"
            if needs_visual_effects
            else output_path
        )
        speed_result = apply_speed_variation_effect(
            input_path=current_input_path,
            output_path=speed_output_path,
            ffmpeg_bin_path=ffmpeg_bin_path,
            strength_percent=settings.speed_variation_strength_percent,
            job_id=job_id,
            cancel_checker=cancel_checker,
        )
        steps.append({"step": "speed_variation", "result": speed_result})
        current_input_path = speed_output_path

    if needs_visual_effects:
        visual_result = apply_visual_effects(
            input_path=current_input_path,
            output_path=output_path,
            ffmpeg_bin_path=ffmpeg_bin_path,
            settings=settings,
            watermark_image_path=watermark_image_path,
            job_id=job_id,
            cancel_checker=cancel_checker,
        )
        steps.append({"step": "visual_effects", "result": visual_result})

    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "settings": asdict(settings),
        "steps": steps,
    }


def apply_video_layout(
    input_path: str | Path,
    output_path: str | Path,
    video_layout_preset: str,
    ffmpeg_bin_path: str,
    target_width: int = 1080,
    target_height: int = 1920,
    job_id: str | None = None,
    cancel_checker: Callable[[], bool] | None = None,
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
    else:
        command = [
            ffmpeg_bin_path,
            "-y",
            "-i",
            str(input_path),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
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

    completed = run_cancellable_command(
        command,
        job_id=job_id,
        cancel_checker=cancel_checker,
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
