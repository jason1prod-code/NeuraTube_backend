from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
from typing import Any, Callable

from PIL import ImageFont

from app.core.paths import FFMPEG_BIN_PATH
from app.services.ffmpeg.format import build_video_encoder_args
from app.services.process_control import run_cancellable_command


# -----------------------------------------------------------------------------
# Public constants
# -----------------------------------------------------------------------------

SUBTITLE_MODE_OFF = "off"
SUBTITLE_MODE_BURN_IN = "burn_in"

SUPPORTED_SUBTITLE_MODES = {
    SUBTITLE_MODE_OFF,
    SUBTITLE_MODE_BURN_IN,
}

SUBTITLE_FONT_STYLE_REGULAR = "regular"
SUBTITLE_FONT_STYLE_BOLD = "bold"
SUBTITLE_FONT_STYLE_UPPERCASE = "uppercase"
SUBTITLE_FONT_STYLE_POP = "subtitle_pop"

SUPPORTED_SUBTITLE_FONT_STYLES = {
    SUBTITLE_FONT_STYLE_REGULAR,
    SUBTITLE_FONT_STYLE_BOLD,
    SUBTITLE_FONT_STYLE_UPPERCASE,
    SUBTITLE_FONT_STYLE_POP,
}

SUBTITLE_FONT_FAMILY_ARIAL = "Arial"
SUBTITLE_FONT_FAMILY_ARIAL_BLACK = "Arial Black"
SUBTITLE_FONT_FAMILY_IMPACT = "Impact"
SUBTITLE_FONT_FAMILY_SEGOE_UI = "Segoe UI"
SUBTITLE_FONT_FAMILY_TAHOMA = "Tahoma"
SUBTITLE_FONT_FAMILY_VERDANA = "Verdana"
SUBTITLE_FONT_FAMILY_TREBUCHET = "Trebuchet MS"
SUBTITLE_FONT_FAMILY_GEORGIA = "Georgia"
SUBTITLE_FONT_FAMILY_TIMES = "Times New Roman"
SUBTITLE_FONT_FAMILY_COURIER = "Courier New"

SUPPORTED_SUBTITLE_FONT_FAMILIES = {
    SUBTITLE_FONT_FAMILY_ARIAL,
    SUBTITLE_FONT_FAMILY_ARIAL_BLACK,
    SUBTITLE_FONT_FAMILY_IMPACT,
    SUBTITLE_FONT_FAMILY_SEGOE_UI,
    SUBTITLE_FONT_FAMILY_TAHOMA,
    SUBTITLE_FONT_FAMILY_VERDANA,
    SUBTITLE_FONT_FAMILY_TREBUCHET,
    SUBTITLE_FONT_FAMILY_GEORGIA,
    SUBTITLE_FONT_FAMILY_TIMES,
    SUBTITLE_FONT_FAMILY_COURIER,
}

SUBTITLE_POSITION_CENTER = "center"
SUBTITLE_POSITION_THREE_QUARTERS_BOTTOM = "three_quarters_bottom"
SUBTITLE_POSITION_THREE_QUARTERS_TOP = "three_quarters_top"
SUBTITLE_POSITION_HALF_BOTTOM = "half_bottom"
SUBTITLE_POSITION_HALF_TOP = "half_top"

SUPPORTED_SUBTITLE_POSITIONS = {
    SUBTITLE_POSITION_CENTER,
    SUBTITLE_POSITION_THREE_QUARTERS_BOTTOM,
    SUBTITLE_POSITION_THREE_QUARTERS_TOP,
    SUBTITLE_POSITION_HALF_BOTTOM,
    SUBTITLE_POSITION_HALF_TOP,
}

SUBTITLE_ANIMATION_ALL_AT_ONCE = "all_at_once"
SUBTITLE_ANIMATION_WORD_SEQUENCE = "word_sequence"
SUBTITLE_ANIMATION_WORD_SEQUENCE_JUMP = "word_sequence_jump"
SUBTITLE_ANIMATION_SINGLE_WORD = "single_word"
SUBTITLE_ANIMATION_SINGLE_WORD_JUMP = "single_word_jump"

SUBTITLE_ANIMATION_WORD_BY_WORD = "word_by_word"
SUBTITLE_ANIMATION_WORD_JUMP = "word_jump"

SUBTITLE_ANIMATION_STYLE_ALIASES = {
    SUBTITLE_ANIMATION_WORD_BY_WORD: SUBTITLE_ANIMATION_WORD_SEQUENCE,
    SUBTITLE_ANIMATION_WORD_JUMP: SUBTITLE_ANIMATION_WORD_SEQUENCE_JUMP,
    SUBTITLE_ANIMATION_SINGLE_WORD: SUBTITLE_ANIMATION_WORD_SEQUENCE,
    SUBTITLE_ANIMATION_SINGLE_WORD_JUMP: SUBTITLE_ANIMATION_WORD_SEQUENCE_JUMP,
}

SUPPORTED_SUBTITLE_ANIMATION_STYLES = {
    SUBTITLE_ANIMATION_ALL_AT_ONCE,
    SUBTITLE_ANIMATION_WORD_SEQUENCE,
    SUBTITLE_ANIMATION_WORD_SEQUENCE_JUMP,
    SUBTITLE_ANIMATION_SINGLE_WORD,
    SUBTITLE_ANIMATION_SINGLE_WORD_JUMP,
    SUBTITLE_ANIMATION_WORD_BY_WORD,
    SUBTITLE_ANIMATION_WORD_JUMP,
}


# subtitles.py лежит в backend/app/services/ffmpeg/subtitles.py
BACKEND_DIR = Path(__file__).resolve().parents[3]
PROJECT_FONTS_DIR = BACKEND_DIR / "fonts"
WINDOWS_FONTS_DIR = Path("C:/Windows/Fonts")

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
_TEXT_WIDTH_CACHE: dict[tuple[str, int, str], float] = {}


@dataclass(frozen=True)
class SubtitleStyle:
    font_family: str = SUBTITLE_FONT_FAMILY_ARIAL
    font_style: str = SUBTITLE_FONT_STYLE_BOLD
    font_color: str = "#ffffff"
    font_size: int = 64
    outline_enabled: bool = True
    outline_color: str = "#000000"
    outline_width: int = 4
    max_words_on_screen: int = 5
    position: str = SUBTITLE_POSITION_THREE_QUARTERS_BOTTOM
    animation_style: str = SUBTITLE_ANIMATION_WORD_SEQUENCE
    jump_scale_percent: int = 105
    play_res_x: int = 1080
    play_res_y: int = 1920

    # Лучший вариант: положить конкретный .ttf в backend/fonts
    # и передать сюда путь, например: fonts/arialbd.ttf.
    # Тогда Pillow и FFmpeg/libass будут использовать один и тот же файл.
    font_file_path: str | None = None


# -----------------------------------------------------------------------------
# Validation
# -----------------------------------------------------------------------------


def validate_hex_color(value: str, field_name: str) -> None:
    if not value.startswith("#") or len(value) != 7:
        raise ValueError(f"{field_name} must be a HEX color like #ffffff")

    try:
        int(value[1:], 16)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a HEX color like #ffffff") from exc


def normalize_animation_style(animation_style: str) -> str:
    return SUBTITLE_ANIMATION_STYLE_ALIASES.get(animation_style, animation_style)


def validate_subtitle_style(style: SubtitleStyle) -> None:
    if style.font_family not in SUPPORTED_SUBTITLE_FONT_FAMILIES:
        raise ValueError(f"Unsupported subtitle font family: {style.font_family}")

    if style.font_style not in SUPPORTED_SUBTITLE_FONT_STYLES:
        raise ValueError(f"Unsupported subtitle font style: {style.font_style}")

    if style.position not in SUPPORTED_SUBTITLE_POSITIONS:
        raise ValueError(f"Unsupported subtitle position: {style.position}")

    if normalize_animation_style(style.animation_style) not in SUPPORTED_SUBTITLE_ANIMATION_STYLES:
        raise ValueError(f"Unsupported subtitle animation style: {style.animation_style}")

    validate_hex_color(style.font_color, "font_color")
    validate_hex_color(style.outline_color, "outline_color")

    if not 16 <= style.font_size <= 220:
        raise ValueError("font_size must be between 16 and 220")

    if not 0 <= style.outline_width <= 32:
        raise ValueError("outline_width must be between 0 and 32")

    if not 1 <= style.max_words_on_screen <= 12:
        raise ValueError("max_words_on_screen must be between 1 and 12")

    if not 100 <= style.jump_scale_percent <= 150:
        raise ValueError("jump_scale_percent must be between 100 and 150")

    if style.play_res_x <= 0 or style.play_res_y <= 0:
        raise ValueError("play_res_x and play_res_y must be greater than 0")

    if style.font_file_path:
        font_path = resolve_project_path(style.font_file_path)
        if not font_path.exists():
            raise FileNotFoundError(f"Subtitle font file not found: {font_path}")


# -----------------------------------------------------------------------------
# Input words
# -----------------------------------------------------------------------------


def load_word_timestamps(words_json_path: str | Path) -> list[dict[str, Any]]:
    words_json_path = Path(words_json_path)

    if not words_json_path.exists():
        raise FileNotFoundError(f"Words JSON not found: {words_json_path}")

    with words_json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Words JSON must contain a list of words")

    normalized_words: list[dict[str, Any]] = []

    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Word item #{index} must be an object")

        text = str(item.get("word") or "").strip()
        start = item.get("start")
        end = item.get("end")

        if not text or start is None or end is None:
            continue

        normalized_words.append(
            {
                "word": text,
                "start": float(start),
                "end": float(end),
                "segment_index": int(item.get("segment_index", 0)),
            }
        )

    return normalized_words


def prepare_words_for_video_timeline(
    words: list[dict[str, Any]],
    clip_start_seconds: float = 0.0,
    clip_end_seconds: float | None = None,
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []

    for word in sorted(words, key=lambda item: float(item["start"])):
        source_start = float(word["start"])
        source_end = float(word["end"])

        if source_end <= clip_start_seconds:
            continue

        if clip_end_seconds is not None and source_start >= clip_end_seconds:
            continue

        shifted_start = max(source_start, clip_start_seconds) - clip_start_seconds
        shifted_end = source_end - clip_start_seconds

        if clip_end_seconds is not None:
            shifted_end = min(source_end, clip_end_seconds) - clip_start_seconds

        if shifted_end <= shifted_start:
            continue

        prepared.append(
            {
                "word": str(word["word"]).strip(),
                "start": max(0.0, shifted_start),
                "end": shifted_end,
                "segment_index": int(word.get("segment_index", 0)),
            }
        )

    return prepared


def prepare_words_for_video_ranges(
    words: list[dict[str, Any]],
    clip_ranges: list[dict[str, float]],
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    sorted_words = sorted(words, key=lambda item: float(item["start"]))
    cumulative_offset = 0.0

    for clip_range in clip_ranges:
        clip_start_seconds = float(clip_range["start_seconds"])
        clip_end_seconds = float(clip_range["end_seconds"])

        if clip_start_seconds < 0:
            raise ValueError("clip range start_seconds must be >= 0")

        if clip_end_seconds <= clip_start_seconds:
            raise ValueError("clip range end_seconds must be greater than start_seconds")

        for word in sorted_words:
            source_start = float(word["start"])
            source_end = float(word["end"])

            if source_end <= clip_start_seconds:
                continue

            if source_start >= clip_end_seconds:
                continue

            shifted_start = (
                max(source_start, clip_start_seconds)
                - clip_start_seconds
                + cumulative_offset
            )
            shifted_end = (
                min(source_end, clip_end_seconds)
                - clip_start_seconds
                + cumulative_offset
            )

            if shifted_end <= shifted_start:
                continue

            prepared.append(
                {
                    "word": str(word["word"]).strip(),
                    "start": max(0.0, shifted_start),
                    "end": shifted_end,
                    "segment_index": int(word.get("segment_index", 0)),
                }
            )

        cumulative_offset += clip_end_seconds - clip_start_seconds

    return prepared


# -----------------------------------------------------------------------------
# ASS helpers
# -----------------------------------------------------------------------------


def ass_timestamp(seconds: float) -> str:
    centiseconds = max(0, int(round(seconds * 100)))
    hours = centiseconds // 360000
    centiseconds %= 360000
    minutes = centiseconds // 6000
    centiseconds %= 6000
    whole_seconds = centiseconds // 100
    centiseconds %= 100

    return f"{hours}:{minutes:02d}:{whole_seconds:02d}.{centiseconds:02d}"


def hex_to_ass_color(hex_color: str) -> str:
    validate_hex_color(hex_color, "hex_color")

    red = hex_color[1:3]
    green = hex_color[3:5]
    blue = hex_color[5:7]

    # ASS uses BGR order: &HAABBGGRR
    return f"&H00{blue}{green}{red}"


def escape_ass_text(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("\n", " ")
        .strip()
    )


def apply_subtitle_text_style(text: str, style: SubtitleStyle) -> str:
    if style.font_style in {SUBTITLE_FONT_STYLE_UPPERCASE, SUBTITLE_FONT_STYLE_POP}:
        return text.upper()

    return text


def get_position_coordinates(style: SubtitleStyle) -> tuple[int, int]:
    x = style.play_res_x // 2

    position_to_y_ratio = {
        SUBTITLE_POSITION_THREE_QUARTERS_TOP: 0.25,
        SUBTITLE_POSITION_HALF_TOP: 0.40,
        SUBTITLE_POSITION_CENTER: 0.50,
        SUBTITLE_POSITION_HALF_BOTTOM: 0.60,
        SUBTITLE_POSITION_THREE_QUARTERS_BOTTOM: 0.75,
    }

    y = int(style.play_res_y * position_to_y_ratio[style.position])

    return x, y


def make_event_text(text: str, style: SubtitleStyle) -> str:
    x, y = get_position_coordinates(style)
    return f"{{\\an5\\pos({x},{y})}}{text}"


def make_word_event_text(
    text: str,
    x: int,
    y: int,
    with_jump: bool = False,
    jump_scale_percent: int = 105,
) -> str:
    escaped = escape_ass_text(text)

    if not with_jump:
        return f"{{\\an5\\pos({x},{y})}}{escaped}"

    jump_scale_percent = max(100, min(150, int(jump_scale_percent)))

    # Важно: каждое слово рисуется отдельным ASS-событием.
    # Поэтому scale применяется только к этому слову, а не ко всей строке.
    return (
        f"{{\\an5\\pos({x},{y})"
        "\\fscx100\\fscy100"
        f"\\t(0,110,\\fscx{jump_scale_percent}\\fscy{jump_scale_percent})"
        "\\t(120,260,\\fscx100\\fscy100)}"
        f"{escaped}"
    )


# -----------------------------------------------------------------------------
# Font resolving and text measurement
# -----------------------------------------------------------------------------


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)

    if path.is_absolute():
        return path

    return BACKEND_DIR / path


def is_bold_style(style: SubtitleStyle) -> bool:
    return style.font_style in {
        SUBTITLE_FONT_STYLE_BOLD,
        SUBTITLE_FONT_STYLE_POP,
        SUBTITLE_FONT_STYLE_UPPERCASE,
    }


def get_default_font_filenames(style: SubtitleStyle) -> list[str]:
    bold = is_bold_style(style)

    mapping: dict[str, tuple[str, str]] = {
        SUBTITLE_FONT_FAMILY_ARIAL: ("arialbd.ttf", "arial.ttf"),
        SUBTITLE_FONT_FAMILY_ARIAL_BLACK: ("ariblk.ttf", "ariblk.ttf"),
        SUBTITLE_FONT_FAMILY_IMPACT: ("impact.ttf", "impact.ttf"),
        SUBTITLE_FONT_FAMILY_SEGOE_UI: ("segoeuib.ttf", "segoeui.ttf"),
        SUBTITLE_FONT_FAMILY_TAHOMA: ("tahomabd.ttf", "tahoma.ttf"),
        SUBTITLE_FONT_FAMILY_VERDANA: ("verdanab.ttf", "verdana.ttf"),
        SUBTITLE_FONT_FAMILY_TREBUCHET: ("trebucbd.ttf", "trebuc.ttf"),
        SUBTITLE_FONT_FAMILY_GEORGIA: ("georgiab.ttf", "georgia.ttf"),
        SUBTITLE_FONT_FAMILY_TIMES: ("timesbd.ttf", "times.ttf"),
        SUBTITLE_FONT_FAMILY_COURIER: ("courbd.ttf", "cour.ttf"),
    }

    bold_file, regular_file = mapping.get(
        style.font_family,
        ("arialbd.ttf", "arial.ttf"),
    )

    preferred_file = bold_file if bold else regular_file
    fallback_file = regular_file if bold else bold_file

    if preferred_file == fallback_file:
        return [preferred_file]

    return [preferred_file, fallback_file]


def resolve_font_file_path(style: SubtitleStyle) -> Path | None:
    if style.font_file_path:
        return resolve_project_path(style.font_file_path)

    for filename in get_default_font_filenames(style):
        project_font_path = PROJECT_FONTS_DIR / filename
        if project_font_path.exists():
            return project_font_path

        windows_font_path = WINDOWS_FONTS_DIR / filename
        if windows_font_path.exists():
            return windows_font_path

    return None


def get_pil_font(style: SubtitleStyle) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = resolve_font_file_path(style)
    font_key = str(font_path) if font_path else style.font_family
    cache_key = (font_key, int(style.font_size))

    if cache_key in _FONT_CACHE:
        return _FONT_CACHE[cache_key]

    try:
        if font_path is not None:
            font = ImageFont.truetype(str(font_path), style.font_size)
        else:
            # Последняя попытка: пусть Pillow сам ищет системный шрифт.
            # На Windows это часто работает, но для Docker/серверов лучше использовать backend/fonts.
            font = ImageFont.truetype(style.font_family, style.font_size)
    except OSError:
        font = ImageFont.load_default()

    _FONT_CACHE[cache_key] = font
    return font


def measure_text_width(text: str, style: SubtitleStyle) -> float:
    text = text.strip()

    if not text:
        return 0.0

    font = get_pil_font(style)
    font_path = resolve_font_file_path(style)
    font_key = str(font_path) if font_path else style.font_family
    cache_key = (font_key, int(style.font_size), text)

    if cache_key in _TEXT_WIDTH_CACHE:
        return _TEXT_WIDTH_CACHE[cache_key]

    try:
        width = float(font.getlength(text))
    except AttributeError:
        bbox = font.getbbox(text)
        width = float(bbox[2] - bbox[0])

    _TEXT_WIDTH_CACHE[cache_key] = width
    return width


def max_subtitle_line_width(style: SubtitleStyle) -> float:
    return style.play_res_x * 0.86


# -----------------------------------------------------------------------------
# Layout
# -----------------------------------------------------------------------------


def layout_word_group(
    group: list[dict[str, Any]],
    style: SubtitleStyle,
) -> list[dict[str, Any]]:
    """
    Раскладывает слова по строкам и координатам.

    Важная идея:
    мы НЕ считаем пробелы руками.
    Для координаты каждого слова берём ширину префикса строки через Pillow/FreeType.

    Пример строки:
        "I HAVE A DOCTORATE"

    Для слова DOCTORATE:
        prefix_width = width("I HAVE A DOCTORATE")
        word_width = width("DOCTORATE")
        center_x = left_x + prefix_width - word_width / 2

    Так позиция слова получается из реального text layout, а не из коэффициентов.
    """
    max_width = max_subtitle_line_width(style)

    prepared_words = [
        {
            **word,
            "display_text": apply_subtitle_text_style(str(word["word"]).strip(), style),
        }
        for word in group
        if str(word.get("word") or "").strip()
    ]

    lines: list[list[dict[str, Any]]] = []
    current_line: list[dict[str, Any]] = []

    for word in prepared_words:
        candidate_line = [*current_line, word]
        candidate_text = " ".join(item["display_text"] for item in candidate_line)
        candidate_width = measure_text_width(candidate_text, style)

        if current_line and candidate_width > max_width:
            lines.append(current_line)
            current_line = [word]
        else:
            current_line = candidate_line

    if current_line:
        lines.append(current_line)

    center_x, center_y = get_position_coordinates(style)
    line_height = int(style.font_size * 1.18)
    first_line_y = center_y - int(((len(lines) - 1) * line_height) / 2)

    positioned_words: list[dict[str, Any]] = []

    for line_index, line_words in enumerate(lines):
        line_text = " ".join(item["display_text"] for item in line_words)
        line_width = measure_text_width(line_text, style)

        left_x = center_x - line_width / 2
        y = first_line_y + line_index * line_height

        for word_index, word in enumerate(line_words):
            prefix_text = " ".join(
                item["display_text"] for item in line_words[: word_index + 1]
            )
            prefix_width = measure_text_width(prefix_text, style)
            word_width = measure_text_width(word["display_text"], style)

            word_center_x = int(round(left_x + prefix_width - word_width / 2))

            positioned_words.append(
                {
                    **word,
                    "estimated_width": word_width,
                    "layout_width": word_width,
                    "x": word_center_x,
                    "y": y,
                }
            )

    return positioned_words


def build_wrapped_group_text(
    group: list[dict[str, Any]],
    style: SubtitleStyle,
) -> str:
    positioned_words = layout_word_group(group=group, style=style)
    lines_by_y: dict[int, list[dict[str, Any]]] = {}

    for word in positioned_words:
        lines_by_y.setdefault(int(word["y"]), []).append(word)

    rendered_lines: list[str] = []

    for y in sorted(lines_by_y):
        line_words = sorted(lines_by_y[y], key=lambda item: int(item["x"]))
        rendered_lines.append(
            " ".join(escape_ass_text(word["display_text"]) for word in line_words)
        )

    return "\\N".join(rendered_lines)


# -----------------------------------------------------------------------------
# Event building
# -----------------------------------------------------------------------------


def group_words_for_subtitles(
    words: list[dict[str, Any]],
    max_words_on_screen: int,
    max_gap_seconds: float = 0.85,
) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    current_group: list[dict[str, Any]] = []

    for word in words:
        should_start_new_group = False

        if current_group:
            previous_word = current_group[-1]
            gap_seconds = float(word["start"]) - float(previous_word["end"])

            should_start_new_group = (
                len(current_group) >= max_words_on_screen
                or int(word["segment_index"]) != int(previous_word["segment_index"])
                or gap_seconds > max_gap_seconds
            )

        if should_start_new_group:
            groups.append(current_group)
            current_group = []

        current_group.append(word)

    if current_group:
        groups.append(current_group)

    return groups


def get_next_group_start(
    word_groups: list[list[dict[str, Any]]],
    group_index: int,
) -> float | None:
    next_group_index = group_index + 1

    if next_group_index >= len(word_groups):
        return None

    return float(word_groups[next_group_index][0]["start"])


def build_all_at_once_events(
    word_groups: list[list[dict[str, Any]]],
    style: SubtitleStyle,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []

    for group_index, group in enumerate(word_groups):
        group_end = float(group[-1]["end"]) + 0.15
        next_group_start = get_next_group_start(word_groups, group_index)

        if next_group_start is not None:
            group_end = min(group_end, next_group_start)

        text = build_wrapped_group_text(group=group, style=style)

        events.append(
            {
                "start": float(group[0]["start"]),
                "end": group_end,
                "text": make_event_text(text, style),
            }
        )

    return events


def build_word_by_word_events(
    word_groups: list[list[dict[str, Any]]],
    style: SubtitleStyle,
    with_jump: bool = False,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []

    for group_index, group in enumerate(word_groups):
        group_end = float(group[-1]["end"]) + 0.15
        next_group_start = get_next_group_start(word_groups, group_index)

        if next_group_start is not None:
            group_end = min(group_end, next_group_start)

        positioned_words = layout_word_group(group=group, style=style)

        for word in positioned_words:
            word_start = float(word["start"])
            word_end = max(group_end, word_start + 0.04)

            if next_group_start is not None:
                word_end = min(word_end, next_group_start)

            events.append(
                {
                    "start": word_start,
                    "end": word_end,
                    "text": make_word_event_text(
                        text=word["display_text"],
                        x=int(word["x"]),
                        y=int(word["y"]),
                        with_jump=with_jump,
                        jump_scale_percent=style.jump_scale_percent,
                    ),
                }
            )

    return events


def build_single_word_events(
    words: list[dict[str, Any]],
    style: SubtitleStyle,
    with_jump: bool = False,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    x, y = get_position_coordinates(style)
    prepared_words = [
        {
            **word,
            "display_text": apply_subtitle_text_style(str(word["word"]).strip(), style),
        }
        for word in sorted(words, key=lambda item: float(item["start"]))
        if str(word.get("word") or "").strip()
    ]

    for index, word in enumerate(prepared_words):
        word_start = float(word["start"])
        word_end = float(word["end"]) + 0.12
        next_word_start = (
            float(prepared_words[index + 1]["start"])
            if index + 1 < len(prepared_words)
            else None
        )

        if next_word_start is not None and next_word_start > word_start:
            word_end = min(word_end, next_word_start)

        word_end = max(word_end, word_start + 0.04)

        events.append(
            {
                "start": word_start,
                "end": word_end,
                "text": make_word_event_text(
                    text=word["display_text"],
                    x=x,
                    y=y,
                    with_jump=with_jump,
                    jump_scale_percent=style.jump_scale_percent,
                ),
            }
        )

    return events


def build_word_subtitle_events(
    words: list[dict[str, Any]],
    style: SubtitleStyle,
    clip_start_seconds: float = 0.0,
    clip_end_seconds: float | None = None,
    clip_ranges: list[dict[str, float]] | None = None,
) -> list[dict[str, Any]]:
    validate_subtitle_style(style)

    if clip_ranges:
        timeline_words = prepare_words_for_video_ranges(
            words=words,
            clip_ranges=clip_ranges,
        )
    else:
        timeline_words = prepare_words_for_video_timeline(
            words=words,
            clip_start_seconds=clip_start_seconds,
            clip_end_seconds=clip_end_seconds,
        )

    word_groups = group_words_for_subtitles(
        words=timeline_words,
        max_words_on_screen=style.max_words_on_screen,
    )

    animation_style = normalize_animation_style(style.animation_style)

    if animation_style == SUBTITLE_ANIMATION_ALL_AT_ONCE:
        return build_all_at_once_events(word_groups=word_groups, style=style)

    if animation_style == SUBTITLE_ANIMATION_WORD_SEQUENCE:
        return build_word_by_word_events(
            word_groups=word_groups,
            style=style,
            with_jump=False,
        )

    if animation_style == SUBTITLE_ANIMATION_WORD_SEQUENCE_JUMP:
        return build_word_by_word_events(
            word_groups=word_groups,
            style=style,
            with_jump=True,
        )

    if animation_style == SUBTITLE_ANIMATION_SINGLE_WORD:
        return build_single_word_events(
            words=timeline_words,
            style=style,
            with_jump=False,
        )

    return build_single_word_events(
        words=timeline_words,
        style=style,
        with_jump=True,
    )


# -----------------------------------------------------------------------------
# ASS document and FFmpeg rendering
# -----------------------------------------------------------------------------


def build_ass_document(events: list[dict[str, Any]], style: SubtitleStyle) -> str:
    validate_subtitle_style(style)

    bold_value = -1 if is_bold_style(style) else 0
    outline_width = style.outline_width if style.outline_enabled else 0

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        f"PlayResX: {style.play_res_x}",
        f"PlayResY: {style.play_res_y}",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
        (
            f"Style: Default,{style.font_family},"
            f"{style.font_size},"
            f"{hex_to_ass_color(style.font_color)},"
            "&H000000FF,"
            f"{hex_to_ass_color(style.outline_color)},"
            "&H00000000,"
            f"{bold_value},"
            "0,0,0,100,100,0,0,1,"
            f"{outline_width},"
            "0,5,40,40,0,1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    for event in events:
        if float(event["end"]) <= float(event["start"]):
            continue

        lines.append(
            "Dialogue: 0,"
            f"{ass_timestamp(float(event['start']))},"
            f"{ass_timestamp(float(event['end']))},"
            "Default,,0,0,0,,"
            f"{event['text']}"
        )

    return "\n".join(lines) + "\n"


def write_ass_subtitles(
    words_json_path: str | Path,
    ass_output_path: str | Path,
    style: SubtitleStyle,
    clip_start_seconds: float = 0.0,
    clip_end_seconds: float | None = None,
    clip_ranges: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    ass_output_path = Path(ass_output_path)
    words = load_word_timestamps(words_json_path)

    events = build_word_subtitle_events(
        words=words,
        style=style,
        clip_start_seconds=clip_start_seconds,
        clip_end_seconds=clip_end_seconds,
        clip_ranges=clip_ranges,
    )

    ass_document = build_ass_document(events=events, style=style)

    ass_output_path.parent.mkdir(parents=True, exist_ok=True)
    ass_output_path.write_text(ass_document, encoding="utf-8")

    return {
        "ass_output_path": str(ass_output_path),
        "events_count": len(events),
        "style": asdict(style),
    }


def escape_ffmpeg_filter_path(path: str | Path) -> str:
    escaped = str(Path(path).resolve()).replace("\\", "/")
    escaped = escaped.replace(":", "\\:")
    escaped = escaped.replace("'", "\\'")
    return escaped


def get_fonts_dir_for_ffmpeg(style: SubtitleStyle) -> Path | None:
    font_path = resolve_font_file_path(style)

    if font_path is not None and font_path.exists():
        return font_path.parent

    if PROJECT_FONTS_DIR.exists():
        return PROJECT_FONTS_DIR

    return None


def build_subtitles_filter(ass_output_path: Path, style: SubtitleStyle) -> str:
    filter_parts = [
        f"subtitles='{escape_ffmpeg_filter_path(ass_output_path)}'",
        f"original_size={style.play_res_x}x{style.play_res_y}",
    ]

    fonts_dir = get_fonts_dir_for_ffmpeg(style)

    if fonts_dir is not None:
        filter_parts.append(f"fontsdir='{escape_ffmpeg_filter_path(fonts_dir)}'")

    return ":".join(filter_parts)


def render_subtitles_from_words_json(
    input_video_path: str | Path,
    words_json_path: str | Path,
    output_video_path: str | Path,
    ass_output_path: str | Path,
    style: SubtitleStyle,
    ffmpeg_bin_path: str = FFMPEG_BIN_PATH,
    clip_start_seconds: float = 0.0,
    clip_end_seconds: float | None = None,
    clip_ranges: list[dict[str, float]] | None = None,
    job_id: str | None = None,
    cancel_checker: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    input_video_path = Path(input_video_path)
    output_video_path = Path(output_video_path)
    ass_output_path = Path(ass_output_path)

    if not input_video_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_video_path}")

    subtitle_result = write_ass_subtitles(
        words_json_path=words_json_path,
        ass_output_path=ass_output_path,
        style=style,
        clip_start_seconds=clip_start_seconds,
        clip_end_seconds=clip_end_seconds,
        clip_ranges=clip_ranges,
    )

    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    subtitles_filter = build_subtitles_filter(
        ass_output_path=ass_output_path,
        style=style,
    )

    command = [
        ffmpeg_bin_path,
        "-y",
        "-i",
        str(input_video_path),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-vf",
        subtitles_filter,
        *build_video_encoder_args(),
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(output_video_path),
    ]

    completed = run_cancellable_command(
        command,
        job_id=job_id,
        cancel_checker=cancel_checker,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            "FFmpeg subtitle rendering failed.\n\n"
            f"Command:\n{' '.join(command)}\n\n"
            f"STDOUT:\n{completed.stdout}\n\n"
            f"STDERR:\n{completed.stderr}"
        )

    return {
        "input_video_path": str(input_video_path),
        "words_json_path": str(words_json_path),
        "output_video_path": str(output_video_path),
        "ffmpeg_command": command,
        **subtitle_result,
    }
