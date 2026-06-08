from pathlib import Path
import shutil
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.core.config import get_settings
from app.core.paths import FFMPEG_BIN_PATH, OUTPUT_DIR, TEMP_DIR, UPLOADS_DIR
from app.db.repositories.llm_models_repo import chat_model_exists
from app.services.ffmpeg.audio import extract_audio_to_wav
from app.services.ffmpeg.cutting import cut_video_by_time
from app.services.ffmpeg.format import (
    SUPPORTED_VIDEO_LAYOUT_PRESETS,
    apply_video_layout,
)
from app.services.ffmpeg.subtitles import (
    SUBTITLE_MODE_BURN_IN,
    SUPPORTED_SUBTITLE_ANIMATION_STYLES,
    SUPPORTED_SUBTITLE_FONT_FAMILIES,
    SUPPORTED_SUBTITLE_FONT_STYLES,
    SUPPORTED_SUBTITLE_MODES,
    SUPPORTED_SUBTITLE_POSITIONS,
    SubtitleStyle,
    render_subtitles_from_words_json,
    validate_subtitle_style,
)
from app.services.upload_form_state import save_upload_settings
from app.services.whisper.transcribe import transcribe_audio_with_word_timestamps


router = APIRouter(prefix="/videos", tags=["videos"])


SUPPORTED_PROCESSING_MODES = {"manual", "llm"}

SUPPORTED_TRIM_MODES = {
    "no_trim",
    "manual_range",
}

FINAL_OUTPUT_FILENAME = "final.mp4"


def get_final_output_path() -> Path:
    return OUTPUT_DIR / FINAL_OUTPUT_FILENAME


def clear_directory(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)

    for item in directory.iterdir():
        if item.name == ".gitkeep":
            continue

        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()


def reset_storage() -> None:
    clear_directory(UPLOADS_DIR)
    clear_directory(OUTPUT_DIR)
    clear_directory(TEMP_DIR)


def parse_optional_float(value: str | None, field_name: str) -> float | None:
    if value is None or value == "":
        return None

    try:
        return float(value)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} must be a number.",
        ) from exc


def is_subtitle_mode_enabled(subtitle_mode: str) -> bool:
    return subtitle_mode == SUBTITLE_MODE_BURN_IN


def ensure_hex_color(value: str, field_name: str) -> None:
    if not value.startswith("#") or len(value) != 7:
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} must be a HEX color like #ffffff.",
        )

    try:
        int(value[1:], 16)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} must be a HEX color like #ffffff.",
        ) from exc


def build_subtitle_style(
    subtitle_font_family: str,
    subtitle_font_style: str,
    subtitle_font_color: str,
    subtitle_outline_enabled: bool,
    subtitle_outline_color: str,
    subtitle_outline_width: int,
    subtitle_font_size: int,
    subtitle_max_words_on_screen: int,
    subtitle_position: str,
    subtitle_animation_style: str,
    subtitle_jump_scale_percent: int,
) -> SubtitleStyle:
    return SubtitleStyle(
        font_family=subtitle_font_family,
        font_style=subtitle_font_style,
        font_color=subtitle_font_color,
        font_size=subtitle_font_size,
        outline_enabled=subtitle_outline_enabled,
        outline_color=subtitle_outline_color,
        outline_width=subtitle_outline_width,
        max_words_on_screen=subtitle_max_words_on_screen,
        position=subtitle_position,
        animation_style=subtitle_animation_style,
        jump_scale_percent=subtitle_jump_scale_percent,
    )


def build_subtitle_settings_payload(
    subtitle_mode: str,
    subtitle_style: SubtitleStyle,
) -> dict:
    return {
        "subtitle_mode": subtitle_mode,
        "subtitle_font_family": subtitle_style.font_family,
        "subtitle_font_style": subtitle_style.font_style,
        "subtitle_font_color": subtitle_style.font_color,
        "subtitle_outline_enabled": subtitle_style.outline_enabled,
        "subtitle_outline_color": subtitle_style.outline_color,
        "subtitle_outline_width": subtitle_style.outline_width,
        "subtitle_font_size": subtitle_style.font_size,
        "subtitle_max_words_on_screen": subtitle_style.max_words_on_screen,
        "subtitle_position": subtitle_style.position,
        "subtitle_animation_style": subtitle_style.animation_style,
        "subtitle_jump_scale_percent": subtitle_style.jump_scale_percent,
    }


def get_clip_bounds_for_subtitles(
    trim_mode: str,
    trim_start_seconds: float | None,
    trim_end_seconds: float | None,
) -> tuple[float, float | None]:
    if trim_mode != "manual_range":
        return 0.0, None

    if trim_start_seconds is None or trim_end_seconds is None:
        raise HTTPException(
            status_code=400,
            detail="trim_start_seconds and trim_end_seconds are required for subtitles on trimmed video.",
        )

    return trim_start_seconds, trim_end_seconds


def validate_pipeline_settings(
    processing_mode: str,
    llm_model_name: str | None,
    trim_mode: str,
    trim_start_seconds: float | None,
    trim_end_seconds: float | None,
    video_layout_preset: str,
    subtitle_mode: str,
    subtitle_font_family: str,
    subtitle_font_style: str,
    subtitle_font_color: str,
    subtitle_outline_enabled: bool,
    subtitle_outline_color: str,
    subtitle_outline_width: int,
    subtitle_font_size: int,
    subtitle_max_words_on_screen: int,
    subtitle_position: str,
    subtitle_animation_style: str,
    subtitle_jump_scale_percent: int,
) -> None:
    if processing_mode not in SUPPORTED_PROCESSING_MODES:
        raise HTTPException(
            status_code=400,
            detail="Invalid processing_mode. Expected 'manual' or 'llm'.",
        )

    if processing_mode == "llm":
        if not llm_model_name:
            raise HTTPException(
                status_code=400,
                detail="llm_model_name is required when processing_mode='llm'.",
            )

        if not chat_model_exists(llm_model_name):
            raise HTTPException(
                status_code=400,
                detail=f"LLM model is not available in database: {llm_model_name}",
            )

    if trim_mode not in SUPPORTED_TRIM_MODES:
        raise HTTPException(
            status_code=400,
            detail="Invalid trim_mode. Expected 'no_trim' or 'manual_range'.",
        )

    if processing_mode == "llm" and trim_mode == "manual_range":
        raise HTTPException(
            status_code=400,
            detail="Manual trimming is available only in manual mode for now.",
        )

    if trim_mode == "manual_range":
        if trim_start_seconds is None or trim_end_seconds is None:
            raise HTTPException(
                status_code=400,
                detail="trim_start_seconds and trim_end_seconds are required when trim_mode='manual_range'.",
            )

        if trim_start_seconds < 0:
            raise HTTPException(
                status_code=400,
                detail="trim_start_seconds must be >= 0.",
            )

        if trim_end_seconds <= trim_start_seconds:
            raise HTTPException(
                status_code=400,
                detail="trim_end_seconds must be greater than trim_start_seconds.",
            )

    if video_layout_preset not in SUPPORTED_VIDEO_LAYOUT_PRESETS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video_layout_preset: {video_layout_preset}",
        )

    if subtitle_mode not in SUPPORTED_SUBTITLE_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported subtitle_mode: {subtitle_mode}",
        )

    if not is_subtitle_mode_enabled(subtitle_mode):
        return

    if subtitle_font_family not in SUPPORTED_SUBTITLE_FONT_FAMILIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported subtitle_font_family: {subtitle_font_family}",
        )

    if subtitle_font_style not in SUPPORTED_SUBTITLE_FONT_STYLES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported subtitle_font_style: {subtitle_font_style}",
        )

    if subtitle_position not in SUPPORTED_SUBTITLE_POSITIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported subtitle_position: {subtitle_position}",
        )

    if subtitle_animation_style not in SUPPORTED_SUBTITLE_ANIMATION_STYLES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported subtitle_animation_style: {subtitle_animation_style}",
        )

    ensure_hex_color(subtitle_font_color, "subtitle_font_color")
    ensure_hex_color(subtitle_outline_color, "subtitle_outline_color")

    subtitle_style = build_subtitle_style(
        subtitle_font_family=subtitle_font_family,
        subtitle_font_style=subtitle_font_style,
        subtitle_font_color=subtitle_font_color,
        subtitle_outline_enabled=subtitle_outline_enabled,
        subtitle_outline_color=subtitle_outline_color,
        subtitle_outline_width=subtitle_outline_width,
        subtitle_font_size=subtitle_font_size,
        subtitle_max_words_on_screen=subtitle_max_words_on_screen,
        subtitle_position=subtitle_position,
        subtitle_animation_style=subtitle_animation_style,
        subtitle_jump_scale_percent=subtitle_jump_scale_percent,
    )

    try:
        validate_subtitle_style(subtitle_style)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@router.post("/start")
def start_video_pipeline(
    processing_mode: str = Form(...),
    llm_model_name: str | None = Form(None),

    trim_mode: str = Form("no_trim"),
    trim_start_seconds_raw: str | None = Form(None, alias="trim_start_seconds"),
    trim_end_seconds_raw: str | None = Form(None, alias="trim_end_seconds"),

    source_video_file: UploadFile = File(...),
    video_layout_preset: str = Form(...),
    subtitle_mode: str = Form("off"),
    subtitle_font_family: str = Form("Arial"),
    subtitle_font_style: str = Form("bold"),
    subtitle_font_color: str = Form("#ffffff"),
    subtitle_outline_enabled: bool = Form(True),
    subtitle_outline_color: str = Form("#000000"),
    subtitle_outline_width: int = Form(4),
    subtitle_font_size: int = Form(64),
    subtitle_max_words_on_screen: int = Form(5),
    subtitle_position: str = Form("three_quarters_bottom"),
    subtitle_animation_style: str = Form("word_by_word"),
    subtitle_jump_scale_percent: int = Form(105),
) -> dict:
    settings = get_settings()

    trim_start_seconds = parse_optional_float(
        trim_start_seconds_raw,
        "trim_start_seconds",
    )
    trim_end_seconds = parse_optional_float(
        trim_end_seconds_raw,
        "trim_end_seconds",
    )

    validate_pipeline_settings(
        processing_mode=processing_mode,
        llm_model_name=llm_model_name,
        trim_mode=trim_mode,
        trim_start_seconds=trim_start_seconds,
        trim_end_seconds=trim_end_seconds,
        video_layout_preset=video_layout_preset,
        subtitle_mode=subtitle_mode,
        subtitle_font_family=subtitle_font_family,
        subtitle_font_style=subtitle_font_style,
        subtitle_font_color=subtitle_font_color,
        subtitle_outline_enabled=subtitle_outline_enabled,
        subtitle_outline_color=subtitle_outline_color,
        subtitle_outline_width=subtitle_outline_width,
        subtitle_font_size=subtitle_font_size,
        subtitle_max_words_on_screen=subtitle_max_words_on_screen,
        subtitle_position=subtitle_position,
        subtitle_animation_style=subtitle_animation_style,
        subtitle_jump_scale_percent=subtitle_jump_scale_percent,
    )

    subtitle_style = build_subtitle_style(
        subtitle_font_family=subtitle_font_family,
        subtitle_font_style=subtitle_font_style,
        subtitle_font_color=subtitle_font_color,
        subtitle_outline_enabled=subtitle_outline_enabled,
        subtitle_outline_color=subtitle_outline_color,
        subtitle_outline_width=subtitle_outline_width,
        subtitle_font_size=subtitle_font_size,
        subtitle_max_words_on_screen=subtitle_max_words_on_screen,
        subtitle_position=subtitle_position,
        subtitle_animation_style=subtitle_animation_style,
        subtitle_jump_scale_percent=subtitle_jump_scale_percent,
    )
    subtitles_enabled = is_subtitle_mode_enabled(subtitle_mode)
    upload_settings = {
        "processing_mode": processing_mode,
        "llm_model_name": llm_model_name if processing_mode == "llm" else None,
        "trim_mode": trim_mode,
        "trim_start_seconds": trim_start_seconds if trim_mode == "manual_range" else None,
        "trim_end_seconds": trim_end_seconds if trim_mode == "manual_range" else None,
        "video_layout_preset": video_layout_preset,
        **build_subtitle_settings_payload(
            subtitle_mode=subtitle_mode,
            subtitle_style=subtitle_style,
        ),
    }

    save_upload_settings(upload_settings)

    reset_storage()

    original_filename = source_video_file.filename or "video"
    suffix = Path(original_filename).suffix.lower()
    stored_filename = f"{uuid4().hex}{suffix}"

    upload_path = UPLOADS_DIR / stored_filename
    trimmed_path = TEMP_DIR / "trimmed.mp4"
    formatted_path = TEMP_DIR / "formatted.mp4"
    audio_path = TEMP_DIR / "audio" / "source.wav"
    transcripts_dir = TEMP_DIR / "transcripts"
    words_json_path = transcripts_dir / "source_words.json"
    ass_subtitles_path = TEMP_DIR / "subtitles" / "source.ass"
    final_output_path = get_final_output_path()

    with upload_path.open("wb") as buffer:
        shutil.copyfileobj(source_video_file.file, buffer)

    pipeline_steps = []

    current_input_path = upload_path

    if trim_mode == "manual_range":
        cut_result = cut_video_by_time(
            input_path=current_input_path,
            output_path=trimmed_path,
            start_seconds=trim_start_seconds,
            end_seconds=trim_end_seconds,
            ffmpeg_bin_path=FFMPEG_BIN_PATH,
        )

        pipeline_steps.append(
            {
                "step": "manual_trim",
                "result": cut_result,
            }
        )

        current_input_path = trimmed_path

    layout_output_path = formatted_path if subtitles_enabled else final_output_path

    format_result = apply_video_layout(
        input_path=current_input_path,
        output_path=layout_output_path,
        video_layout_preset=video_layout_preset,
        ffmpeg_bin_path=FFMPEG_BIN_PATH,
        target_width=1080,
        target_height=1920,
    )

    pipeline_steps.append(
        {
            "step": "video_layout",
            "result": format_result,
        }
    )

    if subtitles_enabled:
        audio_result = extract_audio_to_wav(
            input_video_path=upload_path,
            output_audio_path=audio_path,
            ffmpeg_bin_path=FFMPEG_BIN_PATH,
            sample_rate=16000,
        )

        pipeline_steps.append(
            {
                "step": "source_audio_extraction",
                "result": audio_result,
            }
        )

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

        pipeline_steps.append(
            {
                "step": "source_transcription",
                "result": transcription_result,
            }
        )

        subtitle_clip_start, subtitle_clip_end = get_clip_bounds_for_subtitles(
            trim_mode=trim_mode,
            trim_start_seconds=trim_start_seconds,
            trim_end_seconds=trim_end_seconds,
        )

        subtitle_result = render_subtitles_from_words_json(
            input_video_path=layout_output_path,
            words_json_path=words_json_path,
            output_video_path=final_output_path,
            ass_output_path=ass_subtitles_path,
            style=subtitle_style,
            ffmpeg_bin_path=FFMPEG_BIN_PATH,
            clip_start_seconds=subtitle_clip_start,
            clip_end_seconds=subtitle_clip_end,
        )

        pipeline_steps.append(
            {
                "step": "subtitle_render",
                "result": subtitle_result,
            }
        )

    return {
        "status": "ok",
        "message": "Видео успешно обработано.",
        "download_url": "/api/videos/download",
        "settings": upload_settings,
        "file": {
            "original_filename": original_filename,
            "stored_filename": stored_filename,
            "upload_path": str(upload_path),
            "final_output_path": str(final_output_path),
        },
        "pipeline_steps": pipeline_steps,
    }


@router.get("/download")
def download_final_video():
    final_output_path = get_final_output_path()

    if not final_output_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Final video not found. Run the pipeline first.",
        )

    return FileResponse(
        path=str(final_output_path),
        media_type="video/mp4",
        filename="neuratube_final.mp4",
    )
