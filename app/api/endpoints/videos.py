from pathlib import Path
import json
import shutil
from threading import Thread
from typing import Any
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi import APIRouter, Body, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.core.config import get_settings
from app.core.paths import FFMPEG_BIN_PATH, OUTPUT_DIR
from app.db.repositories.llm_models_repo import (
    chat_model_exists,
    get_available_chat_model,
)
from app.services.ffmpeg.audio import extract_audio_to_wav
from app.services.ffmpeg.cutting import cut_video_by_time
from app.services.ffmpeg.format import (
    SUPPORTED_VIDEO_LAYOUT_PRESETS,
    VIDEO_LAYOUT_VERTICAL_REACTION_SPLIT,
    apply_reaction_video_layout,
    apply_video_layout,
    is_reaction_video_layout,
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
from app.services.upload_form_state import (
    create_upload_profile,
    delete_upload_profile,
    load_upload_profiles_state,
    normalize_upload_settings,
    save_upload_settings,
    select_upload_profile,
)
from app.services.llm_clip_planner import plan_clip_ranges_with_llm
from app.services.video_job_state import (
    JOB_KIND_PIPELINE,
    JOB_KIND_TRANSCRIPT,
    JOB_STATUS_FAILED,
    JOB_STATUS_RUNNING,
    JOB_STATUS_SUCCEEDED,
    create_video_job,
    get_job_output_dir,
    get_job_temp_dir,
    get_job_upload_dir,
    get_latest_video_job,
    get_video_job,
    update_video_job,
    update_video_job_file,
    utc_now_iso,
)
from app.services.whisper.transcribe import transcribe_audio_with_word_timestamps


router = APIRouter(prefix="/videos", tags=["videos"])


SUPPORTED_PROCESSING_MODES = {"manual", "llm"}
SUPPORTED_TRIM_MODES = {
    "no_trim",
    "manual_range",
}

FINAL_OUTPUT_FILENAME = "final.mp4"
FINAL_OUTPUT_ZIP_FILENAME = "neuratube_results.zip"
TRANSCRIPTS_ZIP_FILENAME = "transcripts.zip"


def get_final_output_path() -> Path:
    return OUTPUT_DIR / FINAL_OUTPUT_FILENAME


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


def parse_optional_int(value: str | None, field_name: str) -> int | None:
    if value is None or value == "":
        return None

    try:
        return int(value)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} must be an integer.",
        ) from exc


def normalize_form_list(values: list[str] | str | None) -> list[str]:
    if values is None:
        return []

    if isinstance(values, list):
        return values

    return [values]


def parse_trim_ranges(
    trim_mode: str,
    trim_starts_raw: list[str] | str | None,
    trim_ends_raw: list[str] | str | None,
) -> list[dict[str, float]]:
    if trim_mode != "manual_range":
        return []

    starts = normalize_form_list(trim_starts_raw)
    ends = normalize_form_list(trim_ends_raw)

    if len(starts) != len(ends):
        raise HTTPException(
            status_code=400,
            detail="Each trim range must include both start and end.",
        )

    trim_ranges: list[dict[str, float]] = []

    for index, (start_raw, end_raw) in enumerate(zip(starts, ends), start=1):
        start_seconds = parse_optional_float(
            start_raw,
            f"trim range #{index} start_seconds",
        )
        end_seconds = parse_optional_float(
            end_raw,
            f"trim range #{index} end_seconds",
        )

        if start_seconds is None or end_seconds is None:
            raise HTTPException(
                status_code=400,
                detail=f"Trim range #{index} requires both start and end.",
            )

        trim_ranges.append(
            {
                "start_seconds": start_seconds,
                "end_seconds": end_seconds,
            }
        )

    return trim_ranges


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
) -> dict[str, Any]:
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


def get_clip_ranges_for_subtitles(
    trim_mode: str,
    trim_ranges: list[dict[str, float]],
) -> list[dict[str, float]] | None:
    if trim_mode != "manual_range":
        return None

    if not trim_ranges:
        raise HTTPException(
            status_code=400,
            detail="At least one trim range is required for subtitles on trimmed video.",
        )

    return trim_ranges


def validate_pipeline_settings(
    processing_mode: str,
    llm_model_name: str | None,
    llm_system_prompt: str | None,
    llm_clip_duration_min_seconds: float | None,
    llm_clip_duration_max_seconds: float | None,
    llm_clip_count_enabled: bool,
    llm_clip_count: int | None,
    trim_mode: str,
    trim_ranges: list[dict[str, float]],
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

        if not llm_system_prompt or not llm_system_prompt.strip():
            raise HTTPException(
                status_code=400,
                detail="llm_system_prompt is required when processing_mode='llm'.",
            )

        if llm_clip_duration_min_seconds is None or llm_clip_duration_min_seconds <= 0:
            raise HTTPException(
                status_code=400,
                detail="llm_clip_duration_min_seconds must be greater than 0.",
            )

        if (
            llm_clip_duration_max_seconds is None
            or llm_clip_duration_max_seconds < llm_clip_duration_min_seconds
        ):
            raise HTTPException(
                status_code=400,
                detail="llm_clip_duration_max_seconds must be greater than or equal to minimum.",
            )

        if not chat_model_exists(llm_model_name):
            raise HTTPException(
                status_code=400,
                detail=f"LLM model is not available in database: {llm_model_name}",
            )

        if llm_clip_count_enabled:
            if llm_clip_count is None or llm_clip_count < 1:
                raise HTTPException(
                    status_code=400,
                    detail="llm_clip_count must be greater than 0 when enabled.",
                )

    if trim_mode not in SUPPORTED_TRIM_MODES:
        raise HTTPException(
            status_code=400,
            detail="Invalid trim_mode. Expected 'no_trim' or 'manual_range'.",
        )

    if processing_mode == "manual" and trim_mode == "manual_range":
        if not trim_ranges:
            raise HTTPException(
                status_code=400,
                detail="At least one trim range is required when trim_mode='manual_range'.",
            )

        for index, trim_range in enumerate(trim_ranges, start=1):
            trim_start_seconds = trim_range["start_seconds"]
            trim_end_seconds = trim_range["end_seconds"]

            if trim_start_seconds < 0:
                raise HTTPException(
                    status_code=400,
                    detail=f"Trim range #{index} start must be >= 0.",
                )

            if trim_end_seconds <= trim_start_seconds:
                raise HTTPException(
                    status_code=400,
                    detail=f"Trim range #{index} end must be greater than start.",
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


def build_upload_settings(
    processing_mode: str,
    llm_model_name: str | None,
    llm_system_prompt: str | None,
    llm_clip_duration_min_seconds: float | None,
    llm_clip_duration_max_seconds: float | None,
    llm_clip_count_enabled: bool,
    llm_clip_count: int | None,
    trim_mode: str,
    trim_ranges: list[dict[str, float]],
    video_layout_preset: str,
    subtitle_mode: str,
    subtitle_style: SubtitleStyle,
) -> dict[str, Any]:
    first_range = trim_ranges[0] if trim_mode == "manual_range" and trim_ranges else None

    return normalize_upload_settings(
        {
            "processing_mode": processing_mode,
            "llm_model_name": llm_model_name if processing_mode == "llm" else None,
            "llm_system_prompt": (
                llm_system_prompt.strip()
                if processing_mode == "llm" and llm_system_prompt
                else ""
            ),
            "llm_clip_duration_min_seconds": llm_clip_duration_min_seconds,
            "llm_clip_duration_max_seconds": llm_clip_duration_max_seconds,
            "llm_clip_count_enabled": llm_clip_count_enabled,
            "llm_clip_count": llm_clip_count,
            "trim_mode": trim_mode,
            "trim_start_seconds": (
                first_range["start_seconds"] if first_range else None
            ),
            "trim_end_seconds": first_range["end_seconds"] if first_range else None,
            "trim_ranges": trim_ranges if trim_mode == "manual_range" else [],
            "video_layout_preset": video_layout_preset,
            **build_subtitle_settings_payload(
                subtitle_mode=subtitle_mode,
                subtitle_style=subtitle_style,
            ),
        }
    )


def copy_uploaded_video_to_job(
    source_video_file: UploadFile,
    job_id: str,
) -> tuple[str, str, Path]:
    original_filename = source_video_file.filename or "video"
    suffix = Path(original_filename).suffix.lower()
    stored_filename = f"{uuid4().hex}{suffix}"
    upload_dir = get_job_upload_dir(job_id)
    upload_path = upload_dir / stored_filename

    upload_dir.mkdir(parents=True, exist_ok=True)

    with upload_path.open("wb") as buffer:
        shutil.copyfileobj(source_video_file.file, buffer)

    return original_filename, stored_filename, upload_path


def start_daemon_thread(target, *args: Any) -> None:
    Thread(target=target, args=args, daemon=True).start()


def build_transcripts_zip(
    transcript_paths: dict[str, Any],
    zip_path: Path,
) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as archive:
        for key in ("words_json_path", "segments_json_path", "full_json_path"):
            transcript_path = Path(str(transcript_paths[key]))
            archive.write(transcript_path, arcname=transcript_path.name)

    return zip_path


def build_final_videos_zip(
    final_video_paths: list[Path],
    zip_path: Path,
) -> Path:
    if not final_video_paths:
        raise ValueError("At least one final video is required for archive.")

    zip_path.parent.mkdir(parents=True, exist_ok=True)

    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as archive:
        for index, video_path in enumerate(final_video_paths, start=1):
            archive.write(video_path, arcname=f"neuratube_clip_{index:03d}.mp4")

    return zip_path


def load_json_file(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def mark_job_failed(job_id: str, error: Exception) -> None:
    update_video_job(
        job_id,
        status=JOB_STATUS_FAILED,
        message=str(error),
        error=str(error),
        finished_at=utc_now_iso(),
    )


def run_video_pipeline_job(
    job_id: str,
    upload_path: str,
    upload_settings: dict[str, Any],
    original_filename: str,
    stored_filename: str,
    reaction_video_path: str | None = None,
) -> None:
    app_settings = get_settings()
    upload_path = Path(upload_path)
    reaction_input_path = Path(reaction_video_path) if reaction_video_path else None
    job_output_dir = get_job_output_dir(job_id)
    job_temp_dir = get_job_temp_dir(job_id)
    audio_path = job_temp_dir / "audio" / "source.wav"
    transcripts_dir = job_output_dir / "transcripts"
    words_json_path = transcripts_dir / "source_words.json"
    final_videos_dir = job_output_dir / "videos"
    final_archive_path = job_output_dir / FINAL_OUTPUT_ZIP_FILENAME
    pipeline_steps: list[dict[str, Any]] = []
    final_video_paths: list[Path] = []

    try:
        update_video_job(
            job_id,
            status=JOB_STATUS_RUNNING,
            message="Обработка видео запущена.",
            started_at=utc_now_iso(),
        )
        update_video_job_file(
            job_id,
            original_filename=original_filename,
            stored_filename=stored_filename,
            upload_path=str(upload_path),
            final_archive_path=str(final_archive_path),
        )

        processing_mode = upload_settings["processing_mode"]
        trim_mode = upload_settings["trim_mode"]
        trim_ranges = upload_settings.get("trim_ranges") or []
        subtitles_enabled = is_subtitle_mode_enabled(upload_settings["subtitle_mode"])
        transcription_result: dict[str, Any] | None = None
        subtitle_style = build_subtitle_style(
            subtitle_font_family=upload_settings["subtitle_font_family"],
            subtitle_font_style=upload_settings["subtitle_font_style"],
            subtitle_font_color=upload_settings["subtitle_font_color"],
            subtitle_outline_enabled=upload_settings["subtitle_outline_enabled"],
            subtitle_outline_color=upload_settings["subtitle_outline_color"],
            subtitle_outline_width=upload_settings["subtitle_outline_width"],
            subtitle_font_size=upload_settings["subtitle_font_size"],
            subtitle_max_words_on_screen=upload_settings["subtitle_max_words_on_screen"],
            subtitle_position=upload_settings["subtitle_position"],
            subtitle_animation_style=upload_settings["subtitle_animation_style"],
            subtitle_jump_scale_percent=upload_settings["subtitle_jump_scale_percent"],
        )

        if subtitles_enabled or processing_mode == "llm":
            update_video_job_file(job_id, transcripts_dir=str(transcripts_dir))

            update_video_job(job_id, message="Извлекаю аудио для распознавания.")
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
            update_video_job(job_id, pipeline_steps=pipeline_steps)

            update_video_job(job_id, message="Распознаю текст.")
            transcription_result = transcribe_audio_with_word_timestamps(
                audio_path=audio_path,
                output_dir=transcripts_dir,
                model_name=app_settings.whisper_model_name,
                device=app_settings.whisper_device,
                compute_type=app_settings.whisper_compute_type,
                batch_size=app_settings.whisper_batch_size,
                language=app_settings.whisper_language or None,
                backend=app_settings.whisper_backend,
                output_basename="source",
            )
            pipeline_steps.append(
                {
                    "step": "source_transcription",
                    "result": transcription_result,
                }
            )
            update_video_job(job_id, pipeline_steps=pipeline_steps)

        if processing_mode == "llm":
            if transcription_result is None:
                raise RuntimeError("Transcription is required for LLM clip planning.")

            chat_model = get_available_chat_model(upload_settings["llm_model_name"])

            if chat_model is None:
                raise RuntimeError(
                    f"LLM model is not available: {upload_settings['llm_model_name']}"
                )

            update_video_job(job_id, message="LLM подбирает тайминги клипов.")
            segments = load_json_file(transcription_result["segments_json_path"])
            llm_result = plan_clip_ranges_with_llm(
                provider=chat_model["provider"],
                model_name=chat_model["model_name"],
                user_system_prompt=upload_settings["llm_system_prompt"],
                segments=segments,
                min_duration_seconds=float(
                    upload_settings["llm_clip_duration_min_seconds"]
                ),
                max_duration_seconds=float(
                    upload_settings["llm_clip_duration_max_seconds"]
                ),
                clip_count=(
                    int(upload_settings["llm_clip_count"])
                    if upload_settings.get("llm_clip_count_enabled")
                    else None
                ),
                ollama_base_url=app_settings.ollama_base_url,
            )
            pipeline_steps.append(
                {
                    "step": "llm_clip_planning",
                    "result": llm_result,
                }
            )
            trim_ranges = llm_result["trim_ranges"]
            trim_mode = "manual_range"
            first_range = trim_ranges[0]
            upload_settings = {
                **upload_settings,
                "trim_mode": trim_mode,
                "trim_ranges": trim_ranges,
                "trim_start_seconds": first_range["start_seconds"],
                "trim_end_seconds": first_range["end_seconds"],
            }
            update_video_job(
                job_id,
                settings=upload_settings,
                pipeline_steps=pipeline_steps,
            )

        clip_ranges: list[dict[str, float] | None]

        if trim_mode == "manual_range":
            clip_ranges = trim_ranges
        else:
            clip_ranges = [None]

        for clip_index, clip_range in enumerate(clip_ranges, start=1):
            clip_label = f"{clip_index:03d}"
            update_video_job(
                job_id,
                message=f"Собираю клип {clip_index} из {len(clip_ranges)}.",
            )

            current_input_path = upload_path

            if clip_range is not None:
                clipped_path = job_temp_dir / "clips" / f"source_{clip_label}.mp4"
                cut_result = cut_video_by_time(
                    input_path=upload_path,
                    output_path=clipped_path,
                    start_seconds=float(clip_range["start_seconds"]),
                    end_seconds=float(clip_range["end_seconds"]),
                    ffmpeg_bin_path=FFMPEG_BIN_PATH,
                )
                pipeline_steps.append(
                    {
                        "step": "manual_trim",
                        "clip_index": clip_index,
                        "result": cut_result,
                    }
                )
                update_video_job(job_id, pipeline_steps=pipeline_steps)
                current_input_path = clipped_path

            final_output_path = final_videos_dir / f"final_{clip_label}.mp4"
            layout_output_path = (
                job_temp_dir / "formatted" / f"formatted_{clip_label}.mp4"
                if subtitles_enabled
                else final_output_path
            )

            if is_reaction_video_layout(upload_settings["video_layout_preset"]):
                if reaction_input_path is None:
                    raise RuntimeError(
                        "Reaction video is required for selected layout."
                    )

                clip_duration_seconds = (
                    float(clip_range["end_seconds"])
                    - float(clip_range["start_seconds"])
                    if clip_range is not None
                    else None
                )
                format_result = apply_reaction_video_layout(
                    input_path=current_input_path,
                    reaction_input_path=reaction_input_path,
                    output_path=layout_output_path,
                    ffmpeg_bin_path=FFMPEG_BIN_PATH,
                    duration_seconds=clip_duration_seconds,
                    target_width=1080,
                    target_height=1920,
                )
            else:
                format_result = apply_video_layout(
                    input_path=current_input_path,
                    output_path=layout_output_path,
                    video_layout_preset=upload_settings["video_layout_preset"],
                    ffmpeg_bin_path=FFMPEG_BIN_PATH,
                    target_width=1080,
                    target_height=1920,
                )
            pipeline_steps.append(
                {
                    "step": "video_layout",
                    "clip_index": clip_index,
                    "result": format_result,
                }
            )
            update_video_job(job_id, pipeline_steps=pipeline_steps)

            if subtitles_enabled:
                subtitle_result = render_subtitles_from_words_json(
                    input_video_path=layout_output_path,
                    words_json_path=words_json_path,
                    output_video_path=final_output_path,
                    ass_output_path=(
                        job_temp_dir / "subtitles" / f"source_{clip_label}.ass"
                    ),
                    style=subtitle_style,
                    ffmpeg_bin_path=FFMPEG_BIN_PATH,
                    clip_ranges=[clip_range] if clip_range is not None else None,
                )
                pipeline_steps.append(
                    {
                        "step": "subtitle_render",
                        "clip_index": clip_index,
                        "result": subtitle_result,
                    }
                )
                update_video_job(job_id, pipeline_steps=pipeline_steps)

            final_video_paths.append(final_output_path)

        build_final_videos_zip(final_video_paths, final_archive_path)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(final_video_paths[0], get_final_output_path())
        shutil.copyfile(final_archive_path, OUTPUT_DIR / FINAL_OUTPUT_ZIP_FILENAME)

        update_video_job_file(
            job_id,
            final_output_path=str(final_video_paths[0]),
            final_output_paths=[str(path) for path in final_video_paths],
            final_archive_path=str(final_archive_path),
        )
        update_video_job(
            job_id,
            status=JOB_STATUS_SUCCEEDED,
            message="Видео успешно обработано.",
            download_url=f"/api/videos/download?job_id={job_id}",
            pipeline_steps=pipeline_steps,
            finished_at=utc_now_iso(),
        )
    except Exception as exc:
        mark_job_failed(job_id, exc)


def run_transcript_job(
    job_id: str,
    upload_path: str,
    original_filename: str,
    stored_filename: str,
) -> None:
    app_settings = get_settings()
    upload_path = Path(upload_path)
    job_output_dir = get_job_output_dir(job_id)
    job_temp_dir = get_job_temp_dir(job_id)
    audio_path = job_temp_dir / "audio" / "source.wav"
    transcripts_dir = job_output_dir / "transcripts"
    zip_path = job_output_dir / TRANSCRIPTS_ZIP_FILENAME
    pipeline_steps: list[dict[str, Any]] = []

    try:
        update_video_job(
            job_id,
            status=JOB_STATUS_RUNNING,
            message="Транскрипция запущена.",
            started_at=utc_now_iso(),
        )
        update_video_job_file(
            job_id,
            original_filename=original_filename,
            stored_filename=stored_filename,
            upload_path=str(upload_path),
            transcripts_dir=str(transcripts_dir),
        )

        update_video_job(job_id, message="Извлекаю аудио для распознавания.")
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
        update_video_job(job_id, pipeline_steps=pipeline_steps)

        update_video_job(job_id, message="Распознаю текст.")
        transcription_result = transcribe_audio_with_word_timestamps(
            audio_path=audio_path,
            output_dir=transcripts_dir,
            model_name=app_settings.whisper_model_name,
            device=app_settings.whisper_device,
            compute_type=app_settings.whisper_compute_type,
            batch_size=app_settings.whisper_batch_size,
            language=app_settings.whisper_language or None,
            backend=app_settings.whisper_backend,
            output_basename="source",
        )
        pipeline_steps.append(
            {
                "step": "source_transcription",
                "result": transcription_result,
            }
        )

        build_transcripts_zip(
            transcript_paths=transcription_result,
            zip_path=zip_path,
        )

        update_video_job(
            job_id,
            status=JOB_STATUS_SUCCEEDED,
            message="Транскрипция готова.",
            transcript_download_url=f"/api/videos/transcripts/download?job_id={job_id}",
            pipeline_steps=pipeline_steps,
            finished_at=utc_now_iso(),
        )
    except Exception as exc:
        mark_job_failed(job_id, exc)


@router.post("/settings/profiles")
def create_settings_profile(payload: dict[str, Any] = Body(...)) -> dict:
    try:
        profile = create_upload_profile(
            name=str(payload.get("name") or ""),
            settings=(
                payload.get("settings")
                if isinstance(payload.get("settings"), dict)
                else None
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "status": "ok",
        "profile": profile,
        "profiles_state": load_upload_profiles_state(),
    }


@router.delete("/settings/profiles/{profile_id}")
def delete_settings_profile(profile_id: str) -> dict:
    try:
        state = delete_upload_profile(profile_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "status": "ok",
        "profiles_state": state,
    }


@router.post("/settings/profiles/select")
def select_settings_profile(payload: dict[str, Any] = Body(...)) -> dict:
    try:
        state = select_upload_profile(str(payload.get("profile_id") or ""))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "status": "ok",
        "profiles_state": state,
    }


@router.post("/start")
def start_video_pipeline(
    processing_mode: str = Form(...),
    llm_model_name: str | None = Form(None),
    llm_system_prompt: str | None = Form(None),
    llm_clip_duration_min_seconds_raw: str | None = Form(
        None,
        alias="llm_clip_duration_min_seconds",
    ),
    llm_clip_duration_max_seconds_raw: str | None = Form(
        None,
        alias="llm_clip_duration_max_seconds",
    ),
    llm_clip_count_enabled: bool = Form(False),
    llm_clip_count_raw: str | None = Form(None, alias="llm_clip_count"),
    settings_profile_id: str | None = Form(None),

    trim_mode: str = Form("no_trim"),
    trim_start_seconds_raw: list[str] | None = Form(None, alias="trim_start_seconds"),
    trim_end_seconds_raw: list[str] | None = Form(None, alias="trim_end_seconds"),

    source_video_file: UploadFile = File(...),
    reaction_video_file: UploadFile | None = File(None),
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
    subtitle_animation_style: str = Form("word_sequence"),
    subtitle_jump_scale_percent: int = Form(105),
) -> dict:
    llm_clip_duration_min_seconds = parse_optional_float(
        llm_clip_duration_min_seconds_raw,
        "llm_clip_duration_min_seconds",
    )
    llm_clip_duration_max_seconds = parse_optional_float(
        llm_clip_duration_max_seconds_raw,
        "llm_clip_duration_max_seconds",
    )
    llm_clip_count = parse_optional_int(
        llm_clip_count_raw,
        "llm_clip_count",
    )
    trim_ranges = parse_trim_ranges(
        trim_mode=trim_mode,
        trim_starts_raw=trim_start_seconds_raw,
        trim_ends_raw=trim_end_seconds_raw,
    )

    validate_pipeline_settings(
        processing_mode=processing_mode,
        llm_model_name=llm_model_name,
        llm_system_prompt=llm_system_prompt,
        llm_clip_duration_min_seconds=llm_clip_duration_min_seconds,
        llm_clip_duration_max_seconds=llm_clip_duration_max_seconds,
        llm_clip_count_enabled=llm_clip_count_enabled,
        llm_clip_count=llm_clip_count,
        trim_mode=trim_mode,
        trim_ranges=trim_ranges,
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

    if is_reaction_video_layout(video_layout_preset):
        if reaction_video_file is None or not reaction_video_file.filename:
            raise HTTPException(
                status_code=400,
                detail="reaction_video_file is required for reaction layout.",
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
    upload_settings = build_upload_settings(
        processing_mode=processing_mode,
        llm_model_name=llm_model_name,
        llm_system_prompt=llm_system_prompt,
        llm_clip_duration_min_seconds=llm_clip_duration_min_seconds,
        llm_clip_duration_max_seconds=llm_clip_duration_max_seconds,
        llm_clip_count_enabled=llm_clip_count_enabled,
        llm_clip_count=llm_clip_count,
        trim_mode=trim_mode,
        trim_ranges=trim_ranges,
        video_layout_preset=video_layout_preset,
        subtitle_mode=subtitle_mode,
        subtitle_style=subtitle_style,
    )

    save_upload_settings(upload_settings, profile_id=settings_profile_id)

    original_filename = source_video_file.filename or "video"
    job = create_video_job(
        kind=JOB_KIND_PIPELINE,
        settings=upload_settings,
        original_filename=original_filename,
    )
    job_id = job["id"]

    try:
        original_filename, stored_filename, upload_path = copy_uploaded_video_to_job(
            source_video_file=source_video_file,
            job_id=job_id,
        )
    except OSError as exc:
        mark_job_failed(job_id, exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    update_video_job_file(
        job_id,
        original_filename=original_filename,
        stored_filename=stored_filename,
        upload_path=str(upload_path),
    )
    reaction_upload_path: Path | None = None

    if reaction_video_file is not None and reaction_video_file.filename:
        try:
            (
                reaction_original_filename,
                reaction_stored_filename,
                reaction_upload_path,
            ) = copy_uploaded_video_to_job(
                source_video_file=reaction_video_file,
                job_id=job_id,
            )
        except OSError as exc:
            mark_job_failed(job_id, exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        update_video_job_file(
            job_id,
            reaction_original_filename=reaction_original_filename,
            reaction_stored_filename=reaction_stored_filename,
            reaction_upload_path=str(reaction_upload_path),
        )

    start_daemon_thread(
        run_video_pipeline_job,
        job_id,
        str(upload_path),
        upload_settings,
        original_filename,
        stored_filename,
        str(reaction_upload_path) if reaction_upload_path else None,
    )

    return {
        "status": "queued",
        "message": "Обработка поставлена в очередь.",
        "job_id": job_id,
        "status_url": f"/api/videos/jobs/{job_id}",
        "download_url": f"/api/videos/download?job_id={job_id}",
        "settings": upload_settings,
    }


@router.post("/transcribe")
def start_video_transcription(
    source_video_file: UploadFile = File(...),
) -> dict:
    original_filename = source_video_file.filename or "video"
    job = create_video_job(
        kind=JOB_KIND_TRANSCRIPT,
        settings={},
        original_filename=original_filename,
    )
    job_id = job["id"]

    try:
        original_filename, stored_filename, upload_path = copy_uploaded_video_to_job(
            source_video_file=source_video_file,
            job_id=job_id,
        )
    except OSError as exc:
        mark_job_failed(job_id, exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    update_video_job_file(
        job_id,
        original_filename=original_filename,
        stored_filename=stored_filename,
        upload_path=str(upload_path),
    )

    start_daemon_thread(
        run_transcript_job,
        job_id,
        str(upload_path),
        original_filename,
        stored_filename,
    )

    return {
        "status": "queued",
        "message": "Транскрипция поставлена в очередь.",
        "job_id": job_id,
        "status_url": f"/api/videos/jobs/{job_id}",
        "transcript_download_url": f"/api/videos/transcripts/download?job_id={job_id}",
    }


@router.get("/jobs/latest")
def get_latest_job_status(kind: str | None = None) -> dict:
    if kind and kind not in {JOB_KIND_PIPELINE, JOB_KIND_TRANSCRIPT}:
        raise HTTPException(status_code=400, detail=f"Unsupported job kind: {kind}")

    job = get_latest_video_job(kind=kind)

    return {
        "status": "ok" if job else "empty",
        "job": job,
    }


@router.get("/jobs/{job_id}")
def get_job_status(job_id: str) -> dict:
    job = get_video_job(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    return {
        "status": "ok",
        "job": job,
    }


@router.get("/download")
def download_final_video(job_id: str | None = None):
    if job_id:
        job = get_video_job(job_id)

        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")

        if job.get("status") != JOB_STATUS_SUCCEEDED:
            raise HTTPException(
                status_code=404,
                detail="Final video is not ready yet.",
            )
    else:
        job = get_latest_video_job(JOB_KIND_PIPELINE)

    final_archive_path: Path | None = None
    fallback_final_output_path: Path | None = None

    if job and job.get("status") == JOB_STATUS_SUCCEEDED:
        file_payload = job.get("file") if isinstance(job.get("file"), dict) else {}
        final_archive_path_raw = file_payload.get("final_archive_path")
        final_output_path_raw = file_payload.get("final_output_path")

        if final_archive_path_raw:
            final_archive_path = Path(final_archive_path_raw)

        if final_output_path_raw:
            fallback_final_output_path = Path(final_output_path_raw)

    if final_archive_path is None:
        final_archive_path = OUTPUT_DIR / FINAL_OUTPUT_ZIP_FILENAME

    if not final_archive_path.exists() and fallback_final_output_path is not None:
        if fallback_final_output_path.exists():
            build_final_videos_zip([fallback_final_output_path], final_archive_path)

    if not final_archive_path.exists() and get_final_output_path().exists():
        build_final_videos_zip([get_final_output_path()], final_archive_path)

    if not final_archive_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Final video archive not found. Run the pipeline first.",
        )

    return FileResponse(
        path=str(final_archive_path),
        media_type="application/zip",
        filename="neuratube_results.zip",
    )


@router.get("/transcripts/download")
def download_transcripts(job_id: str | None = None):
    job = get_video_job(job_id) if job_id else get_latest_video_job(JOB_KIND_TRANSCRIPT)

    if job is None or job.get("status") != JOB_STATUS_SUCCEEDED:
        raise HTTPException(
            status_code=404,
            detail="Transcripts are not ready yet.",
        )

    zip_path = get_job_output_dir(job["id"]) / TRANSCRIPTS_ZIP_FILENAME

    if not zip_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Transcript archive not found.",
        )

    return FileResponse(
        path=str(zip_path),
        media_type="application/zip",
        filename="neuratube_transcripts.zip",
    )
