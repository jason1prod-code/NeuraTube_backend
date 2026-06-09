from __future__ import annotations

from pathlib import Path
from typing import Callable

from app.services.ffmpeg.format import (
    VideoEffectsSettings,
    apply_speed_variation_effect,
    apply_visual_effects,
)


def apply_mirror_filter(
    input_path: str | Path,
    output_path: str | Path,
    ffmpeg_bin_path: str,
    job_id: str | None = None,
    cancel_checker: Callable[[], bool] | None = None,
) -> dict:
    return apply_visual_effects(
        input_path=input_path,
        output_path=output_path,
        ffmpeg_bin_path=ffmpeg_bin_path,
        settings=VideoEffectsSettings(mirror_enabled=True),
        job_id=job_id,
        cancel_checker=cancel_checker,
    )


def apply_grain_filter(
    input_path: str | Path,
    output_path: str | Path,
    ffmpeg_bin_path: str,
    strength_percent: int,
    job_id: str | None = None,
    cancel_checker: Callable[[], bool] | None = None,
) -> dict:
    return apply_visual_effects(
        input_path=input_path,
        output_path=output_path,
        ffmpeg_bin_path=ffmpeg_bin_path,
        settings=VideoEffectsSettings(
            grain_enabled=True,
            grain_strength_percent=strength_percent,
        ),
        job_id=job_id,
        cancel_checker=cancel_checker,
    )


def apply_speed_variation_filter(
    input_path: str | Path,
    output_path: str | Path,
    ffmpeg_bin_path: str,
    strength_percent: int,
    job_id: str | None = None,
    cancel_checker: Callable[[], bool] | None = None,
) -> dict:
    return apply_speed_variation_effect(
        input_path=input_path,
        output_path=output_path,
        ffmpeg_bin_path=ffmpeg_bin_path,
        strength_percent=strength_percent,
        job_id=job_id,
        cancel_checker=cancel_checker,
    )


def apply_watermark_filter(
    input_path: str | Path,
    output_path: str | Path,
    ffmpeg_bin_path: str,
    watermark_image_path: str | Path,
    size_percent: int,
    position: str,
    opacity_percent: int,
    remove_background_enabled: bool,
    background_color: str,
    background_similarity_percent: int,
    job_id: str | None = None,
    cancel_checker: Callable[[], bool] | None = None,
) -> dict:
    return apply_visual_effects(
        input_path=input_path,
        output_path=output_path,
        ffmpeg_bin_path=ffmpeg_bin_path,
        settings=VideoEffectsSettings(
            watermark_enabled=True,
            watermark_size_percent=size_percent,
            watermark_position=position,
            watermark_opacity_percent=opacity_percent,
            watermark_remove_background_enabled=remove_background_enabled,
            watermark_background_color=background_color,
            watermark_background_similarity_percent=background_similarity_percent,
        ),
        watermark_image_path=watermark_image_path,
        job_id=job_id,
        cancel_checker=cancel_checker,
    )
