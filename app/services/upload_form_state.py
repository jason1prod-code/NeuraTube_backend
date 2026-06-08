from __future__ import annotations

from pathlib import Path
import json
from typing import Any

from app.core.paths import BACKEND_DIR


UPLOAD_SETTINGS_PATH = BACKEND_DIR / "storage" / "settings" / "upload_form_settings.json"

DEFAULT_UPLOAD_SETTINGS: dict[str, Any] = {
    "processing_mode": "manual",
    "llm_model_name": None,
    "trim_mode": "no_trim",
    "trim_start_seconds": None,
    "trim_end_seconds": None,
    "video_layout_preset": "vertical_crop_center",
    "subtitle_mode": "off",
    "subtitle_font_family": "Arial",
    "subtitle_font_style": "bold",
    "subtitle_font_color": "#ffffff",
    "subtitle_outline_enabled": True,
    "subtitle_outline_color": "#000000",
    "subtitle_outline_width": 4,
    "subtitle_font_size": 64,
    "subtitle_max_words_on_screen": 5,
    "subtitle_position": "three_quarters_bottom",
    "subtitle_animation_style": "word_by_word",
    "subtitle_jump_scale_percent": 105,
}


def load_upload_settings() -> dict[str, Any]:
    if not UPLOAD_SETTINGS_PATH.exists():
        return DEFAULT_UPLOAD_SETTINGS.copy()

    try:
        with UPLOAD_SETTINGS_PATH.open("r", encoding="utf-8") as file:
            saved_settings = json.load(file)
    except (json.JSONDecodeError, OSError):
        return DEFAULT_UPLOAD_SETTINGS.copy()

    if not isinstance(saved_settings, dict):
        return DEFAULT_UPLOAD_SETTINGS.copy()

    return {
        **DEFAULT_UPLOAD_SETTINGS,
        **saved_settings,
    }


def save_upload_settings(settings: dict[str, Any]) -> None:
    UPLOAD_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with UPLOAD_SETTINGS_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {
                **DEFAULT_UPLOAD_SETTINGS,
                **settings,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )
