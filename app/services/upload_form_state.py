from __future__ import annotations

from pathlib import Path
import json
from uuid import uuid4
from typing import Any

from app.core.paths import BACKEND_DIR


UPLOAD_SETTINGS_PATH = BACKEND_DIR / "storage" / "settings" / "upload_form_settings.json"
DEFAULT_PROFILE_ID = "default"
DEFAULT_PROFILE_NAME = "Default"

DEFAULT_UPLOAD_SETTINGS: dict[str, Any] = {
    "processing_mode": "manual",
    "llm_model_name": None,
    "llm_system_prompt": "",
    "llm_clip_duration_min_seconds": 20,
    "llm_clip_duration_max_seconds": 60,
    "llm_clip_count_enabled": False,
    "llm_clip_count": 0,
    "trim_mode": "no_trim",
    "trim_start_seconds": None,
    "trim_end_seconds": None,
    "trim_ranges": [],
    "video_layout_preset": "vertical_crop_center",
    "mirror_enabled": False,
    "grain_enabled": False,
    "grain_strength_percent": 0,
    "speed_variation_enabled": False,
    "speed_variation_strength_percent": 0,
    "watermark_enabled": False,
    "watermark_size_percent": 14,
    "watermark_position": "top_right",
    "watermark_opacity_percent": 0,
    "watermark_remove_background_enabled": False,
    "watermark_background_color": "#ffffff",
    "watermark_background_similarity_percent": 0,
    "frame_headline_text": "",
    "frame_headline_font_family": "Arial",
    "frame_headline_font_style": "bold",
    "frame_headline_font_color": "#ffffff",
    "frame_headline_outline_enabled": False,
    "frame_headline_outline_color": "#000000",
    "frame_headline_outline_width": 0,
    "frame_headline_font_size": 58,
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
    "subtitle_animation_style": "word_sequence",
    "subtitle_jump_scale_percent": 105,
}


ANIMATION_STYLE_ALIASES = {
    "word_by_word": "word_sequence",
    "word_jump": "word_sequence_jump",
    "single_word": "word_sequence",
    "single_word_jump": "word_sequence_jump",
}


def normalize_animation_style(value: Any) -> str:
    animation_style = str(
        value or DEFAULT_UPLOAD_SETTINGS["subtitle_animation_style"]
    ).strip()

    return ANIMATION_STYLE_ALIASES.get(animation_style, animation_style)


def parse_float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}

    return bool(value)


def normalize_hex_color(value: Any, fallback: str) -> str:
    color = str(value or fallback).strip()

    if not color.startswith("#"):
        color = f"#{color}"

    hex_part = color[1:]

    if len(hex_part) != 6 or any(
        char not in "0123456789abcdefABCDEF" for char in hex_part
    ):
        return fallback

    return f"#{hex_part.lower()}"


def normalize_trim_ranges(settings: dict[str, Any]) -> list[dict[str, float]]:
    ranges: list[dict[str, float]] = []
    raw_ranges = settings.get("trim_ranges")

    if isinstance(raw_ranges, list):
        for item in raw_ranges:
            if not isinstance(item, dict):
                continue

            start_seconds = parse_float_or_none(item.get("start_seconds"))
            end_seconds = parse_float_or_none(item.get("end_seconds"))

            if start_seconds is None or end_seconds is None:
                continue

            ranges.append(
                {
                    "start_seconds": start_seconds,
                    "end_seconds": end_seconds,
                }
            )

    if not ranges:
        start_seconds = parse_float_or_none(settings.get("trim_start_seconds"))
        end_seconds = parse_float_or_none(settings.get("trim_end_seconds"))

        if start_seconds is not None and end_seconds is not None:
            ranges.append(
                {
                    "start_seconds": start_seconds,
                    "end_seconds": end_seconds,
                }
            )

    return ranges


def normalize_upload_settings(settings: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(settings, dict):
        settings = {}

    raw_settings = settings
    normalized = {
        **DEFAULT_UPLOAD_SETTINGS,
        **settings,
    }

    normalized["subtitle_animation_style"] = normalize_animation_style(
        normalized.get("subtitle_animation_style")
    )
    subtitle_max_words = parse_float_or_none(
        normalized.get("subtitle_max_words_on_screen")
    )

    if subtitle_max_words is None or subtitle_max_words < 1:
        subtitle_max_words = DEFAULT_UPLOAD_SETTINGS["subtitle_max_words_on_screen"]

    normalized["subtitle_max_words_on_screen"] = int(
        min(12, max(1, subtitle_max_words))
    )
    min_duration = parse_float_or_none(
        normalized.get("llm_clip_duration_min_seconds")
    )
    max_duration = parse_float_or_none(
        normalized.get("llm_clip_duration_max_seconds")
    )

    if min_duration is None or min_duration <= 0:
        min_duration = DEFAULT_UPLOAD_SETTINGS["llm_clip_duration_min_seconds"]

    if max_duration is None or max_duration < min_duration:
        max_duration = max(
            min_duration,
            DEFAULT_UPLOAD_SETTINGS["llm_clip_duration_max_seconds"],
        )

    normalized["llm_clip_duration_min_seconds"] = min_duration
    normalized["llm_clip_duration_max_seconds"] = max_duration
    legacy_clip_count_enabled = parse_bool(normalized.get("llm_clip_count_enabled"))

    clip_count = parse_float_or_none(normalized.get("llm_clip_count"))

    if clip_count is None or clip_count < 0:
        clip_count = DEFAULT_UPLOAD_SETTINGS["llm_clip_count"]

    normalized["llm_clip_count"] = int(clip_count)
    if "llm_clip_count_enabled" in raw_settings and not legacy_clip_count_enabled:
        normalized["llm_clip_count"] = 0

    normalized["llm_clip_count_enabled"] = normalized["llm_clip_count"] > 0

    trim_ranges = normalize_trim_ranges(normalized)

    if normalized.get("trim_mode") != "manual_range":
        trim_ranges = []

    normalized["trim_ranges"] = trim_ranges
    normalized["mirror_enabled"] = parse_bool(normalized.get("mirror_enabled"))
    legacy_grain_enabled = parse_bool(normalized.get("grain_enabled"))

    grain_strength = parse_float_or_none(normalized.get("grain_strength_percent"))

    if grain_strength is None:
        grain_strength = DEFAULT_UPLOAD_SETTINGS["grain_strength_percent"]

    if "grain_enabled" in raw_settings and not legacy_grain_enabled:
        grain_strength = 0

    normalized["grain_strength_percent"] = int(min(100, max(0, grain_strength)))
    normalized["grain_enabled"] = normalized["grain_strength_percent"] > 0
    legacy_speed_variation_enabled = parse_bool(
        normalized.get("speed_variation_enabled")
    )

    speed_strength = parse_float_or_none(
        normalized.get("speed_variation_strength_percent")
    )

    if speed_strength is None:
        speed_strength = DEFAULT_UPLOAD_SETTINGS["speed_variation_strength_percent"]

    if "speed_variation_enabled" in raw_settings and not legacy_speed_variation_enabled:
        speed_strength = 0

    normalized["speed_variation_strength_percent"] = int(
        min(100, max(0, speed_strength))
    )
    normalized["speed_variation_enabled"] = (
        normalized["speed_variation_strength_percent"] > 0
    )
    normalized["watermark_enabled"] = parse_bool(normalized.get("watermark_enabled"))

    watermark_size = parse_float_or_none(normalized.get("watermark_size_percent"))

    if watermark_size is None:
        watermark_size = DEFAULT_UPLOAD_SETTINGS["watermark_size_percent"]

    normalized["watermark_size_percent"] = int(min(60, max(1, watermark_size)))

    if normalized.get("watermark_position") not in {
        "top_left",
        "top_right",
        "bottom_left",
        "bottom_right",
    }:
        normalized["watermark_position"] = DEFAULT_UPLOAD_SETTINGS[
            "watermark_position"
        ]

    watermark_opacity = parse_float_or_none(
        normalized.get("watermark_opacity_percent")
    )

    if watermark_opacity is None:
        watermark_opacity = DEFAULT_UPLOAD_SETTINGS["watermark_opacity_percent"]

    normalized["watermark_opacity_percent"] = int(
        min(100, max(0, watermark_opacity))
    )
    legacy_watermark_remove_background_enabled = parse_bool(
        normalized.get("watermark_remove_background_enabled")
    )
    normalized["watermark_background_color"] = normalize_hex_color(
        normalized.get("watermark_background_color"),
        DEFAULT_UPLOAD_SETTINGS["watermark_background_color"],
    )

    watermark_background_similarity = parse_float_or_none(
        normalized.get("watermark_background_similarity_percent")
    )

    if watermark_background_similarity is None:
        watermark_background_similarity = DEFAULT_UPLOAD_SETTINGS[
            "watermark_background_similarity_percent"
        ]

    if (
        "watermark_remove_background_enabled" in raw_settings
        and not legacy_watermark_remove_background_enabled
    ):
        watermark_background_similarity = 0

    normalized["watermark_background_similarity_percent"] = int(
        min(100, max(0, watermark_background_similarity))
    )
    normalized["watermark_remove_background_enabled"] = (
        normalized["watermark_background_similarity_percent"] > 0
    )

    legacy_frame_headline_outline_enabled = parse_bool(
        normalized.get("frame_headline_outline_enabled")
    )

    outline_width = parse_float_or_none(normalized.get("frame_headline_outline_width"))

    if outline_width is None or outline_width < 0:
        outline_width = DEFAULT_UPLOAD_SETTINGS["frame_headline_outline_width"]

    if (
        "frame_headline_outline_enabled" in raw_settings
        and not legacy_frame_headline_outline_enabled
    ):
        outline_width = 0

    normalized["frame_headline_outline_width"] = int(outline_width)
    normalized["frame_headline_outline_enabled"] = (
        normalized["frame_headline_outline_width"] > 0
    )

    font_size = parse_float_or_none(normalized.get("frame_headline_font_size"))

    if font_size is None or font_size < 16:
        font_size = DEFAULT_UPLOAD_SETTINGS["frame_headline_font_size"]

    normalized["frame_headline_font_size"] = int(font_size)
    legacy_subtitle_outline_enabled = parse_bool(
        normalized.get("subtitle_outline_enabled")
    )

    subtitle_outline_width = parse_float_or_none(
        normalized.get("subtitle_outline_width")
    )

    if subtitle_outline_width is None or subtitle_outline_width < 0:
        subtitle_outline_width = DEFAULT_UPLOAD_SETTINGS["subtitle_outline_width"]

    if (
        "subtitle_outline_enabled" in raw_settings
        and not legacy_subtitle_outline_enabled
    ):
        subtitle_outline_width = 0

    normalized["subtitle_outline_width"] = int(subtitle_outline_width)
    normalized["subtitle_outline_enabled"] = normalized["subtitle_outline_width"] > 0

    first_range = trim_ranges[0] if trim_ranges else None
    normalized["trim_start_seconds"] = (
        first_range["start_seconds"] if first_range else None
    )
    normalized["trim_end_seconds"] = (
        first_range["end_seconds"] if first_range else None
    )

    return normalized


def build_default_profile(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "id": DEFAULT_PROFILE_ID,
        "name": DEFAULT_PROFILE_NAME,
        "settings": normalize_upload_settings(settings),
    }


def normalize_profile(profile: Any, fallback_id: str | None = None) -> dict[str, Any] | None:
    if not isinstance(profile, dict):
        return None

    profile_id = str(profile.get("id") or fallback_id or uuid4().hex).strip()
    profile_name = str(profile.get("name") or DEFAULT_PROFILE_NAME).strip()

    if not profile_id:
        profile_id = uuid4().hex

    if not profile_name:
        profile_name = DEFAULT_PROFILE_NAME

    return {
        "id": profile_id,
        "name": profile_name,
        "settings": normalize_upload_settings(profile.get("settings")),
    }


def normalize_profiles_state(saved_state: Any) -> dict[str, Any]:
    if not isinstance(saved_state, dict):
        default_profile = build_default_profile()
        return {
            "selected_profile_id": default_profile["id"],
            "profiles": [default_profile],
        }

    if "profiles" not in saved_state:
        default_profile = build_default_profile(saved_state)
        return {
            "selected_profile_id": default_profile["id"],
            "profiles": [default_profile],
        }

    raw_profiles = saved_state.get("profiles")
    profiles: list[dict[str, Any]] = []
    seen_profile_ids: set[str] = set()

    if isinstance(raw_profiles, list):
        for index, raw_profile in enumerate(raw_profiles):
            profile = normalize_profile(raw_profile, fallback_id=f"profile_{index + 1}")

            if profile is None:
                continue

            original_profile_id = profile["id"]
            profile_id = original_profile_id
            suffix = 2

            while profile_id in seen_profile_ids:
                profile_id = f"{original_profile_id}_{suffix}"
                suffix += 1

            profile["id"] = profile_id
            seen_profile_ids.add(profile_id)
            profiles.append(profile)

    if not profiles:
        profiles.append(build_default_profile())

    selected_profile_id = str(
        saved_state.get("selected_profile_id") or profiles[0]["id"]
    ).strip()

    if selected_profile_id not in {profile["id"] for profile in profiles}:
        selected_profile_id = profiles[0]["id"]

    return {
        "selected_profile_id": selected_profile_id,
        "profiles": profiles,
    }


def load_upload_profiles_state() -> dict[str, Any]:
    if not UPLOAD_SETTINGS_PATH.exists():
        return normalize_profiles_state(None)

    try:
        with UPLOAD_SETTINGS_PATH.open("r", encoding="utf-8") as file:
            saved_state = json.load(file)
    except (json.JSONDecodeError, OSError):
        return normalize_profiles_state(None)

    normalized_state = normalize_profiles_state(saved_state)

    if normalized_state != saved_state:
        save_upload_profiles_state(normalized_state)

    return normalized_state


def save_upload_profiles_state(state: dict[str, Any]) -> None:
    normalized_state = normalize_profiles_state(state)

    UPLOAD_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with UPLOAD_SETTINGS_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            normalized_state,
            file,
            ensure_ascii=False,
            indent=2,
        )


def get_selected_profile(state: dict[str, Any]) -> dict[str, Any]:
    selected_profile_id = state["selected_profile_id"]

    for profile in state["profiles"]:
        if profile["id"] == selected_profile_id:
            return profile

    return state["profiles"][0]


def load_upload_settings(profile_id: str | None = None) -> dict[str, Any]:
    state = load_upload_profiles_state()

    if profile_id:
        for profile in state["profiles"]:
            if profile["id"] == profile_id:
                return profile["settings"].copy()

    return get_selected_profile(state)["settings"].copy()


def save_upload_settings(
    settings: dict[str, Any],
    profile_id: str | None = None,
) -> dict[str, Any]:
    state = load_upload_profiles_state()
    selected_profile_id = profile_id or state["selected_profile_id"]

    for profile in state["profiles"]:
        if profile["id"] == selected_profile_id:
            profile["settings"] = normalize_upload_settings(settings)
            state["selected_profile_id"] = profile["id"]
            save_upload_profiles_state(state)
            return profile

    profile = {
        "id": selected_profile_id or uuid4().hex,
        "name": DEFAULT_PROFILE_NAME,
        "settings": normalize_upload_settings(settings),
    }
    state["profiles"].append(profile)
    state["selected_profile_id"] = profile["id"]
    save_upload_profiles_state(state)
    return profile


def create_upload_profile(
    name: str,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    profile_name = str(name or "").strip()

    if not profile_name:
        raise ValueError("Profile name must not be empty")

    state = load_upload_profiles_state()
    profile = {
        "id": uuid4().hex,
        "name": profile_name,
        "settings": normalize_upload_settings(settings),
    }
    state["profiles"].append(profile)
    state["selected_profile_id"] = profile["id"]
    save_upload_profiles_state(state)

    return profile


def update_upload_profile_settings(
    profile_id: str,
    settings: dict[str, Any] | None,
) -> dict[str, Any]:
    normalized_profile_id = str(profile_id or "").strip()

    if not normalized_profile_id:
        raise ValueError("Profile id must not be empty")

    state = load_upload_profiles_state()

    for profile in state["profiles"]:
        if profile["id"] == normalized_profile_id:
            profile["settings"] = normalize_upload_settings(settings)
            state["selected_profile_id"] = profile["id"]
            save_upload_profiles_state(state)
            return state

    raise ValueError("Profile not found")


def delete_upload_profile(profile_id: str) -> dict[str, Any]:
    state = load_upload_profiles_state()

    if len(state["profiles"]) <= 1:
        raise ValueError("At least one profile must remain")

    remaining_profiles = [
        profile for profile in state["profiles"] if profile["id"] != profile_id
    ]

    if len(remaining_profiles) == len(state["profiles"]):
        raise ValueError("Profile not found")

    state["profiles"] = remaining_profiles

    if state["selected_profile_id"] == profile_id:
        state["selected_profile_id"] = remaining_profiles[0]["id"]

    save_upload_profiles_state(state)
    return state


def select_upload_profile(profile_id: str) -> dict[str, Any]:
    state = load_upload_profiles_state()

    if profile_id not in {profile["id"] for profile in state["profiles"]}:
        raise ValueError("Profile not found")

    state["selected_profile_id"] = profile_id
    save_upload_profiles_state(state)
    return state
