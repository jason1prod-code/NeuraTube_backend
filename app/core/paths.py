from pathlib import Path

from app.core.config import get_settings


BACKEND_DIR = Path(__file__).resolve().parents[2]

settings = get_settings()

UPLOADS_DIR = (BACKEND_DIR / settings.uploads_dir).resolve()
OUTPUT_DIR = (BACKEND_DIR / settings.output_dir).resolve()
TEMP_DIR = (BACKEND_DIR / settings.temp_dir).resolve()


def resolve_project_path_or_command(value: str) -> str:
    path = Path(value)

    if path.is_absolute():
        return str(path)

    candidate = BACKEND_DIR / path

    if candidate.exists():
        return str(candidate.resolve())

    return value


FFMPEG_BIN_PATH = resolve_project_path_or_command(settings.ffmpeg_bin_path)
FFPROBE_BIN_PATH = resolve_project_path_or_command(settings.ffprobe_bin_path)


def ensure_storage_dirs() -> None:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)