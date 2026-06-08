from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = BACKEND_DIR / ".env"


class Settings(BaseSettings):
    app_name: str = "NeuraTube Backend"
    app_env: str = "local"

    database_url: str

    api_prefix: str = "/api"

    uploads_dir: str = "storage/uploads"
    output_dir: str = "storage/output"
    temp_dir: str = "storage/temp"

    ffmpeg_bin_path: str = "bin/ffmpeg/ffmpeg.exe"
    ffprobe_bin_path: str = "bin/ffmpeg/ffprobe.exe"

    whisper_backend: str = "auto"
    whisper_model_name: str = "large-v3"
    whisper_device: str = "auto"
    whisper_compute_type: str = "auto"
    whisper_batch_size: int = 4
    whisper_language: str | None = None

    ollama_base_url: str = "http://127.0.0.1:11434"

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
