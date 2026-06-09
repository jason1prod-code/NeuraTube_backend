from __future__ import annotations

import json
from pathlib import Path
import sys
import traceback

from app.services.whisper.transcribe import transcribe_audio_with_word_timestamps


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: python -m app.services.whisper.worker ARGS_JSON RESULT_JSON")
        return 2

    args_path = Path(sys.argv[1])
    result_path = Path(sys.argv[2])

    try:
        with args_path.open("r", encoding="utf-8") as file:
            kwargs = json.load(file)

        result = transcribe_audio_with_word_timestamps(**kwargs)
        payload = {
            "ok": True,
            "result": result,
        }
    except Exception as exc:
        payload = {
            "ok": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }

    result_path.parent.mkdir(parents=True, exist_ok=True)

    with result_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)

    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
