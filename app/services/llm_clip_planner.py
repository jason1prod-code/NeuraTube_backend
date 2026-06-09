from __future__ import annotations

import json
from typing import Any, Callable

import requests


SUPPORTED_LLM_PROVIDERS = {"ollama"}


def format_transcript_for_prompt(segments: list[dict[str, Any]]) -> str:
    lines: list[str] = []

    for segment in segments:
        start = segment.get("start")
        end = segment.get("end")
        text = str(segment.get("text") or "").strip()

        if start is None or end is None or not text:
            continue

        lines.append(f"[{float(start):.2f}-{float(end):.2f}] {text}")

    return "\n".join(lines)


def extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()

    if not text:
        raise ValueError("LLM returned an empty response.")

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start_index = text.find("{")
        end_index = text.rfind("}")

        if start_index == -1 or end_index == -1 or end_index <= start_index:
            raise ValueError("LLM response does not contain a JSON object.")

        data = json.loads(text[start_index : end_index + 1])

    if not isinstance(data, dict):
        raise ValueError("LLM response JSON must be an object.")

    return data


def normalize_clip_ranges(
    data: dict[str, Any],
    min_duration_seconds: float,
    max_duration_seconds: float,
    clip_count: int | None = None,
) -> list[dict[str, float]]:
    raw_clips = data.get("clips")

    if not isinstance(raw_clips, list) or not raw_clips:
        raise ValueError("LLM response must contain a non-empty clips array.")

    if clip_count is not None and len(raw_clips) != clip_count:
        raise ValueError(
            f"LLM response must contain exactly {clip_count} clips, "
            f"got {len(raw_clips)}."
        )

    ranges: list[dict[str, float]] = []

    for index, raw_clip in enumerate(raw_clips, start=1):
        if not isinstance(raw_clip, dict):
            raise ValueError(f"Clip #{index} must be an object.")

        try:
            start_seconds = float(raw_clip["start_seconds"])
            end_seconds = float(raw_clip["end_seconds"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Clip #{index} must include numeric start_seconds and end_seconds."
            ) from exc

        if start_seconds < 0:
            raise ValueError(f"Clip #{index} start_seconds must be >= 0.")

        if end_seconds <= start_seconds:
            raise ValueError(
                f"Clip #{index} end_seconds must be greater than start_seconds."
            )

        duration_seconds = end_seconds - start_seconds

        if duration_seconds < min_duration_seconds:
            raise ValueError(
                f"Clip #{index} duration {duration_seconds:.2f}s is shorter than "
                f"{min_duration_seconds:.2f}s."
            )

        if duration_seconds > max_duration_seconds:
            raise ValueError(
                f"Clip #{index} duration {duration_seconds:.2f}s is longer than "
                f"{max_duration_seconds:.2f}s."
            )

        ranges.append(
            {
                "start_seconds": start_seconds,
                "end_seconds": end_seconds,
            }
        )

    return ranges


def build_llm_messages(
    user_system_prompt: str,
    transcript_text: str,
    min_duration_seconds: float,
    max_duration_seconds: float,
    clip_count: int | None = None,
) -> list[dict[str, str]]:
    clip_count_rule = (
        f"Return exactly {clip_count} clips. "
        if clip_count is not None
        else "Choose the number of clips yourself based on the user's behavior prompt. "
    )
    system_prompt = "\n\n".join(
        [
            user_system_prompt.strip(),
            (
                "You are integrated into a video cutting pipeline. "
                "Return only valid JSON, with no markdown or commentary. "
                "The JSON schema is: "
                '{"clips":[{"start_seconds":number,"end_seconds":number,'
                '"title":string,"reason":string}]}. '
                f"{clip_count_rule}"
                "Every clip duration must be within the requested min and max. "
                "Use timestamps from the transcript exactly in seconds."
            ),
        ]
    )

    user_prompt = (
        "Find the best video clips in this timestamped transcript.\n"
        f"Clip duration constraints: from {min_duration_seconds:.2f} "
        f"to {max_duration_seconds:.2f} seconds.\n\n"
        f"{clip_count_rule}\n"
        "Transcript:\n"
        f"{transcript_text}"
    )

    return [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]


def call_ollama_chat(
    model_name: str,
    messages: list[dict[str, str]],
    base_url: str,
    cancel_checker: Callable[[], bool] | None = None,
) -> str:
    response = requests.post(
        f"{base_url.rstrip('/')}/api/chat",
        json={
            "model": model_name,
            "messages": messages,
            "stream": True,
            "format": "json",
            "keep_alive": 0,
            "options": {
                "temperature": 0.2,
            },
        },
        stream=True,
        timeout=(10, 600),
    )
    content_parts: list[str] = []

    try:
        response.raise_for_status()

        for line in response.iter_lines(decode_unicode=True):
            if cancel_checker is not None and cancel_checker():
                response.close()
                raise RuntimeError("Job was canceled.")

            if not line:
                continue

            payload = json.loads(line)
            message = payload.get("message")

            if isinstance(message, dict):
                content_parts.append(str(message.get("content") or ""))

            if payload.get("done"):
                break
    finally:
        response.close()

    content = "".join(content_parts).strip()

    if not content:
        raise ValueError("Ollama response message is empty.")

    return content


def unload_ollama_model(model_name: str, base_url: str) -> None:
    try:
        requests.post(
            f"{base_url.rstrip('/')}/api/generate",
            json={
                "model": model_name,
                "prompt": "",
                "stream": False,
                "keep_alive": 0,
            },
            timeout=30,
        )
    except requests.RequestException:
        return


def plan_clip_ranges_with_llm(
    provider: str,
    model_name: str,
    user_system_prompt: str,
    segments: list[dict[str, Any]],
    min_duration_seconds: float,
    max_duration_seconds: float,
    clip_count: int | None,
    ollama_base_url: str,
    cancel_checker: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    provider = provider.strip().lower()

    if provider not in SUPPORTED_LLM_PROVIDERS:
        raise ValueError(f"Unsupported LLM provider: {provider}")

    user_system_prompt = user_system_prompt.strip()

    if not user_system_prompt:
        raise ValueError("LLM system prompt must not be empty.")

    if min_duration_seconds <= 0:
        raise ValueError("Minimum clip duration must be greater than 0.")

    if max_duration_seconds < min_duration_seconds:
        raise ValueError("Maximum clip duration must be greater than or equal to minimum.")

    if clip_count is not None and clip_count < 1:
        raise ValueError("Clip count must be greater than 0 when enabled.")

    transcript_text = format_transcript_for_prompt(segments)

    if not transcript_text:
        raise ValueError("Transcript is empty; LLM cannot plan clips.")

    messages = build_llm_messages(
        user_system_prompt=user_system_prompt,
        transcript_text=transcript_text,
        min_duration_seconds=min_duration_seconds,
        max_duration_seconds=max_duration_seconds,
        clip_count=clip_count,
    )

    if provider == "ollama":
        try:
            raw_response = call_ollama_chat(
                model_name=model_name,
                messages=messages,
                base_url=ollama_base_url,
                cancel_checker=cancel_checker,
            )
        finally:
            unload_ollama_model(model_name=model_name, base_url=ollama_base_url)
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

    data = extract_json_object(raw_response)
    ranges = normalize_clip_ranges(
        data=data,
        min_duration_seconds=min_duration_seconds,
        max_duration_seconds=max_duration_seconds,
        clip_count=clip_count,
    )

    return {
        "provider": provider,
        "model_name": model_name,
        "min_duration_seconds": min_duration_seconds,
        "max_duration_seconds": max_duration_seconds,
        "clip_count": clip_count,
        "raw_response": data,
        "trim_ranges": ranges,
    }
