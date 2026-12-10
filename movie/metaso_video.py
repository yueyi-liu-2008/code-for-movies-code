"""Submit MiniMax H3 jobs to Metaso's compatible Hailuo V2 gateway (https://metaso.cn/api/minimax)."""

import os
from pathlib import Path
import re
import stat

from .h3 import (
    APIError,
    H3Client,
    PEER_REJECTIONS,
    SubmissionUncertain,
    _error_detail,
    _safe_token,
    build_request,
)


MODEL = "MiniMax-H3"
DEFAULT_RESOLUTION = "480P"
BASE_URL = "https://metaso.cn/api/minimax"


def metaso_base_url():
    return os.environ.get("CODE_MOVIES_METASO_BASE_URL", BASE_URL).strip().rstrip("/") or BASE_URL


def metaso_resolution():
    res = os.environ.get("CODE_MOVIES_METASO_RESOLUTION", DEFAULT_RESOLUTION).strip().upper()
    return res if res in ("480P", "768P") else DEFAULT_RESOLUTION


def metaso_key():
    value = os.environ.get("METASO_API_KEY", "").strip()
    if not value:
        path = Path.home() / ".config/code-for-movies/metaso-h3.key"
        if not path.is_file():
            raise APIError(f"Set METASO_API_KEY or store the Metaso credential in {path}.")
        if stat.S_IMODE(path.stat().st_mode) & 0o077:
            raise APIError(f"Use private permissions (0600) for {path}.")
        value = path.read_text(encoding="utf-8").strip()
    if not value or any(char.isspace() for char in value):
        raise APIError("Invalid Metaso credential format.")
    return value


class MetasoH3Client(H3Client):
    min_clip_seconds = 4

    def __init__(self, api_key=None, timeout=120, *, model=MODEL, resolution=None, base_url=None):
        super().__init__(api_key=metaso_key() if api_key is None else api_key, timeout=timeout, model=model)
        self.base_url = metaso_base_url() if base_url is None else base_url.rstrip("/")
        self.resolution = metaso_resolution() if resolution is None else resolution

    def _response_error_detail(self, payload):
        if not isinstance(payload, dict):
            return ""
        error = payload.get("error")
        detail = error.get("message") if isinstance(error, dict) else payload.get("message")
        if not isinstance(detail, str) or not detail.strip():
            return _error_detail(payload).replace(self._api_key, "[redacted]")
        detail = detail.replace(self._api_key, "[redacted]")
        detail = re.sub(
            r"(?i)\b(?:bearer\s+\S+|(?:sk|mk)-[\w.~+-]+|data:[^\s]+|https?://\S+)",
            "[redacted]",
            detail,
        )
        detail = re.sub(r"[A-Za-z0-9+/=_-]{40,}", "[redacted]", detail)
        return " (" + " ".join(detail.split())[:220] + ")"

    def _json(self, operation, path, body=None):
        payload = super()._json(operation, path, body)
        error = payload.get("error")
        if isinstance(error, dict):
            raw = str(error.get("http_code", ""))
            status = int(raw) if raw.isascii() and raw.isdigit() and len(raw) == 3 else None
            message = f"Metaso H3 {operation} returned an error" + self._response_error_detail(payload) + "."
            if body is not None and status not in PEER_REJECTIONS:
                raise SubmissionUncertain(message, status_code=status)
            raise APIError(message, status_code=status, retryable=status == 429 or bool(status and status >= 500))
        return payload

    def submit(self, prompt, images=(), proxy_video=None, duration=6, *, first_frame=None):
        body = build_request(
            prompt,
            images,
            proxy_video,
            duration,
            first_frame=first_frame,
            model=self.model,
            resolution=self.resolution,
        )
        payload = self._json("submission", "/v2/video_generation", body)
        task_obj = payload.get("task") if isinstance(payload.get("task"), dict) else {}
        task_id = payload.get("task_id") or payload.get("id") or task_obj.get("id") or task_obj.get("task_id")
        if not _safe_token(task_id):
            raise SubmissionUncertain(
                "Metaso H3 returned no valid task ID. A task may have been created"
                + self._response_error_detail(payload)
                + "."
            )
        return task_id
