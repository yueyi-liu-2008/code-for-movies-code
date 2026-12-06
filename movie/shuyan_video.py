"""Submit MiniMax H3 jobs to Shuyan's documented Hailuo V2 gateway."""

import os
from pathlib import Path
import re
import stat

from .h3 import APIError, H3Client, PEER_REJECTIONS, SubmissionUncertain, _error_detail


MODEL = "MiniMax-H3"
RESOLUTION = "768P"
BASE_URL = "https://platform.shuyanai.com/hailuo"


def shuyan_key():
    value = os.environ.get("SHUYAN_API_KEY", "").strip()
    if not value:
        path = Path.home() / ".config/code-for-movies/shuyan-h3.key"
        if not path.is_file():
            raise APIError(f"Set SHUYAN_API_KEY or store the Shuyan credential in {path}.")
        if stat.S_IMODE(path.stat().st_mode) & 0o077:
            raise APIError(f"Use private permissions (0600) for {path}.")
        value = path.read_text(encoding="utf-8").strip()
    if not value or any(char.isspace() for char in value):
        raise APIError("Invalid Shuyan credential format.")
    return value


class ShuyanH3Client(H3Client):
    min_clip_seconds = 4
    resolution = RESOLUTION

    def __init__(self, api_key=None, timeout=90):
        super().__init__(api_key=shuyan_key() if api_key is None else api_key, timeout=timeout, model=MODEL)
        self.base_url = BASE_URL

    def _response_error_detail(self, payload):
        if not isinstance(payload, dict):
            return ""
        error = payload.get("error")
        detail = error.get("message") if isinstance(error, dict) else payload.get("message")
        if not isinstance(detail, str) or not detail.strip():
            return _error_detail(payload).replace(self._api_key, "[redacted]")
        detail = detail.replace(self._api_key, "[redacted]")
        detail = re.sub(r"(?i)\b(?:bearer\s+\S+|sk-[\w.~+-]+|data:[^\s]+|https?://\S+)",
                        "[redacted]", detail)
        detail = re.sub(r"[A-Za-z0-9+/=_-]{40,}", "[redacted]", detail)
        return " (" + " ".join(detail.split())[:220] + ")"

    def _json(self, operation, path, body=None):
        try:
            payload = super()._json(operation, path, body)
        except SubmissionUncertain as error:
            # The distributor explicitly refused routing before an upstream task existed.
            if (error.status_code == 503 and "无可用渠道" in str(error) and
                    "distributor" in str(error) and MODEL in str(error)):
                reason = str(error).removesuffix(" A task may have been created.")
                raise APIError(reason, status_code=503) from error
            raise
        error = payload.get("error")
        if isinstance(error, dict):
            raw = str(error.get("http_code", ""))
            status = int(raw) if raw.isascii() and raw.isdigit() and len(raw) == 3 else None
            message = f"Shuyan H3 {operation} returned an error" + self._response_error_detail(payload) + "."
            if body is not None and status not in PEER_REJECTIONS:
                raise SubmissionUncertain(message, status_code=status)
            raise APIError(message, status_code=status, retryable=status == 429 or bool(status and status >= 500))
        return payload
