"""Upload conditioning proxy videos to a reachable HTTPS host for Ark Seedance 2.5."""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

from .atlas_cloud import atlas_key
from .atlas_video import AtlasH3Client
from .h3 import APIError, _default_ssl_context, _is_https


def _extract_uploaded_url(raw: bytes) -> str | None:
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except ValueError:
        return text if _is_https(text) else None
    if isinstance(payload, dict):
        url = payload.get("url")
        media = payload.get("data")
        if not url and isinstance(media, dict):
            url = media.get("download_url") or media.get("url")
        return url if isinstance(url, str) else None
    return None


def _upload_via_endpoint(video_path: Path, upload_url: str) -> str:
    parts = urlsplit(upload_url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise APIError("CODE_MOVIES_VIDEO_UPLOAD_URL must be a valid HTTP(S) URL.")
    boundary = uuid4().hex
    prefix = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{video_path.name}"\r\n'
        "Content-Type: video/mp4\r\n\r\n"
    ).encode("utf-8")
    body = prefix + video_path.read_bytes() + f"\r\n--{boundary}--\r\n".encode("ascii")
    headers = {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Accept": "application/json",
    }
    token = os.environ.get("CODE_MOVIES_VIDEO_UPLOAD_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(upload_url, data=body, headers=headers, method="POST")
    try:
        with urlopen(request, timeout=90, context=_default_ssl_context()) as response:
            raw = response.read()
    except HTTPError as exc:
        raise APIError(
            f"Configured video upload returned HTTP {exc.code}.",
            status_code=exc.code,
            retryable=exc.code == 429 or exc.code >= 500,
        ) from None
    except (OSError, URLError) as exc:
        raise APIError(f"Configured video upload failed ({type(exc).__name__}).", retryable=True) from None
    url = _extract_uploaded_url(raw)
    if not isinstance(url, str) or not _is_https(url):
        raise APIError("Configured video upload must return an HTTPS URL (non-HTTPS/asset:// rejected).")
    return url


def _atlas_api_key() -> str | None:
    for var in ("ATLAS_API_KEY", "ATLASCLOUD_API_KEY"):
        value = os.environ.get(var, "").strip()
        if value:
            return value
    try:
        return atlas_key()
    except (OSError, ValueError):
        return None


def resolve_video_url(video_path: Path) -> str:
    """Publish a local MP4 proxy guide to an HTTPS URL reachable by Volcengine Ark."""
    path = Path(video_path)
    if not path.is_file() or path.stat().st_size == 0:
        raise APIError(f"Video reference file does not exist or is empty: {path}.")

    custom_endpoint = os.environ.get("CODE_MOVIES_VIDEO_UPLOAD_URL", "").strip()
    if custom_endpoint:
        return _upload_via_endpoint(path, custom_endpoint)

    key = _atlas_api_key()
    if key:
        result = AtlasH3Client(api_key=key)._upload(path, "video/mp4", "video")
        url = result.get("url") if isinstance(result, dict) else None
        if not isinstance(url, str) or not _is_https(url):
            raise APIError("Video uploader returned a non-HTTPS URL (asset:// rejected).")
        return url

    raise APIError(
        "No HTTPS video uploader is configured. Set CODE_MOVIES_VIDEO_UPLOAD_URL or provide "
        "ATLAS_API_KEY / ~/.config/code-for-movies/atlascloud-api-key."
    )
