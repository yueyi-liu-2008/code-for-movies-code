"""MiniMax-H3 V2 video generation, status and download."""

import base64
import errno
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import shutil
import socket
import ssl
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener


MODEL = "MiniMax-H3-Highspeed"
SUPPORTED_MODELS = (MODEL, "MiniMax-H3-Lite")
BASE_URLS = {"cn": "https://api.minimax.cn", "intl": "https://api.minimax.io"}
QUERY_PATH = "/v2/query/video_generation"
TASK_STATES = {"queued", "running", "succeeded", "failed", "cancelled"}
PEER_REJECTIONS = {400, 401, 402, 403, 404, 405, 413, 415, 422, 429}
CONNECTION_REJECTIONS = {errno.EACCES, errno.EADDRNOTAVAIL, errno.ECONNREFUSED, errno.EHOSTUNREACH,
                         errno.ENETUNREACH, errno.EPERM}
IMAGE_TYPES = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
    ".webp": "image/webp", ".heic": "image/heic", ".heif": "image/heif",
}
MAX_REQUEST_BYTES = 64_000_000


class APIError(RuntimeError):
    def __init__(self, message, *, status_code=None, retryable=False):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class SubmissionUncertain(APIError):
    """A generation POST may have created a task whose ID was not received."""


class SensitiveContentError(APIError):
    """Input image or prompt triggered provider content moderation (HTTP 400)."""

    def __init__(self, message, *, status_code=400, provider_code=None, content_index=None):
        super().__init__(message, status_code=status_code, retryable=False)
        self.provider_code = provider_code
        self.content_index = content_index


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _is_https(newurl):
            raise APIError("H3 download redirected to an invalid HTTPS URL.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _is_https(url):
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme == "https" and bool(parts.hostname) and parts.username is None


def _safe_token(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,100}", value) is not None


def _reference(path, kind, mime, limit, role):
    data = path.read_bytes()
    if kind == "image" and mime == "image/png" and len(data) > 900_000:
        import io
        from PIL import Image, ImageOps
        with Image.open(path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, "JPEG", quality=92, optimize=True)
            data = buf.getvalue()
            mime = "image/jpeg"
    if not 0 < len(data) <= limit:
        raise APIError(f"H3 reference {path.name} must be nonempty and at most {limit // 1_000_000} MB.")
    return {
        "type": f"{kind}_url",
        "role": role,
        f"{kind}_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"},
    }


def build_request(prompt, images=(), proxy_video=None, duration=6, *, first_frame=None, model=MODEL,
                  resolution="480P"):
    """Encode local media in either native first-frame or multimodal reference mode."""
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 7000:
        raise APIError("H3 prompt must contain 1–7000 characters.")
    if type(duration) is not int or not 4 <= duration <= 15:
        raise APIError("H3 duration must be an integer from 4 to 15 seconds.")
    native_h3 = model == "MiniMax-H3" and resolution in ("480P", "768P")
    if not native_h3 and (model not in SUPPORTED_MODELS or resolution != "480P"):
        raise APIError("Choose MiniMax-H3 (480P/768P), MiniMax-H3-Highspeed, or MiniMax-H3-Lite for 480P.")
    image_paths = [Path(image) for image in images]
    # Native frame roles cannot coexist with video or other image references.
    native_first_frame = first_frame is not None and not image_paths and proxy_video is None
    if first_frame is not None:
        image_paths.insert(0, Path(first_frame))
    if len(image_paths) > 9:
        raise APIError("H3 accepts up to nine reference images per request.")
    media = []
    image_role = "first_frame" if native_first_frame else "reference_image"
    for image in image_paths:
        image_type = IMAGE_TYPES.get(image.suffix.lower())
        if image_type is None:
            raise APIError(f"Unsupported H3 reference image format: {image.suffix}.")
        media.append((image, "image", image_type, 30_000_000, image_role))
    if proxy_video is not None:
        video = Path(proxy_video)
        if video.suffix.lower() != ".mp4":
            raise APIError("H3 proxy video must be an MP4.")
        media.append((video, "video", "video/mp4", 50_000_000, "reference_video"))

    encoded_size = 0
    for path, _, _, limit, _ in media:
        if not path.is_file():
            raise APIError(f"H3 reference file does not exist: {path}.")
        size = path.stat().st_size
        if not 0 < size <= limit:
            raise APIError(f"H3 reference {path.name} must be nonempty and at most {limit // 1_000_000} MB.")
        encoded_size += 4 * ((size + 2) // 3)
    if encoded_size >= MAX_REQUEST_BYTES:
        raise APIError("H3 reference media exceed the 64 MB request limit after Base64 encoding.")
    body = {
        "model": model,
        "content": [{"type": "text", "text": prompt}] + [_reference(*asset) for asset in media],
        "duration": duration,
        "resolution": resolution,
        "ratio": "16:9",
    }
    if not native_h3:
        body["generate_audio"] = False
    return body


def _error_detail(payload):
    parts = []
    error = payload.get("error")
    if isinstance(error, dict):
        kind = error.get("type")
        if _safe_token(kind):
            parts.append(kind)
        code = error.get("code")
        if code is None:
            match = re.search(r"\((\d{3,6})\)\s*$", str(error.get("message", "")))
            code = match[1] if match else None
        if re.fullmatch(r"\d{3,6}", str(code)):
            parts.append(f"MiniMax {code}")
    request_id = payload.get("request_id")
    if _safe_token(request_id):
        parts.append(f"request {request_id}")
    return f" ({', '.join(parts)})" if parts else ""


def _transport_detail(exc):
    reason = exc.reason if isinstance(exc, URLError) else exc
    if isinstance(reason, ssl.SSLError):
        return type(reason).__name__
    return errno.errorcode.get(getattr(reason, "errno", None), type(reason).__name__)


def _connection_rejected(exc):
    reason = exc.reason if isinstance(exc, URLError) else exc
    return isinstance(reason, socket.gaierror) or getattr(reason, "errno", None) in CONNECTION_REJECTIONS


def _default_ssl_context():
    cafile = os.environ.get("SSL_CERT_FILE", "").strip()
    if cafile and os.path.isfile(cafile):
        return ssl.create_default_context(cafile=cafile)
    return ssl.create_default_context()


class H3Client:
    resolution = "480P"
    _response_error_detail = staticmethod(_error_detail)

    def __init__(self, region="cn", api_key=None, timeout=60, *, model=MODEL):
        if region not in BASE_URLS:
            raise APIError("Choose MiniMax region cn or intl.")
        self.base_url = BASE_URLS[region]
        self.timeout = timeout
        self.model = model
        self._api_key = (api_key if api_key is not None else os.environ.get("MINIMAX_API_KEY", "")).strip()
        if not self._api_key or any(character.isspace() for character in self._api_key):
            raise APIError("Set MINIMAX_API_KEY to a valid single-token MiniMax API key.")
        ssl_ctx = _default_ssl_context()
        self._api_opener = build_opener(HTTPSHandler(context=ssl_ctx), _NoRedirect())
        self._cdn_opener = build_opener(HTTPSHandler(context=ssl_ctx), _HTTPSRedirect())

    def _json(self, operation, path, body=None):
        creating = body is not None
        data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8") if creating else None
        if data is not None and len(data) > MAX_REQUEST_BYTES:
            raise APIError("H3 request body exceeds 64 MB.")
        headers = {"Authorization": f"Bearer {self._api_key}", "Accept": "application/json"}
        if creating:
            headers["Content-Type"] = "application/json"
        request = Request(self.base_url + path, data=data, headers=headers)
        try:
            with self._api_opener.open(request, timeout=self.timeout) as response:
                payload = json.load(response)
        except HTTPError as exc:
            with exc:
                try:
                    detail = self._response_error_detail(json.load(exc))
                except (ValueError, TypeError, AttributeError, OSError, HTTPException):
                    detail = ""
            message = f"H3 {operation} returned HTTP {exc.code}{detail}."
            if exc.code == 400 and "InputImageSensitiveContentDetected" in detail:
                code_match = re.search(r"(InputImageSensitiveContentDetected(?:\.[A-Za-z0-9_]+)?)", detail)
                idx_match = re.search(r"content\[(\d+)\]", detail)
                raise SensitiveContentError(
                    message,
                    status_code=exc.code,
                    provider_code=code_match.group(1) if code_match else "InputImageSensitiveContentDetected",
                    content_index=int(idx_match.group(1)) if idx_match else None,
                ) from None
            if creating and exc.code not in PEER_REJECTIONS:
                raise SubmissionUncertain(f"{message} A task may have been created.", status_code=exc.code) from None
            raise APIError(message, status_code=exc.code, retryable=exc.code == 429 or exc.code >= 500) from None
        except (OSError, HTTPException) as exc:
            message = f"H3 {operation} connection failed ({_transport_detail(exc)})."
            if creating and not _connection_rejected(exc):
                raise SubmissionUncertain(f"{message} A task may have been created.") from None
            raise APIError(message, retryable=True) from None
        except ValueError:
            payload = None

        if not isinstance(payload, dict):
            message = f"H3 {operation} returned an invalid JSON response."
            if creating:
                raise SubmissionUncertain(f"{message} A task may have been created.")
            raise APIError(message, retryable=True)
        return payload

    def submit(self, prompt, images=(), proxy_video=None, duration=6, *, first_frame=None):
        body = build_request(prompt, images, proxy_video, duration, first_frame=first_frame, model=self.model,
                             resolution=self.resolution)
        payload = self._json("submission", "/v2/video_generation", body)
        task_id = payload.get("task_id")
        if not _safe_token(task_id):
            raise SubmissionUncertain(
                "H3 returned no valid task ID. A task may have been created" + _error_detail(payload) + "."
            )
        return task_id

    def status(self, task_id):
        if not _safe_token(task_id):
            raise APIError("Invalid H3 task ID.")
        payload = self._json("query", f"{QUERY_PATH}/{task_id}")
        task = payload.get("task", payload)
        status = task.get("status") if isinstance(task, dict) else None
        if not isinstance(status, str) or status not in TASK_STATES:
            raise APIError("H3 returned an unknown task status" + _error_detail(payload) + ".", retryable=True)
        return task

    def check_access(self):
        """Check account access to the read-only task list without returning account data."""
        payload = self._json("list", QUERY_PATH + "?page_num=1&page_size=1")
        if not isinstance(payload.get("items"), list):
            raise APIError("H3 returned an invalid task list" + _error_detail(payload) + ".")

    def download(self, url, output):
        if not isinstance(url, str) or not _is_https(url):
            raise APIError("H3 did not return a valid HTTPS download URL.")
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise FileExistsError(output)
        request = Request(url, headers={"Accept-Encoding": "identity"})
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".h3-", suffix=".part", delete=False) as handle:
                temporary = Path(handle.name)
                try:
                    with self._cdn_opener.open(request, timeout=self.timeout) as response:
                        shutil.copyfileobj(response, handle)
                        length = response.headers.get("Content-Length")
                        if handle.tell() == 0 or (length and length.isdecimal() and handle.tell() != int(length)):
                            raise APIError("H3 download was empty or incomplete.", retryable=True)
                except HTTPError as exc:
                    exc.close()
                    raise APIError(f"H3 download returned HTTP {exc.code}.", status_code=exc.code, retryable=True) from None
                except (OSError, HTTPException) as exc:
                    raise APIError(f"H3 download failed ({_transport_detail(exc)}).", retryable=True) from None
            os.link(temporary, output)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return output
