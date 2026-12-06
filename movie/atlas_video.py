"""Atlas Cloud MiniMax H3 Fast 480P video generation and multimodal references."""

import base64
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from uuid import uuid4

from .h3 import APIError, H3Client, SubmissionUncertain, _is_https


API_PATH = "/api/v1/model"
MODEL = "minimax/h3-fast"
IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
ACTIVE = {"created": "queued", "queued": "queued", "starting": "queued", "pending": "queued",
          "running": "running", "processing": "running", "in_progress": "running"}


class AtlasH3Client(H3Client):
    min_clip_seconds = 5

    def __init__(self, api_key=None, timeout=90):
        if api_key is None:
            from .atlas_cloud import atlas_key
            api_key = atlas_key()
        if not isinstance(api_key, str) or not re.fullmatch(r"[A-Za-z0-9._~-]{16,512}", api_key):
            raise APIError("Invalid Atlas Cloud movie credential format.")
        super().__init__(api_key=api_key, timeout=timeout, model=MODEL)
        self.base_url = "https://api.atlascloud.ai"

    def check_access(self):
        # The direct MiniMax task-list route is unavailable on Atlas.
        self._atlas_json("model catalogue", "/v1/models", root="")

    def _detail(self, result):
        message = (result.get("msg") or result.get("message") or result.get("error") or
                   result.get("detail") or "")
        if isinstance(message, dict):
            message = message.get("message", "")
        return " ".join(str(message).replace(self._api_key, "[credential]").split())[:200]

    def _atlas_json(self, operation, path, data=None, content_type=None, *, creating=False, root=API_PATH):
        command = ["curl", "--disable", "--silent", "--show-error", "--proto", "=https",
                   "--max-time", str(self.timeout), "--config", "-", "--write-out", "\n%{http_code}",
                   "--header", "Accept: application/json"]
        auth = f'header = "Authorization: Bearer {self._api_key}"\n'.encode("ascii")
        with TemporaryDirectory(prefix="atlas-h3-request-") as temporary:
            if data is not None:
                request_body = Path(temporary) / "body"
                request_body.write_bytes(data)
                command.extend(["--header", f"Content-Type: {content_type}", "--data-binary", f"@{request_body}"])
            command.append(self.base_url + root + path)
            try:
                response = subprocess.run(command, input=auth, capture_output=True)
            except OSError as exc:
                raise APIError(f"Unable to start Atlas H3 {operation} ({type(exc).__name__}).") from None
        body, _, status = response.stdout.rpartition(b"\n")
        status_code = int(status) if status.isdigit() else 0
        if response.returncode:
            message = f"Atlas H3 {operation} transport failed (curl {response.returncode})."
            if creating and response.returncode not in {3, 4, 5, 6, 7, 26}:
                raise SubmissionUncertain(message)
            raise APIError(message, retryable=True)
        try:
            result = json.loads(body)
        except (ValueError, UnicodeError):
            result = None
        if not 200 <= status_code < 300:
            detail = self._detail(result) if isinstance(result, dict) else ""
            message = f"Atlas H3 {operation} returned HTTP {status_code}. {detail}".strip()
            if creating and (status_code == 0 or status_code >= 500 or status_code == 408 or
                             300 <= status_code < 400):
                raise SubmissionUncertain(message, status_code=status_code)
            raise APIError(message, status_code=status_code, retryable=status_code == 429 or status_code >= 500)
        if not isinstance(result, dict):
            message = f"Atlas H3 {operation} returned an invalid response."
            if creating:
                raise SubmissionUncertain(message)
            raise APIError(message, retryable=True)
        raw_code = result.get("code")
        if raw_code is not None:
            try:
                code = int(raw_code)
            except (TypeError, ValueError):
                code = None
            if code not in (0, 200, 201, 202):
                message = f"Atlas H3 {operation} returned API code {code}. {self._detail(result)}".strip()
                if creating and (code is None or code == 408 or code >= 500):
                    raise SubmissionUncertain(message, status_code=code)
                raise APIError(message, status_code=code, retryable=code == 429 or (code or 0) >= 500)
        return result

    def _upload(self, path, mime, kind):
        boundary = uuid4().hex
        # Supply an ASCII filename with a valid extension even when a local path uses Unicode.
        filename = f"reference{path.suffix.lower()}"
        prefix = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
                  f"filename=\"{filename}\"\r\nContent-Type: {mime}\r\n\r\n").encode("ascii")
        data = prefix + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode("ascii")
        result = self._atlas_json("reference upload", "/uploadMedia", data,
                                  f"multipart/form-data; boundary={boundary}")
        url = result.get("url")
        media = result.get("data")
        if not url and isinstance(media, dict):
            url = media.get("download_url") or media.get("url")
        if not isinstance(url, str) or not _is_https(url):
            raise APIError("Atlas H3 reference upload returned no HTTPS media URL.")
        return {"url": url, "type": kind}

    def submit(self, prompt, images=(), proxy_video=None, duration=6, *, first_frame=None):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 7000:
            raise APIError("H3 prompt must contain 1–7000 characters.")
        if type(duration) is not int or not self.min_clip_seconds <= duration <= 15:
            raise APIError("Atlas H3 Fast duration must be an integer from 5 to 15 seconds.")
        paths = [Path(image) for image in images]
        first = Path(first_frame) if first_frame is not None else None
        native_first_frame = first is not None and not paths and proxy_video is None
        if first is not None:
            paths.insert(0, first)
        if len(paths) > 9:
            raise APIError("Atlas H3 accepts up to nine reference images.")
        media = []
        for path in paths:
            mime = IMAGE_TYPES.get(path.suffix.lower())
            if mime is None or not path.is_file() or not 0 < path.stat().st_size <= 30_000_000:
                raise APIError(f"Invalid Atlas H3 reference image {path.name}.")
            media.append((path, mime, "image"))
        if proxy_video is not None:
            path = Path(proxy_video)
            if path.suffix.lower() != ".mp4" or not path.is_file() or not 0 < path.stat().st_size <= 50_000_000:
                raise APIError(f"Invalid Atlas H3 white model video {path.name}.")
            media.append((path, "video/mp4", "video"))

        payload = {"prompt": prompt, "duration": duration, "resolution": "480P", "prompt_expansion": False}
        if native_first_frame:
            path, mime, _ = media[0]
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            payload.update(model=f"{MODEL}/image-to-video", image=f"data:{mime};base64,{data}")
        elif media:
            payload.update(model=f"{MODEL}/reference-to-video", ratio="16:9",
                           refers=[self._upload(*asset) for asset in media])
        else:
            payload.update(model=f"{MODEL}/text-to-video", ratio="16:9")

        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        result = self._atlas_json("submission", "/generateVideo", data, "application/json", creating=True)
        task = result.get("data", result)
        task_id = task.get("id") if isinstance(task, dict) else None
        if not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", task_id):
            raise SubmissionUncertain("Atlas H3 returned no valid task ID. A task may have been created.")
        return task_id

    def status(self, task_id):
        if not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", task_id):
            raise APIError("Invalid Atlas H3 task ID.")
        result = self._atlas_json("query", f"/prediction/{task_id}")
        task = result.get("data", result)
        state = task.get("status") if isinstance(task, dict) else None
        if state in ("completed", "succeeded"):
            urls = task.get("outputs")
            if not isinstance(urls, list) or not urls or not isinstance(urls[0], str) or not _is_https(urls[0]):
                raise APIError("Atlas H3 returned no video download URL.", retryable=True)
            return {"status": "succeeded", "content": {"url": urls[0]}}
        if state in ("failed", "timeout", "error"):
            detail = self._detail(task)
            if detail:
                print(f"Atlas H3 task {task_id} detail: {detail}", flush=True)
            return {"status": "failed"}
        if state in ("cancelled", "canceled"):
            return {"status": "cancelled"}
        if isinstance(state, str) and state in ACTIVE:
            return {"status": ACTIVE[state]}
        raise APIError("Atlas H3 returned an unknown task status.", retryable=True)
