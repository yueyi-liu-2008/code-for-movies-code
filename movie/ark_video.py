"""Volcengine Ark Seedance 2.5 multimodal video submission and polling."""

import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat

from PIL import Image, ImageOps

from .h3 import APIError, H3Client, SubmissionUncertain, _is_https, _safe_token


MODEL = "doubao-seedance-2-5-260628"
RESOLUTION = "480p"
BASE_URL = "https://ark.cn-beijing.volces.com"
TASKS = "/api/v3/contents/generations/tasks"
MAX_PROMPT_CHARS = 20000


def ark_base_url():
    return os.environ.get("CODE_MOVIES_ARK_BASE_URL", BASE_URL).strip().rstrip("/") or BASE_URL


def ark_video_model():
    return os.environ.get("CODE_MOVIES_ARK_VIDEO_MODEL", MODEL).strip() or MODEL


def _prepare_ark_prompt(prompt, *, has_video=False, has_images=False):
    """Normalize reference placeholders to Ark @Video1/@ImageN tokens and strip unsupported flags."""
    text = prompt
    if has_video or re.search(r"<\s*Video\s+1\s*>", text):
        text = re.sub(r"<\s*Video\s+1\s*>", "@Video1", text)
    if has_images:
        text = re.sub(r"<\s*Picture\s+(\d+)\s*>", r"@Image\1", text)
    stripped = re.sub(
        r"(?<!\S)--camera_?fixed(?:=[^\s]+|[^\S\n]+(?:true|false|1|0))?",
        "",
        text,
        flags=re.IGNORECASE,
    )
    if stripped != text:
        text = "\n".join(re.sub(r"[ \t]{2,}", " ", line).strip() for line in stripped.splitlines())
    return text.strip()


def ark_key():
    key = os.environ.get("ARK_API_KEY", "").strip()
    if not key:
        path = Path.home() / ".config/code-for-movies/ark-video.key"
        if not path.is_file() or stat.S_IMODE(path.stat().st_mode) & 0o077:
            raise APIError("Set ARK_API_KEY or supply the dedicated private Ark credential (0600).")
        key = path.read_text().strip()
    if not key or any(c.isspace() for c in key):
        raise APIError("Invalid Ark credential format.")
    return key


def bound_video_url(video):
    """The published URL must belong to the exact accepted white guide on disk."""
    path = Path(video)
    manifest = path.with_name("ark-video-reference.json")
    if not manifest.is_file():
        raise APIError("An Ark video reference requires a published HTTPS URL or Ark video asset.")
    binding = json.loads(manifest.read_text())
    if (binding.get("file") != path.name or
            binding.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise APIError("The published Ark reference belongs to a different local video.")
    return binding["url"]


def _original_seedream_reference(path, binding_path, index, role):
    """Pass the original provider URL for a Seedream text-to-image or image-to-image result unchanged."""
    origin = json.loads(binding_path.read_text(encoding="utf-8"))
    model = origin.get("model", "")
    if (origin.get("source_file") != path.name or origin.get("mode") not in ("text_to_image", "image_to_image")
            or not re.fullmatch(r"doubao-seedream-5-0-(?:pro|flash)(?:-[0-9]{6})?", model)
            or origin.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise APIError("The Ark origin receipt does not identify this unmodified Seedream image.")
    url = origin.get("url")
    if not isinstance(url, str) or not _is_https(url):
        raise APIError("The Seedream generation receipt has no original HTTPS image URL.")
    with Image.open(path) as picture:
        size = list(picture.size)
    item = {"type": "image_url", "role": role, "image_url": {"url": url}}
    receipt = {"index": index, "role": role, "source_file": str(path.resolve()), "sent_file": str(path.resolve()),
               "dimensions": size, "normalized": False, "transport": "ark_original_https",
               "origin_provider": "volcengine_ark", "origin_model": model,
               "origin_receipt": str(binding_path.resolve()), "sha256": origin["sha256"]}
    if origin.get("request_id"):
        receipt["origin_request_id"] = origin["request_id"]
    return item, receipt


def _image_reference(path, index, role, directory):
    """Keep reference pixels unchanged when they already satisfy Ark's documented bounds."""
    path = Path(path)
    binding = path.with_name(path.name + ".ark-origin.json")
    if binding.is_file():
        return _original_seedream_reference(path, binding, index, role)
    with Image.open(path) as picture:
        width, height = picture.size
        transformed = False
        if (picture.format in {"JPEG", "PNG", "WEBP"} and min(width, height) >= 300
                and max(width, height) <= 6000 and .4 <= width / height <= 2.5):
            mime = Image.MIME[picture.format]
            data = path.read_bytes()
            if len(data) > 900_000 and picture.format == "PNG":
                transformed = True
                rgb = ImageOps.exif_transpose(picture).convert("RGB")
                stream = io.BytesIO()
                rgb.save(stream, "JPEG", quality=92, optimize=True)
                data, mime = stream.getvalue(), "image/jpeg"
                width, height = rgb.size
        else:
            transformed = True
            rgb = ImageOps.exif_transpose(picture).convert("RGB")
            width, height = rgb.size
            canvas = (max(width, math.ceil(.4 * height)), max(height, math.ceil(.4 * width)))
            if canvas != rgb.size:
                rgb = ImageOps.pad(rgb, canvas, color=(34, 34, 34))
            scale = max(300/min(rgb.size), min(1.0, 6000/max(rgb.size)))
            if scale != 1.0:
                rgb = rgb.resize(tuple(round(s*scale) for s in rgb.size), Image.Resampling.LANCZOS)
            stream = io.BytesIO()
            rgb.save(stream, "JPEG", quality=92, optimize=True)
            data, mime = stream.getvalue(), "image/jpeg"
            width, height = rgb.size
    if not 0 < len(data) < 30_000_000:
        raise APIError("Ark reference image exceeds the supported size.")
    sent_path = path
    if transformed and directory is not None:
        directory.mkdir(exist_ok=True)
        sent_path = directory / f"reference-{index:02d}.png"
        sent_path.write_bytes(data)
    url = "data:" + mime + ";base64," + base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "role": role, "image_url": {"url": url}}, {
        "index": index, "role": role, "source_file": str(path.resolve()), "sent_file": str(sent_path.resolve()),
        "dimensions": [width, height], "normalized": transformed, "transport": "inline_data",
    }


class ArkVideoClient(H3Client):
    min_clip_seconds = 4
    resolution = RESOLUTION

    def __init__(self, api_key=None, timeout=150, *, video_resolver=None, generate_audio=False, model=None, base_url=None):
        super().__init__(
            api_key=ark_key() if api_key is None else api_key,
            timeout=timeout,
            model=ark_video_model() if model is None else model,
        )
        self.base_url = ark_base_url() if base_url is None else base_url.rstrip("/")
        self.video_resolver = video_resolver
        self.generate_audio = bool(generate_audio)

    def _response_error_detail(self, payload):
        error = payload.get("error") if isinstance(payload, dict) else None
        if not isinstance(error, dict):
            return ""
        detail = str(error.get("code", "")) + " " + str(error.get("message", ""))
        detail = detail.replace(self._api_key, "[credential]")
        detail = re.sub(r"(?i)(?:https?://|data:|bearer\s+)\S+|[A-Za-z0-9+/=]{60,}", "[redacted]", detail)
        return " (" + " ".join(detail.split())[:350] + ")"

    def submit(self, prompt, images=(), proxy_video=None, duration=6, *, first_frame=None):
        if type(duration) is not int or not 4 <= duration <= 30:
            raise APIError("Ark video duration must be 4 to 30 seconds.")
        pictures = list(images)
        native_opening = first_frame is not None and not pictures and proxy_video is None
        if first_frame is not None:
            pictures.insert(0, first_frame)
        if len(pictures) > 30 or not isinstance(prompt, str) or not prompt.strip():
            raise APIError("Provide a nonempty Ark prompt and no more than 30 pictures.")
        prompt = _prepare_ark_prompt(
            prompt,
            has_video=proxy_video is not None,
            has_images=bool(pictures),
        )
        if not prompt or len(prompt) > MAX_PROMPT_CHARS:
            raise APIError(f"Provide a nonempty Ark prompt of at most {MAX_PROMPT_CHARS} characters.")
        content = [{"type": "text", "text": prompt}]
        directory = Path(proxy_video).parent / "ark-inputs" if proxy_video is not None else None
        image_manifest = []
        for index, path in enumerate(pictures, 1):
            role = "first_frame" if native_opening else "reference_image"
            item, receipt = _image_reference(path, index, role, directory)
            content.append(item)
            image_manifest.append(receipt)
        if proxy_video is not None:
            from .pipeline import write
            video = Path(proxy_video)
            manifest = video.with_name("ark-video-reference.json")
            video_sha = hashlib.sha256(video.read_bytes()).hexdigest()
            url = None
            if manifest.is_file():
                try:
                    url = bound_video_url(video)
                except APIError:
                    if self.video_resolver is None:
                        raise
            if url is None:
                if self.video_resolver is None:
                    url = bound_video_url(video)
                else:
                    url = self.video_resolver(video)
                    if not isinstance(url, str) or not _is_https(url):
                        raise APIError("Ark reference_video requires a published HTTPS video URL.")
                    write(manifest, {"file": video.name, "sha256": video_sha, "url": url})
            if not isinstance(url, str) or not _is_https(url):
                raise APIError("Ark reference_video requires a published HTTPS video URL.")
            content.append({"type": "video_url", "role": "reference_video", "video_url": {"url": url}})
        body = {"model": self.model, "content": content, "resolution": self.resolution,
                "duration": duration, "ratio": "adaptive" if native_opening else "16:9",
                "generate_audio": self.generate_audio}
        if proxy_video is not None:
            body["omni_reference_task_type"] = "reference"
            receipt = {k: v for k, v in body.items() if k != "content"}
            receipt.update(images=image_manifest, prompt=prompt,
                           video={"file": video.name, "role": "reference_video", "binding": manifest.name})
            write(video.with_name("ark-inputs.json"), receipt)
        result = self._json("Seedance submission", TASKS, body)
        task_id = result.get("id")
        if not _safe_token(task_id):
            raise SubmissionUncertain("Ark returned no generation task ID." + self._response_error_detail(result))
        return task_id

    def status(self, task_id):
        if not _safe_token(task_id):
            raise APIError("Invalid Ark video task ID.")
        task = self._json("Seedance query", f"{TASKS}/{task_id}")
        status = task.get("status")
        if status in {"failed", "expired", "cancelled", "canceled"}:
            detail = self._response_error_detail(task)
            if detail:
                print(f"Ark Seedance task {task_id}: {detail}", flush=True)
            return {"status": "failed" if status in {"failed", "expired"} else "cancelled", "error": detail}
        if status in {"queued", "running", "succeeded"}:
            if status != "succeeded":
                return {"status": status}
            content = task.get("content") or {}
            url = content.get("video_url")
            if not isinstance(url, str) or not _is_https(url):
                raise APIError("Ark video task has no downloadable HTTPS output yet.", retryable=True)
            return {"status": status, "content": {"url": url}}
        raise APIError("Ark returned an unrecognized video task status." + self._response_error_detail(task),
                       retryable=True)

    def check_access(self):
        result = self._json("Seedance task list", TASKS + "?page_num=1&page_size=1")
        if not isinstance(result.get("items"), list):
            raise APIError("Ark did not return a video task list.")
