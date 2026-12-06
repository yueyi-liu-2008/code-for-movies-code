"""Create or edit a movie opening frame with Atlas Cloud's GPT Image 2 endpoints."""

import json
import re
import tempfile
import time
from pathlib import Path

from .atlas_video import AtlasH3Client, IMAGE_TYPES
from .h3 import APIError, SubmissionUncertain
from .opening_images import MAX_OPENING_REFERENCES, OpeningImageError, _save_png
from .pipeline import read, write


TEXT_MODEL = "openai/gpt-image-2/text-to-image"
EDIT_MODEL = "openai/gpt-image-2/edit"
SIZE = "2048x1152"


class AtlasImages:
    def __init__(self, api_key=None, *, timeout=600, poll_interval=4):
        self.client = AtlasH3Client(api_key=api_key)
        self.timeout = timeout
        self.poll_interval = poll_interval

    def generate(self, description, sources, output):
        output = Path(output)
        if output.exists():
            raise FileExistsError(output)
        if not isinstance(description, str) or not description.strip():
            raise ValueError("The opening image needs a frame description.")
        sources = [Path(path).resolve(strict=True) for path in sources]
        if len(sources) > MAX_OPENING_REFERENCES or len(set(sources)) != len(sources):
            raise ValueError(f"Provide up to {MAX_OPENING_REFERENCES} distinct opening image references.")
        for source in sources:
            if not source.is_file() or source.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                raise ValueError(f"Expected a JPEG or PNG reference: {source}")

        model = EDIT_MODEL if sources else TEXT_MODEL
        prompt = ("Create a single 16:9 opening film frame in the requested visual style. "
                  "Use photographic materials and lighting when the brief leaves the style open. Respect the "
                  "camera direction, screen positions, apparent scale and physical contacts. ")
        if sources:
            prompt += ("Use each numbered reference in its listed role. Preserve the visible identity, "
                       "surface features and illumination assigned to each reference. ")
        request = {"model": model, "size": SIZE, "quality": "medium", "output_format": "png",
                   "prompt": prompt + "\n" + description.strip()}
        manifest = output.with_suffix(".atlas.json")
        spec = {"request": request, "sources": [str(path) for path in sources]}
        if manifest.is_file():
            saved = read(manifest)
            if any(saved.get(key) != val for key, val in spec.items()):
                raise OpeningImageError(f"The recorded Atlas image task uses a different frame description or references: {manifest}")
            task_id = saved.get("prediction_id")
            if not task_id:
                raise OpeningImageError(f"Atlas image submission needs reconciliation against provider history: {manifest}")
        else:
            body = request.copy()
            if sources:
                body["images"] = [self.client._upload(path, IMAGE_TYPES[path.suffix.lower()], "image")["url"]
                                  for path in sources]
            write(manifest, {**spec, "state": "submitting"})
            try:
                result = self.client._atlas_json("opening image submission", "/generateImage",
                                                json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                                "application/json", creating=True)
            except SubmissionUncertain as exc:
                raise OpeningImageError(f"Atlas image submission has no confirmed response: {manifest}") from exc
            except APIError:
                manifest.unlink(missing_ok=True)
                raise
            task = result.get("data", result)
            task_id = task.get("id") if isinstance(task, dict) else None
            if not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", task_id):
                raise OpeningImageError(f"Atlas returned no image prediction ID: {manifest}")
            write(manifest, {**spec, "state": "submitted", "prediction_id": task_id})

        return self._wait(output, manifest, spec, task_id)

    def resume(self, sources, output):
        """Continue the exact paid request recorded for this opening-frame variant."""
        output = Path(output)
        manifest = output.with_suffix(".atlas.json")
        saved = read(manifest)
        ordered = [str(Path(path).resolve(strict=True)) for path in sources]
        if saved.get("sources") != ordered:
            raise OpeningImageError(f"The recorded Atlas image task uses different references: {manifest}")
        task_id = saved.get("prediction_id")
        if not task_id:
            raise OpeningImageError(f"Atlas image submission needs reconciliation against provider history: {manifest}")
        return self._wait(output, manifest, {"request": saved["request"], "sources": ordered}, task_id)

    def _wait(self, output, manifest, spec, task_id):
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            try:
                result = self.client.status(task_id)
                if result["status"] == "succeeded":
                    with tempfile.TemporaryDirectory(prefix="atlas-opening-") as scratch:
                        raw = Path(scratch) / "atlas-image.png"
                        self.client.download(result["content"]["url"], raw)
                        _save_png(raw, output)
                    write(manifest, {**spec, "state": "completed", "prediction_id": task_id})
                    return output
                if result["status"] in ("failed", "cancelled"):
                    write(manifest, {**spec, "state": result["status"], "prediction_id": task_id})
                    raise OpeningImageError(f"Atlas opening image prediction {task_id} {result['status']}.")
            except APIError as exc:
                if not exc.retryable:
                    raise
            time.sleep(min(self.poll_interval, max(0, deadline - time.monotonic())))
        raise OpeningImageError(f"Atlas image prediction {task_id} is still pending; resume with the same output.")
