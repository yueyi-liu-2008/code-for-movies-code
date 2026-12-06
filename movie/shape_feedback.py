"""Refine one coarse custom prop against its filmed identity crop during reconstruction."""

import copy
import json
import math
import re
from itertools import product
from pathlib import Path
from subprocess import SubprocessError
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops, ImageDraw, ImageStat

from .appearance_db import resolve_identity_color, resolve_prompt_name
from .bootstrap_agent import part_shape
from .geometry import _render, _write_json
from .media import ffmpeg
from .pipeline import valid_world
from .subject_geometry import _basis, _rotate
from .vehicle_geometry import _is_passenger


def _candidate(review, context, images):
    custom = set(context.get("custom_shape_ids", ()))
    primary = {i for s in context["plan"]["shots"] for i in s.get("identity_ids", [])}
    registered = {i["id"] for i in context.get("identities", []) if i.get("kind") == "prop"}
    objects = {u["entity"]["id"]: u["entity"] for u in review["entity_updates"]}
    frames = set(context["evidence"]["sampled_frames"])
    if not images:
        return None
    ranked = []
    for ref in review.get("reference_candidates", []):
        eid, frame, box = ref["id"], ref["frame"], ref.get("bbox")
        if (
            ref["kind"] != "identity"
            or eid not in custom
            or frame not in frames
            or not isinstance(box, (list, tuple))
            or len(box) != 4
        ):
            continue
        obj = objects.get(eid)
        if not obj or obj["kind"] != "prop" or obj.get("articulations") or not 1 <= len(obj["parts"]) <= 3:
            continue
        if any(p["shape"] not in ("box", "sphere", "capsule", "cylinder") for p in obj["parts"]):
            continue
        if _is_passenger(obj, ref.get("view", ""), {p["id"]: p for p in obj["parts"]}):
            continue
        if not all(type(n) in (float, int) and math.isfinite(n) for n in box):
            continue
        x, y, w, h = box
        if not (0 <= x < x + w <= 1 and 0 <= y < y + h <= 1 and 0.025 <= w * h <= 0.88):
            continue
        if eid not in primary and w * h < (0.10 if eid in registered else 0.16):
            continue
        source = Path(images[0]).parent / "output" / f"{frame:04d}.png"
        if source.is_file():
            ranked.append((w * h, ref, obj, source))
    for _, ref, obj, source in sorted(ranked, key=lambda row: -row[0]):
        with Image.open(source) as original:
            x, y, w, h = ref["bbox"]
            crop = original.crop(
                (
                    round(x * original.width),
                    round(y * original.height),
                    round((x + w) * original.width),
                    round((y + h) * original.height),
                )
            ).convert("RGB")
        if min(crop.size) >= 48 and max(ImageStat.Stat(crop).stddev) >= 7:
            return ref, obj, crop
    return None


def _bounds(parts):
    by_id = {p["id"]: p for p in parts}
    corners = []
    for part in parts:
        chain = []
        owner = part
        while owner:
            if len(chain) >= len(parts):
                raise ValueError("Cyclic prop part hierarchy.")
            chain.append((_basis(owner["rotation"]), owner["position"]))
            owner = by_id[owner["parent_id"]] if owner["parent_id"] is not None else None
        for signs in product((-0.5, 0.5), repeat=3):
            point = [s * k for s, k in zip(part["size"], signs)]
            for rotation, translation in chain:
                point = [x + y for x, y in zip(_rotate(rotation, point), translation)]
            corners.append(point)
    return [(min(axis), max(axis)) for axis in zip(*corners)]


def _views(obj, temp, bounds, *, appearance=None):
    # Isolate the prop for inspection. Its persistent coordinates stay on the entity.
    scale = max(hi - lo for lo, hi in bounds)
    local = copy.deepcopy(obj)
    local.update(position=[0, 0, 0], yaw=0)
    for part in local["parts"]:
        for name in ("position", "size"):
            part[name] = [n / scale for n in part[name]]
    center = [(hi + lo) / (2 * scale) for lo, hi in bounds]
    shots = []
    for i, offset in enumerate(((1.25, 0.55, 1.65), (-1.65, 0.35, -0.95))):
        key = {"frame": i, "position": [a + b for a, b in zip(center, offset)], "target": center, "fov": 43}
        shots.append(
            {"start_frame": i, "end_frame": i + 1, "scene_id": obj["scene_id"], "tracks": [], "camera": [key]}
        )
    side = 176
    color = resolve_identity_color(obj, appearance)
    prop_colors = {obj["id"]: color} if color else {}
    simulation = {
        "fps": 2,
        "frames": 2,
        "width": side,
        "height": side,
        "shots": shots,
        "world": {"entities": [local], "connections": []},
        "prop_colors": prop_colors,
        "identity_colors": prop_colors,
    }
    video = temp / "views.mp4"
    _render(simulation, temp / "input.json", video, temp / "camera.json")
    data = ffmpeg("-v", "error", "-i", video, "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
    stride = side * side * 3
    if len(data) != 2 * stride:
        raise ValueError("Expected two diagnostic renders.")
    rendered = [Image.frombytes("RGB", (side, side), data[i * stride : (i + 1) * stride]) for i in range(2)]
    if any(max(ImageStat.Stat(im).stddev) < 3 for im in rendered):
        raise ValueError("Prop is not readable in both rendered views.")
    return rendered


def _sheet(crop, views, frame, target):
    canvas = Image.new("RGB", (510, 182), "#212327")
    draw = ImageDraw.Draw(canvas)
    for i, (im, label) in enumerate(
        zip([crop, *views], [f"Source  f{frame}", "Model  1", "Model  2"])
    ):
        tile = im.copy()
        tile.thumbnail((168, 162), Image.Resampling.LANCZOS)
        canvas.paste(tile, (170 * i + (170 - tile.width) // 2, 18 + (162 - tile.height) // 2))
        draw.text((3 + 170 * i, 2), label, fill="white")
    canvas.save(target, quality=90)


def _object(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _schema():
    text = {"type": "string"}
    vector = {"type": "array", "items": {"type": "number"}}
    return _object(
        {
            "contours": {"type": "array", "items": _object({"id": text, "rings": text, "seen": text})},
            "details": {
                "type": "array",
                "items": _object(
                    {
                        "id": text,
                        "parent": text,
                        "shape": text,
                        "center": vector,
                        "size": vector,
                        "seen": text,
                    }
                ),
            },
        }
    )


def _apply(obj, patch):
    from .bootstrap_agent import SHAPES

    contours, details = patch["contours"], patch["details"]
    if len(contours) > 2 or len(details) > 2:
        raise ValueError("Too many contour edits.")
    parts = copy.deepcopy(obj["parts"])
    original = {p["id"]: p for p in parts}
    edited = set()
    for row in [*contours, *details]:
        pid = row["id"]
        if not pid or pid in edited or not 1 <= len(row["seen"].strip()) <= 240:
            raise ValueError("Each change needs a unique part and visible evidence.")
        edited.add(pid)
    for row in contours:
        shape = part_shape(row["rings"])
        if not isinstance(shape, dict) or row["id"] not in original:
            raise ValueError("Contours must reshape an existing part.")
        rings = shape["profile"]
        if (
            rings[0][0] > -0.42
            or rings[-1][0] < 0.42
            or any(max(r[axis] for r in rings) < 0.32 for axis in (1, 2))
            or max(min(r[1:3]) for r in rings) < 0.18
        ):
            raise ValueError("Contour would collapse the original part.")
        original[row["id"]]["shape"] = shape
    for row in details:
        if (
            not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,47}", row["id"])
            or row["id"] in original
            or row["parent"] not in original
            or row["shape"] not in SHAPES
        ):
            raise ValueError("Invalid new part or attachment parent.")
        center, dims = row["center"], row["size"]
        if (
            len(center) != 3
            or len(dims) != 3
            or any(type(n) not in (int, float) or not math.isfinite(n) for n in [*center, *dims])
            or any(not 1 <= n <= 95 for n in dims)
            or any(abs(c) > 50 + s / 2 for c, s in zip(center, dims))
            or math.prod(n / 100 for n in dims) > 0.18
        ):
            raise ValueError("Detail must be small and attached to its parent.")
        parent_size = original[row["parent"]]["size"]
        parts.append(
            {
                "id": row["id"],
                "parent_id": row["parent"],
                "shape": row["shape"],
                "position": [c * p / 100 for c, p in zip(center, parent_size)],
                "size": [s * p / 100 for s, p in zip(dims, parent_size)],
                "rotation": [0, 0, 0],
            }
        )
    candidate = {**obj, "parts": parts}
    valid_world({"entities": [candidate], "scenes": [{"id": obj["scene_id"]}]})
    for axis, ((lo, hi), (new_lo, new_hi)) in enumerate(zip(_bounds(obj["parts"]), _bounds(parts))):
        # Preserve bulk dimensions and the support plane despite an attached detail's local frame.
        if new_lo < lo - (0.03 if axis == 1 else 0.18) * (hi - lo) or new_hi > hi + 0.18 * (hi - lo):
            raise ValueError("Detail extends too far beyond the measured prop.")
    return candidate


def _replace(review, candidate, evidence):
    return {
        **review,
        "entity_updates": [
            {**row, "entity": candidate, "state_note": row.get("state_note", "") + " " + evidence}
            if row["entity"]["id"] == candidate["id"]
            else row
            for row in review["entity_updates"]
        ],
    }


def refine_uncertain_subject(agent, review, context, images, workdir):
    """Optionally apply one visually grounded part patch per actual generation attempt."""
    folder = Path(workdir) / "geometry-contour"
    log = folder / "decision.json"
    record = {}
    try:
        item = _candidate(review, context, images)
        if item is None:
            return review
        ref, obj, crop = item
        source = {
            "id": obj["id"],
            "frame": ref["frame"],
            "bbox": ref["bbox"],
            "size": obj["size"],
            "parts": obj["parts"],
        }
        try:
            folder.mkdir()
        except FileExistsError:
            # A reserved or interrupted attempt never submits a second request.
            if log.is_file():
                prior = json.loads(log.read_text())
                if prior.get("status") == "applied" and prior.get("source") == source:
                    return _replace(review, _apply(obj, prior["patch"]), prior["evidence"])
            return review
        record = {"status": "started", "source": source}
        _write_json(log, record)
        appearance = context.get("appearance") or context.get("identities")
        with TemporaryDirectory(dir=folder) as tmp:
            temp = Path(tmp)
            bounds = _bounds(obj["parts"])
            before = _views(obj, temp, bounds, appearance=appearance)
            sheet = folder / "before.jpg"
            _sheet(crop, before, ref["frame"], sheet)
            prompt = (
                "Compare the Source crop with the two Model views of the supplied subject. "
                "Only change contours or attachments visibly supported by the source. If uncertain output two empty arrays. "
                "Up to two contours on existing part IDs, retaining size/pose. Use rings:y,rx,rz,dz/... "
                "with 2-12 ascending rows, percent of local part size. y=-50..50, radii 0..50, dz shifts depth. "
                "Up to two small attached primitive details, new id and existing parent. center and size are "
                "XYZ percentages of parent dimensions (origin at parent center), Y up. For each change give the visible "
                "feature in seen. Ignore texture, shadow, tiny markings and occluded faces.\n"
                + json.dumps(
                    {
                        "subject_id": obj["id"],
                        "source_frame": ref["frame"],
                        "name": resolve_prompt_name(obj, appearance),
                        "view": ref.get("view", ""),
                        "parts": obj["parts"],
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            patch = agent._request("geometry-contour", prompt, _schema(), [sheet], "low")
            if not (patch["contours"] or patch["details"]):
                _write_json(log, {**record, "status": "kept", "reason": "No clear missing contour."})
                return review
            candidate = _apply(obj, patch)
            after = _views(candidate, temp, bounds, appearance=appearance)
            _sheet(crop, after, ref["frame"], folder / "after.jpg")
            if not any(ImageChops.difference(a, b).getbbox() for a, b in zip(before, after)):
                raise ValueError("Patch produced no visible change.")
        features = "; ".join(r["seen"] for r in [*patch["contours"], *patch["details"]])
        fps = context["evidence"].get("fps") or 24
        evidence = f"Contour f{ref['frame']} ({ref['frame'] / fps:.2f}s): {features}"
        _write_json(log, {**record, "status": "applied", "patch": patch, "evidence": evidence})
        return _replace(review, candidate, evidence)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, IndexError, SubprocessError) as exc:
        if record:
            try:
                _write_json(log, {**record, "status": "kept", "reason": str(exc)[:500]})
            except OSError:
                print(f"Geometry contour kept original; could not write {log}.", flush=True)
        else:
            print(f"Geometry contour kept original: {exc}", flush=True)
        return review
