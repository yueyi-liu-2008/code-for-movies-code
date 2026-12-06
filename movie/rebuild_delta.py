"""Fit a submitted white-model guide to observed 2D landmarks in accepted footage."""

import copy
import json
import math
import re
from pathlib import Path

from PIL import Image, ImageDraw
from .appearance_db import resolve_identity_color, resolve_prompt_name
from .media import FPS, extract
from .subject_geometry import _basis, _rotate

ARRAY = {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "deep": {"type": "integer", "enum": [0, 1]},
        "points": ARRAY,
        "supports": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
        "note": {"type": "string"},
    },
    "required": ["deep", "points", "supports", "note"],
}


def _sample(keys, f, fields):
    lo = next((k for k in reversed(keys) if k["frame"] <= f), keys[0])
    hi = next((k for k in keys if k["frame"] >= f), keys[-1])
    t = 0 if hi["frame"] == lo["frame"] else (f - lo["frame"]) / (hi["frame"] - lo["frame"])
    return {
        field: (
            [a + (b - a) * t for a, b in zip(lo[field], hi[field])]
            if isinstance(lo[field], list)
            else lo[field] + (hi[field] - lo[field]) * t
        )
        for field in fields
    }


def _retime(plan, timeline, count):
    result = copy.deepcopy(plan)
    result["duration"] = timeline["duration"]
    # Reference selection was part of H3 submission. Reconstruction uses geometry and camera only.
    result["references"] = []
    result["opening_frame"]["reference_ids"] = []
    original = [s["start_frame"] for s in plan["shots"]] + [plan["duration"] * FPS]
    actual = [s["start_frame"] for s in timeline["shots"]] + [count]
    samples, proxy_frames = [], []
    for i, sh in enumerate(result["shots"]):
        a, b = actual[i : i + 2]
        c, d = original[i : i + 2]
        if d <= c or b <= a:
            raise ValueError("Empty shot.")
        sh["start_frame"] = a

        def mapped(f):
            return a + round((f - c) * max(0, b - a - 1) / max(1, d - c - 1))

        for keyset in [sh["camera"], *(t["keys"] for t in sh["tracks"])]:
            new = {mapped(k["frame"]): {**k, "frame": mapped(k["frame"])} for k in keyset}
            keyset[:] = [new[f] for f in sorted(new)]
        for f in sorted({a, (a + b - 1) // 2, b - 1}):
            samples.append((i, f))
            proxy_frames.append(c + round((f - a) * max(0, d - c - 1) / max(1, b - a - 1)))
    return result, samples, proxy_frames


def _sheet(video, proxy, samples, proxy_frames, home):
    fnums = [f for _, f in samples]
    actual = extract(video, fnums, home / "observed")
    guide = extract(proxy, sorted(set(proxy_frames)), home / "submitted")
    width, height, label = 208, 118, 14
    rows = math.ceil(len(samples) / 3)
    image = Image.new("RGB", (3 * width, rows * (2 * height + label)), "#151515")
    draw = ImageDraw.Draw(image)
    for j, ((_, f), pf) in enumerate(zip(samples, proxy_frames)):
        x, y = (j % 3) * width, (j // 3) * (2 * height + label)
        draw.text((x + 2, y), f"{j}: frame {f}", fill="white")
        for idx, path in enumerate([actual[f], guide[pf]]):
            with Image.open(path) as pic:
                pic.thumbnail((width, height), Image.Resampling.LANCZOS)
                image.paste(
                    pic,
                    (x + (width - pic.width) // 2, y + label + idx * height + (height - pic.height) // 2),
                )
    path = home / "rebuild-evidence.jpg"
    image.save(path, quality=89)
    return path


def _height_fraction(entity):
    return 0.72 if entity["kind"] == "person" else 0.5


def _xyz(entity, shot, f):
    pos = entity["position"]
    track = next((t for t in shot["tracks"] if t["entity_id"] == entity["id"]), None)
    if track:
        pos = _sample(track["keys"], f, ["position"])["position"]
    return [pos[0], pos[1] + entity["size"][1] * _height_fraction(entity), pos[2]]


def _mat_mul(a, b):
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def _is_glazing_part(part, framed):
    if part.get("shape") != "box" or not part.get("size"):
        return False
    pid = part["id"].lower()
    w, h, d = part["size"]
    thin = min(w, d) <= min(0.12, 0.13 * min(h, max(w, d)))
    if not thin or re.search(r"opaque|frosted|shutter|sash|jamb|frame|mullion|post|blind|curtain|board", pid):
        return False
    return bool(
        re.fullmatch(r"(?:.*[_ -])?(?:glass[_ -]?pane|window[_ -]?(?:glass|pane)|clear[_ -]?glass|glazing)(?:[_ -]?\d+)?", pid)
        or (framed and re.fullmatch(r"window(?:[_ -]?\d+)?", pid))
    )


def _is_netting_part(part, entity=None):
    if part.get("shape") != "box" or not part.get("size"):
        return False
    pid = str(part.get("id", "")).lower()
    if re.search(r"frame|hem|seam|rail|post|pole|bar|stile|diag|top|bot|deck|plank|board", pid):
        return False
    w, h, d = part["size"]
    if min(w, d) > 0.14 or max(w, d) < 0.45 or h < 0.45:
        return False
    if re.search(r"(?:^|_)(?:netting|safety_net|mesh_bay|lattice|net_panel|net_curtain)(?:_|\d|$)", pid):
        return True
    ent_id = str((entity or {}).get("id", "")).lower()
    ent_netting = (entity or {}).get("structure_type") == "scaffolding" or bool(
        re.search(r"(?:^|_)(?:net|nets|netting|safety_net|mesh|screen)(?:_|\d|$)", ent_id)
    )
    return bool(ent_netting and re.search(r"(?:^|_)(?:panel|curtain|veil|sheet|wrap|mesh|net|screen)(?:_|\d|$)", pid))


def _is_structural_prop_part(entity, part, framed):
    if _is_glazing_part(part, framed) or _is_netting_part(part, entity):
        return False
    if entity.get("structure_type") in ("building", "wall_barrier", "archway"):
        return True
    shape = part.get("shape")
    size = part.get("size")
    if not size or not (shape in ("box", "arch") or (isinstance(shape, dict) and "arch_span" in shape)):
        return False
    w, h, d = size
    if h < 1.2 or max(w, d) < 1.2:
        return False
    text = f"{entity.get('id', '')} {part.get('id', '')}"
    if re.search(r"canopy|awning|umbrella|curtain|cloth|tent|table|desk|bench|shelf|rack|bed|pallet|crate|cart|wagon|car|vehicle", text, re.I):
        return False
    return bool(re.search(r"wall|pier|facade|shopfront|partition|jamb|lintel|header|building|enclosure", text, re.I))


def _emit_oriented_box(boxes, eid, center, rot_m, size):
    if max(size) < 0.28:
        return
    # Yaw-only matrix has zero X/Z tilt coupling on Y axis.
    if (
        abs(rot_m[1][0]) < 1e-4
        and abs(rot_m[1][2]) < 1e-4
        and abs(rot_m[0][1]) < 1e-4
        and abs(rot_m[2][1]) < 1e-4
    ):
        yaw = math.atan2(rot_m[0][2], rot_m[0][0])
        boxes.append((eid, center, math.cos(yaw), math.sin(yaw), [n / 2 for n in size]))
    else:
        hx = sum(abs(rot_m[0][j]) * (size[j] / 2) for j in range(3))
        hy = sum(abs(rot_m[1][j]) * (size[j] / 2) for j in range(3))
        hz = sum(abs(rot_m[2][j]) * (size[j] / 2) for j in range(3))
        boxes.append((eid, center, 1.0, 0.0, [hx, hy, hz]))


def _blocking_boxes(entities, kinds=("architecture",), *, include_structural_props=False):
    """Opaque bounding boxes in world coordinates, supporting full 3D hierarchies and structural primitives."""
    boxes = []
    for e in entities:
        in_kinds = e["kind"] in kinds
        is_prop_candidate = include_structural_props and e["kind"] == "prop"
        if not in_kinds and not is_prop_candidate:
            continue
        parts = {p["id"]: p for p in e["parts"]}
        framed = any(re.search(r"jamb|mullion|window[_ -]?frame", pid, re.I) for pid in parts)
        poses = {None: (list(e["position"]), _basis((0.0, e["yaw"], 0.0)))}

        def locate(key):
            if key not in poses:
                p = parts[key]
                parent = locate(p["parent_id"])
                if parent is None:
                    poses[key] = None
                else:
                    base, rot_p = parent
                    offset = _rotate(rot_p, p["position"])
                    poses[key] = (
                        [base[0] + offset[0], base[1] + offset[1], base[2] + offset[2]],
                        _mat_mul(rot_p, _basis(p["rotation"])),
                    )
            return poses[key]

        for key, p in parts.items():
            size = p.get("size")
            if not size or max(size) < 0.28 or _is_glazing_part(p, framed) or _is_netting_part(p, e):
                continue
            if not in_kinds and not _is_structural_prop_part(e, p, framed):
                continue
            pose = locate(key)
            if pose is None:
                continue
            center, rot_m = pose
            shape = p["shape"]
            w, h, d = p["size"]
            if shape == "arch":
                # Decompose into left pier, right pier, and top crown spandrel so arch void stays open.
                for local_c, local_s in (
                    ((-0.41 * w, -0.225 * h, 0.0), (0.18 * w, 0.55 * h, d)),
                    ((0.41 * w, -0.225 * h, 0.0), (0.18 * w, 0.55 * h, d)),
                    ((0.0, 0.435 * h, 0.0), (w, 0.13 * h, d)),
                ):
                    off = _rotate(rot_m, local_c)
                    _emit_oriented_box(boxes, e.get("id"), [c + o for c, o in zip(center, off)], rot_m, local_s)
                continue
            if isinstance(shape, dict) and "arch_span" in shape:
                spec = shape["arch_span"]
                t = min(0.45, max(0.02, float(spec.get("thickness", 0.18))))
                if spec.get("axis") == "z":
                    sub_boxes = (
                        ((0.0, -0.325 * h, -(0.5 - t / 2) * d), (w, 0.35 * h, t * d)),
                        ((0.0, -0.325 * h, (0.5 - t / 2) * d), (w, 0.35 * h, t * d)),
                        ((0.0, (0.5 - t / 2) * h, 0.0), (w, t * h, d)),
                    )
                else:
                    sub_boxes = (
                        ((-(0.5 - t / 2) * w, -0.325 * h, 0.0), (t * w, 0.35 * h, d)),
                        (((0.5 - t / 2) * w, -0.325 * h, 0.0), (t * w, 0.35 * h, d)),
                        ((0.0, (0.5 - t / 2) * h, 0.0), (w, t * h, d)),
                    )
                for local_c, local_s in sub_boxes:
                    off = _rotate(rot_m, local_c)
                    _emit_oriented_box(boxes, e.get("id"), [c + o for c, o in zip(center, off)], rot_m, local_s)
                continue
            _emit_oriented_box(boxes, e.get("id"), center, rot_m, p["size"])
    return boxes


def _blocked(start, end, boxes, ignore=""):
    for entity_id, (x, y, z), cs, sn, half in boxes:
        if entity_id == ignore:
            continue
        sx, sy, sz = start[0] - x, start[1] - y, start[2] - z
        dx, dy, dz = end[0] - start[0], end[1] - start[1], end[2] - start[2]
        lo, hi = 0.015, 0.975
        for a, b, h in zip(
            (cs * sx - sn * sz, sy, sn * sx + cs * sz), (cs * dx - sn * dz, dy, sn * dx + cs * dz), half
        ):
            if abs(b) < 1e-6:
                if abs(a) > h:
                    break
            else:
                p, q = (-h - a) / b, (h - a) / b
                lo, hi = max(lo, min(p, q)), min(hi, max(p, q))
                if lo >= hi:
                    break
        else:
            return True
    return False


def _camera_candidate(old, matches, degrees, distance_factor):
    eye, target, fov = old["position"], old["target"], old["fov"]
    radius = math.hypot(eye[0] - target[0], eye[2] - target[2]) * distance_factor
    origin = math.atan2(target[0] - eye[0], target[2] - eye[2])
    a = origin + math.radians(degrees)
    point = [target[0] - radius * math.sin(a), eye[1], target[2] - radius * math.cos(a)]
    scale = math.tan(math.radians(fov) / 2)
    rays = []
    widths = []
    for (x, y, z), u, v, width, observed_width in matches:
        dx, dy, dz = x - point[0], y - point[1], z - point[2]
        depth = max(0.04, math.hypot(dx, dz))
        rays.append(
            (
                math.atan2(dx, dz) + math.atan((2 * u - 1) * scale * 16 / 9),
                math.atan2(dy, depth) - math.atan((1 - 2 * v) * scale),
            )
        )
        if observed_width:
            estimate = width / (2 * depth * scale * 16 / 9)
            widths.append(min(1, math.log(max(0.01, estimate) / observed_width) ** 2))
    yaw = math.atan2(sum(math.sin(r[0]) for r in rays), sum(math.cos(r[0]) for r in rays))
    tilt = sum(r[1] for r in rays) / len(rays)
    angular_error = lambda d: math.atan2(math.sin(d), math.cos(d))
    spread = sum(angular_error(yaw - r[0]) ** 2 + (tilt - r[1]) ** 2 for r in rays) / len(rays)
    loss = spread + 0.08 * sum(widths) / max(1, len(widths)) + 0.0006 * math.radians(degrees) ** 2
    loss += 0.0008 * angular_error(yaw - a) ** 2 + 0.004 * math.log(distance_factor) ** 2
    aim = [
        point[0] + radius * math.sin(yaw),
        point[1] + radius * math.tan(tilt),
        point[2] + radius * math.cos(yaw),
    ]
    return loss, {
        "position": [round(x, 4) for x in point],
        "target": [round(x, 4) for x in aim],
        "fov": fov,
    }


def _plane_point(u, v, camera, height):
    eye = camera["position"]
    F = [q - e for q, e in zip(camera["target"], eye)]
    norm = math.sqrt(sum(n * n for n in F))
    F = [c / norm for c in F]
    flat = math.hypot(F[0], F[2])
    if flat < 0.01:
        return None
    R = [-F[2] / flat, 0, F[0] / flat]
    U = [-R[2] * F[1], flat, R[0] * F[1]]
    t = math.tan(math.radians(camera["fov"]) / 2)
    ray = [f + (2 * u - 1) * t * 16 / 9 * r + (1 - 2 * v) * t * up for f, r, up in zip(F, R, U)]
    lam = (height - eye[1]) / ray[1] if abs(ray[1]) > 0.035 else -1
    if lam <= 0 or lam > 50:
        return None
    return [eye[0] + ray[0] * lam, height, eye[2] + ray[2] * lam]


def _resting_position(u, v, camera, obj, support, before):
    x0, y0, z0 = support["position"]
    top = y0 + support["size"][1]
    point = _plane_point(u, v, camera, top + obj["size"][1] / 2)
    x, z = (point[0], point[2]) if point else (before[0], before[2])
    cs, sn = math.cos(support["yaw"]), math.sin(support["yaw"])
    dx, dz = x - x0, z - z0
    local = [cs * dx - sn * dz, sn * dx + cs * dz]
    half = [(support["size"][k] - max(obj["size"][0], obj["size"][2])) / 2 for k in (0, 2)]
    if min(half) < 0:
        return None
    x, z = (max(-h, min(h, n)) for n, h in zip(local, half))
    return [round(x0 + cs * x + sn * z, 4), round(top, 4), round(z0 - sn * x + cs * z, 4)]


def fit(guide, timeline, count, video, proxy, world, agent, home, *, appearance=None):
    plan, samples, prior = _retime(guide, timeline, count)
    entities = world["entities"]
    index = {e["id"]: i for i, e in enumerate(entities)}
    image = _sheet(video, proxy, samples, prior, home)
    # Slot order is the submitted track order within each shot.
    slots = [[index[t["entity_id"]] for t in sh["tracks"]] for sh in plan["shots"]]
    if any(not shot_slots for shot_slots in slots):
        return None, {"deep": 1, "note": "No registered mobile landmarks for a shot."}
    scenes = {sh["scene_id"] for sh in plan["shots"]}
    passages = {c.get("anchor_entity_id") for c in world.get("connections", [])
                if c["from_scene"] in scenes or c["to_scene"] in scenes}
    fixed = [
        e["id"]
        for e in entities
        if e["kind"] != "person" and e["scene_id"] in scenes and e["size"][1] > 0.12
    ]
    landmarks = {
        i: e["id"]
        for i, e in enumerate(entities)
        if e["id"] in passages
        or (e["kind"] == "architecture" and e["scene_id"] in scenes and max(e["size"]) < 3.7)
    }
    eligible = set(landmarks).union(*slots)
    data = {
        "entity_fields": ["id", "label", "guide_color", "height_fraction", "model_width_m"],
        "entities": {
            i: [
                e["id"],
                resolve_prompt_name(e, appearance),
                resolve_identity_color(e, appearance) or "",
                _height_fraction(e),
                e["size"][0],
            ]
            for i, e in enumerate(entities) if i in eligible
        },
        "shots": [
            {
                "scene": plan["shots"][i]["scene_id"],
                "slots": ids,
                "tiles": [j for j, (k, _) in enumerate(samples) if k == i],
            }
            for i, ids in enumerate(slots)
        ],
        "landmarks": list(landmarks),
        "available_supports": fixed,
    }
    instructions = Path(__file__).with_name("instructions") / "rebuild-fit.md"
    prompt = instructions.read_text(encoding="utf-8") + "\n" + json.dumps(data, separators=(",", ":"))
    answer = agent._request("rebuild-fit", prompt, SCHEMA, [image], agent.detail)
    if answer["deep"]:
        return None, answer
    points = {k: {} for k in range(len(samples))}
    for row in answer["points"]:
        if len(row) != 5:
            return None, answer
        tile, obj, u, v, w = row
        if type(tile) is not int or tile not in points or type(obj) is not int:
            return None, answer
        i, f = samples[tile]
        if obj not in slots[i] and obj not in landmarks:
            return None, answer
        if not (0 <= u <= 100 and 0 <= v <= 100 and 0 <= w <= 100):
            return None, answer
        e = entities[obj]
        points[tile][obj] = (_xyz(e, plan["shots"][i], f), u / 100, v / 100, e["size"][0], w / 100)
    if any(not (set(marks) & set(slots[samples[tile][0]])) for tile, marks in points.items()):
        return None, answer
    static_positions = {tuple(_xyz(entities[i], {"tracks": []}, 0)): entities[i]["id"] for i in landmarks}
    blockers = _blocking_boxes(entities)
    for shot_idx, shot in enumerate(plan["shots"]):
        frames = [
            (
                frame,
                _sample(shot["camera"], frame, ["position", "target", "fov"]),
                list(points[tile].values()),
            )
            for tile, (i, frame) in enumerate(samples)
            if i == shot_idx
        ]
        # Keep a coherent direction without forcing the opening threshold view
        # and the final reverse angle to share one angular offset.
        poses = [(a, r) for a in range(-180, 180, 12) for r in (0.7, 0.85, 1, 1.2, 1.45, 1.8, 2.15)]
        previous = {}
        for frame, old, matches in frames:
            paths = {}
            for angle, distance in poses:
                loss, pose = _camera_candidate(old, matches, angle, distance)
                blocked = sum(
                    _blocked(pose["position"], m[0], blockers, static_positions.get(tuple(m[0]), ""))
                    for m in matches
                )
                loss += 2 * blocked / len(matches)
                if previous:
                    options = []
                    for (a, r), (acc, _) in previous.items():
                        turn = abs((a - angle + 180) % 360 - 180)
                        if turn <= 72 and abs(r - distance) <= 0.46:
                            penalty = 0.020 * math.radians(turn) ** 2 + 0.025 * math.log(r / distance) ** 2
                            options.append((acc + penalty, (a, r)))
                    cost, prior = min(options)
                    keys = previous[prior][1]
                else:
                    cost, keys = 0, []
                paths[(angle, distance)] = (cost + loss, [*keys, {"frame": frame, **pose}])
            previous = paths
        shot["camera"] = min(previous.values(), key=lambda x: x[0])[1]
    for tile, (i, frame) in enumerate(samples):
        shot = plan["shots"][i]
        camera = next(k for k in shot["camera"] if k["frame"] == frame)
        for obj_id in slots[i]:
            mark = points[tile].get(obj_id)
            if not mark:
                continue
            obj = entities[obj_id]
            track = next(t for t in shot["tracks"] if t["entity_id"] == obj["id"])
            before = _sample(track["keys"], frame, ["position", "yaw"])
            center = mark[0]
            observation = _plane_point(mark[1], mark[2], camera, center[1])
            if observation is None:
                continue
            dx, dz = observation[0] - center[0], observation[2] - center[2]
            # Monocular depth is ambiguous close to the horizon. Keep the prior
            # height/contact and regularize image-supported horizontal corrections.
            bound = min(0.3, max(0.08, obj["size"][0] * 0.45))
            gain = min(0.55, bound / max(0.001, math.hypot(dx, dz)))
            pos = before["position"]
            key = {
                "frame": frame,
                "position": [round(pos[0] + gain * dx, 4), pos[1], round(pos[2] + gain * dz, 4)],
                "yaw": before["yaw"],
            }
            by_frame = {k["frame"]: k for k in track["keys"]}
            by_frame[frame] = key
            track["keys"] = [by_frame[k] for k in sorted(by_frame)]
    # Unproject observed resting props onto their support; constrain the entire prop
    # footprint to the known surface, preserving the established editable world.
    last = plan["shots"][-1]
    for pair in answer["supports"]:
        if len(pair) != 2 or any(k not in index for k in pair):
            return None, answer
        obj, support = (entities[index[k]] for k in pair)
        track = next((t for t in last["tracks"] if t["entity_id"] == obj["id"]), None)
        mark = points[len(samples) - 1].get(index[obj["id"]])
        if (
            not track
            or not mark
            or obj["kind"] != "prop"
            or support["scene_id"] != last["scene_id"]
            or support["kind"] == "person"
            or obj["id"] == support["id"]
        ):
            return None, answer
        camera = last["camera"][-1]
        position = _resting_position(mark[1], mark[2], camera, obj, support, track["keys"][-1]["position"])
        if position is None:
            return None, answer
        end = track["keys"][-1]
        final = {**end, "frame": count - 1, "position": position}
        if end["frame"] == count - 1:
            track["keys"][-1] = final
        else:
            track["keys"].append(final)
    return plan, answer
