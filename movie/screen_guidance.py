"""Measure visible identity-color regions in the actual encoded white guide."""

import math
import re

from PIL import Image, ImageChops, ImageFilter

from .appearance_db import resolve_identity_color
from .media import FPS, ffmpeg
from .subject_geometry import _basis, _rotate


def _mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

WIDTH, HEIGHT = 256, 144
COLUMNS = ["frame", "id", "cx", "cy", "w", "h"]


def _hue_distance(a, b):
    return min(abs(a - b), 256 - abs(a - b))


def _palette(staging, shots, *, appearance=None):
    # A tagged prop stays tinted throughout a clip, and all people are tinted.
    # Include potential distractors even when the particular shot does not track them.
    tinted_props = {t["entity_id"] for shot in shots for t in shot.get("tracks", ())}
    tinted_props.update(i for shot in shots for i in shot.get("identity_ids", ()))
    candidates = {}
    for e in staging["entities"]:
        if e["kind"] != "person" and not (e["kind"] == "prop" and e["id"] in tinted_props):
            continue
        color = resolve_identity_color(e, appearance) or ""
        if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            continue
        h, s, v = Image.new("RGB", (1, 1), color).convert("HSV").getpixel((0, 0))
        if s >= 92 and v >= 50:
            candidates[e["id"]] = (h, s)
    return {
        key: hsv
        for key, hsv in candidates.items()
        if all(
            other == key or _hue_distance(hsv[0], value[0]) > 14 for other, value in candidates.items()
        )
    }


def _components(mask):
    # At this scale the 8-connected components join thin fragmented edges from
    # video compression. Original-resolution pixels determine the final extent.
    w, h = WIDTH // 4, HEIGHT // 4
    density = mask.resize((w, h), Image.Resampling.BOX).tobytes()
    pending = {i for i, weight in enumerate(density) if weight >= 31}
    regions = []
    while pending:
        stack = [pending.pop()]
        x0, y0, x1, y1, score = w, h, 0, 0, 0
        while stack:
            i = stack.pop()
            y, x = divmod(i, w)
            x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x), max(y1, y)
            score += density[i]
            for yy in range(max(0, y - 1), min(h, y + 2)):
                for xx in range(max(0, x - 1), min(w, x + 2)):
                    n = yy * w + xx
                    if n in pending:
                        pending.remove(n)
                        stack.append(n)
        regions.append((score, (4 * x0, 4 * y0, 4 * (x1 + 1), 4 * (y1 + 1))))
    return sorted(regions, reverse=True)


def _bounds(mask):
    regions = _components(mask)
    if not regions:
        return None
    weight, (x0, y0, x1, y1) = regions[0]
    # Retain nearby disconnected pieces. Omit two distant, similarly sized
    # regions when color alone cannot determine which belongs to this identity.
    gap = max(6, int(0.12 * max(x1 - x0, y1 - y0)))
    for score, (l, t, r, b) in regions[1:]:
        if max(l - x1, x0 - r, t - y1, y0 - b) <= gap:
            x0, y0, x1, y1 = min(l, x0), min(t, y0), max(r, x1), max(b, y1)
        elif score >= 0.42 * weight:
            return None
    crop = mask.crop((x0, y0, x1, y1))
    data = crop.tobytes()
    area = data.count(255)
    if area < 18 or area > 0.94 * WIDTH * HEIGHT or area < 0.06 * crop.width * crop.height:
        return None

    def trimmed(counts):
        tail = int(0.006 * area)
        low, high = 0, len(counts) - 1
        left, right = counts[low], counts[high]
        while left <= tail:
            low += 1
            left += counts[low]
        while right <= tail:
            high -= 1
            right += counts[high]
        return low, high + 1

    left, right = trimmed([data[x :: crop.width].count(255) for x in range(crop.width)])
    top, bottom = trimmed(
        [data[y : y + crop.width].count(255) for y in range(0, len(data), crop.width)]
    )
    return [
        round(50 * (2 * x0 + left + right) / WIDTH),
        round(50 * (2 * y0 + top + bottom) / HEIGHT),
        max(1, round(100 * (right - left) / WIDTH)),
        max(1, round(100 * (bottom - top) / HEIGHT)),
    ]


def _frame_rows(image, names, palette):
    hue, saturation, value = image.convert("HSV").split()
    bright = value.point([255 if v >= 34 else 0 for v in range(256)])
    rows = []
    for name in names:
        h, s = palette[name]
        specific = hue.point([255 if _hue_distance(i, h) <= 7 else 0 for i in range(256)])
        vivid = saturation.point([255 if i >= max(57, 0.35 * s) else 0 for i in range(256)])
        mask = ImageChops.darker(ImageChops.darker(specific, vivid), bright).filter(
            ImageFilter.MedianFilter(3)
        )
        extent = _bounds(mask)
        if extent:
            rows.append([name, *extent])
    return rows


_BOX_CORNERS = (
    (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5),
    (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (-0.5, 0.5, 0.5), (0.5, 0.5, 0.5),
)
_BOX_EDGES = (
    (0, 1), (2, 3), (4, 5), (6, 7),
    (0, 2), (1, 3), (4, 6), (5, 7),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
_EXCLUDED_STRUCT_TYPES = frozenset({
    "terrain", "courtyard_terrain", "canal_bank", "hillside", "road_terrain", "room_enclosure",
})


def _enclosure_ids(staging):
    ids = set()
    for sc in staging.get("scenes") or ():
        enc = sc.get("enclosure")
        if not isinstance(enc, dict):
            continue
        for key in ("floor", "ceiling"):
            for ref in enc.get(key) or ():
                if isinstance(ref, dict) and ref.get("entity_id"):
                    ids.add(ref["entity_id"])
        for wall in enc.get("walls") or ():
            for ref in wall or ():
                if isinstance(ref, dict) and ref.get("entity_id"):
                    ids.add(ref["entity_id"])
    return ids


def _visible_scene_ids(staging, shot):
    if shot.get("visible_scene_ids"):
        return set(shot["visible_scene_ids"])
    sid = shot.get("scene_id")
    scenes = staging.get("scenes") or ()
    connections = staging.get("connections")
    if scenes and connections is not None and sid:
        from .geometry import _passage_components

        comps = _passage_components([s["id"] for s in scenes], connections)
        return set(comps.get(sid, (sid,)))
    return {sid} if sid is not None else set()


def _interpolate_camera(keys, frame):
    if frame <= keys[0]["frame"]:
        return keys[0]
    if frame >= keys[-1]["frame"]:
        return keys[-1]
    for a, b in zip(keys, keys[1:]):
        if frame <= b["frame"]:
            span = b["frame"] - a["frame"]
            w = (frame - a["frame"]) / span if span > 0 else 0.0
            return {
                "frame": frame,
                "position": [u + w * (v - u) for u, v in zip(a["position"], b["position"])],
                "target": [u + w * (v - u) for u, v in zip(a["target"], b["target"])],
                "fov": a["fov"] + w * (b["fov"] - a["fov"]),
            }
    return keys[-1]


def _structural_landmarks(staging, shot, visible_scenes, enclosure_ids):
    explicit = set(shot.get("landmarks") or ()) | set(shot.get("identity_ids") or ())
    out = []
    for ent in staging.get("entities") or ():
        eid = ent.get("id")
        if not eid or eid in enclosure_ids or eid.endswith("_shell"):
            continue
        if visible_scenes and ent.get("scene_id") not in visible_scenes:
            continue
        stype = (ent.get("structure_type") or "").lower()
        if stype in _EXCLUDED_STRUCT_TYPES:
            continue
        size = ent.get("size") or (0.0, 0.0, 0.0)
        if max(size) < 0.25 and eid not in explicit:
            continue
        parts = ent.get("parts") or ()
        if parts and all(
            p.get("id", "").startswith(("terrain_", "wall_", "floor", "ceiling"))
            for p in parts
        ):
            continue
        out.append(ent)
    return out


def _project_entity_bounds(entity, camera, aspect=WIDTH / HEIGHT):
    pos = entity.get("position") or (0.0, 0.0, 0.0)
    yaw = float(entity.get("yaw", 0.0))
    eye = camera.get("position")
    target = camera.get("target")
    fov = float(camera.get("fov", 45.0))
    if not eye or not target or not (0.0 < fov < 180.0):
        return None
    from .opening_camera import _angles, _axes

    cam_yaw, cam_pitch = _angles(camera)
    axes = _axes(cam_yaw, cam_pitch)
    tan_half = math.tan(math.radians(fov) / 2.0)
    if tan_half <= 1e-6:
        return None

    parts = entity.get("parts") or ()
    boxes = []
    if parts:
        by_id = {p["id"]: p for p in parts if "id" in p}
        poses = {None: (list(pos), _basis((0.0, yaw, 0.0)))}
        active = set()

        def locate(pid):
            if pid in poses:
                return poses[pid]
            if pid in active:
                poses[pid] = None
                return None
            p = by_id.get(pid)
            if p is None:
                poses[pid] = None
                return None
            active.add(pid)
            try:
                par = locate(p.get("parent_id"))
                if par is None:
                    poses[pid] = None
                else:
                    base, rot_p = par
                    off = _rotate(rot_p, p.get("position") or (0.0, 0.0, 0.0))
                    poses[pid] = (
                        [base[0] + off[0], base[1] + off[1], base[2] + off[2]],
                        _mat_mul(rot_p, _basis(p.get("rotation") or (0.0, 0.0, 0.0))),
                    )
            finally:
                active.discard(pid)
            return poses[pid]

        for p in parts:
            pose = locate(p.get("id"))
            if pose is not None and p.get("size"):
                boxes.append((pose[0], pose[1], p["size"]))
    else:
        sz = entity.get("size") or (0.0, 0.0, 0.0)
        if max(sz) > 0:
            boxes.append(([pos[0], pos[1] + sz[1] / 2.0, pos[2]], _basis((0.0, yaw, 0.0)), sz))

    if not boxes:
        return None

    near_plane = 0.05
    xs = []
    ys = []
    for center, rot_m, sz in boxes:
        w, h, d = (float(v) for v in sz)
        view_corners = []
        for cx_u, cy_u, cz_u in _BOX_CORNERS:
            off = _rotate(rot_m, (cx_u * w, cy_u * h, cz_u * d))
            dx = center[0] + off[0] - eye[0]
            dy = center[1] + off[1] - eye[1]
            dz = center[2] + off[2] - eye[2]
            vx = axes[0][0] * dx + axes[0][1] * dy + axes[0][2] * dz
            vy = axes[1][0] * dx + axes[1][1] * dy + axes[1][2] * dz
            vz = axes[2][0] * dx + axes[2][1] * dy + axes[2][2] * dz
            view_corners.append((vx, vy, vz))
        for i, j in _BOX_EDGES:
            a, b = view_corners[i], view_corners[j]
            if a[2] < near_plane and b[2] < near_plane:
                continue
            pts = []
            if a[2] >= near_plane and b[2] >= near_plane:
                pts.extend((a, b))
            else:
                if a[2] < near_plane:
                    a, b = b, a
                t = (near_plane - a[2]) / (b[2] - a[2])
                clipped = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), near_plane)
                pts.extend((a, clipped))
            for vx, vy, vz in pts:
                sx = 50.0 + (vx / vz) * (50.0 / aspect) / tan_half
                sy = 50.0 - (vy / vz) * 50.0 / tan_half
                xs.append(sx)
                ys.append(sy)

    if not xs:
        return None
    raw_l, raw_r = min(xs), max(xs)
    raw_t, raw_b = min(ys), max(ys)
    if raw_r <= 0.0 or raw_l >= 100.0 or raw_b <= 0.0 or raw_t >= 100.0:
        return None
    left = max(0.0, min(100.0, raw_l))
    right = max(0.0, min(100.0, raw_r))
    top = max(0.0, min(100.0, raw_t))
    bottom = max(0.0, min(100.0, raw_b))
    w_pct = right - left
    h_pct = bottom - top
    if w_pct < 2.0 or h_pct < 2.0 or (w_pct >= 90.0 and h_pct >= 90.0):
        return None
    return [
        round((left + right) / 2.0),
        round((top + bottom) / 2.0),
        max(1, round(w_pct)),
        max(1, round(h_pct)),
    ]


def _structural_frame_rows(frame, shot, landmarks):
    cam = _interpolate_camera(shot["camera"], frame)
    explicit = set(shot.get("landmarks") or ()) | set(shot.get("identity_ids") or ())
    ranked = []
    for ent in landmarks:
        box = _project_entity_bounds(ent, cam)
        if not box:
            continue
        cx, cy, w, h = box
        area = w * h
        center_dist = abs(cx - 50.0) + abs(cy - 50.0)
        prio = 0 if ent["id"] in explicit else (1 if ent.get("kind") == "architecture" else 2)
        score = center_dist * 0.5 - min(area, 2500.0) * 0.02
        ranked.append((prio, score, ent["id"], [frame, ent["id"], cx, cy, w, h]))
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in ranked[:4]]


def screen_guidance(proxy_path, plan, staging, *, max_rows=24, appearance=None):
    """Return percent bounds of measured visible color, never an inferred full body.

    Frames are zero-based across this clip. cx/cy are the center of the robust
    visible-color box, and w/h are its width and height. No observation means
    that identity should receive no numeric instruction at that frame.
    """
    output = {"units": "percent", "origin": "top-left", "columns": list(COLUMNS), "rows": []}
    shots = plan["shots"]
    count = plan.get("frame_count", round(plan["duration"] * FPS))
    if not shots or max_rows <= 0:
        return output
    palette = _palette(staging, shots, appearance=appearance)
    enclosure_ids = _enclosure_ids(staging)
    selections = {}
    structural_selections = {}
    locations = {e["id"]: e.get("scene_id") for e in staging["entities"]}
    for i, shot in enumerate(shots):
        start = shot["start_frame"]
        end = shots[i + 1]["start_frame"] if i + 1 < len(shots) else count
        if not 0 <= start < end <= count:
            raise ValueError("Invalid shot bounds for screen-space measurement.")
        track_order = [t["entity_id"] for t in shot.get("tracks", ())]
        tracked = set(track_order)
        ordered = [*shot.get("identity_ids", ()), *track_order]
        scene = shot.get("scene_id")
        names = (
            list(
                dict.fromkeys(
                    n
                    for n in ordered
                    if n in palette and (n in tracked or (scene is not None and locations.get(n) == scene))
                )
            )
            if palette
            else []
        )
        if "connections" in staging and scene is not None:
            # The renderer holds the last tracked pose across cuts in a connected world.
            locations.update((eid, scene) for eid in tracked)
        sampled_frames = sorted({start, (start + end) // 2, end - 1})
        if names:
            for f in sampled_frames:
                selections[f] = names
        elif shot.get("camera"):
            visible = _visible_scene_ids(staging, shot)
            landmarks = _structural_landmarks(staging, shot, visible, enclosure_ids)
            if landmarks:
                for f in sampled_frames:
                    structural_selections[f] = (shot, landmarks)
    if not selections and not structural_selections:
        return output
    tinted_by_frame = {}
    if selections:
        frames = sorted(selections)
        terms = [f"eq(n,{f})" for f in frames]
        while len(terms) > 1:
            terms = [
                f"({terms[i]}+{terms[i + 1]})" if i + 1 < len(terms) else terms[i]
                for i in range(0, len(terms), 2)
            ]
        rgb = ffmpeg(
            "-v",
            "error",
            "-xerror",
            "-i",
            proxy_path,
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"select='{terms[0]}',scale={WIDTH}:{HEIGHT}",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        )
        frame_size = WIDTH * HEIGHT * 3
        if len(rgb) != len(frames) * frame_size:
            # This optional measurement must never label a missing frame. Proxy
            # admission and frame-count validation belong to the render quality gate.
            return output
        for i, f in enumerate(frames):
            image = Image.frombytes("RGB", (WIDTH, HEIGHT), rgb[i * frame_size : (i + 1) * frame_size])
            tinted_by_frame[f] = [[f, *row] for row in _frame_rows(image, selections[f], palette)]
    rows = []
    for f in sorted(set(tinted_by_frame) | set(structural_selections)):
        if f in tinted_by_frame:
            rows.extend(tinted_by_frame[f])
        elif f in structural_selections:
            shot, landmarks = structural_selections[f]
            rows.extend(_structural_frame_rows(f, shot, landmarks))
    if len(rows) > max_rows:
        rows = (
            [rows[round(i * (len(rows) - 1) / (max_rows - 1))] for i in range(max_rows)]
            if max_rows > 1
            else rows[:1]
        )
    output["rows"] = rows
    return output
