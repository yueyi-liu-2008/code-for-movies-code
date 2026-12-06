"""Compile symbolic camera directions and rigid subject attachments on the established set."""

import json
import math
import re
from pathlib import Path

from . import camera_moves, vehicle_camera
from .media import FPS
from .pipeline import InvalidModelData
from .rebuild_delta import _blocked, _blocking_boxes

NUM = {"type": "number"}
STR = {"type": "string"}


def array(item):
    return {"type": "array", "items": item}


def record(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


ROW = array({"anyOf": [NUM, STR]})


def _schema(entities):
    trackable = [entity["id"] for entity in entities if entity["kind"] in ("person", "prop")]
    subject = {"type": "string", "enum": trackable} if trackable else {"type": "string"}
    tracks = array(record({"id": subject, "k": array(ROW)}))
    if not trackable:
        tracks["maxItems"] = 0
    return record({"shots": array(record({"c": array(ROW), "m": tracks})), "opening": STR})


SIDE = {
    side: math.radians(angle)
    for side, angle in (
        ("N", 180),
        ("NE", 135),
        ("E", 90),
        ("SE", 45),
        ("S", 0),
        ("SW", -45),
        ("W", -90),
        ("NW", -135),
    )
}


def _require(ok, why):
    if not ok:
        raise InvalidModelData(why)


def _numbers(row, n):
    _require(
        len(row) == n and all(type(x) in (int, float) and math.isfinite(x) for x in row),
        f"Expected {n} finite numeric coordinates/angles.",
    )
    return row


def _index(value, entities):
    if isinstance(value, str):
        names = [e["id"] for e in entities]
        if value in names:
            return names.index(value)
        if value.isdecimal():
            value = int(value)
    _require(type(value) is int and 0 <= value < len(entities), f"Unknown set index {value!r}.")
    return value


def _time_rows(rows, duration):
    previous = -1
    for row in rows:
        _require(
            len(row) >= 2 and type(row[0]) is int and previous < row[0] < duration,
            f"Use increasing shot-local frames from 0 to {duration - 1}.",
        )
        previous = row[0]


def _sample(keys, frame):
    if frame <= keys[0]["frame"]:
        return keys[0]["position"], keys[0]["yaw"]
    for a, b in zip(keys, keys[1:]):
        if frame <= b["frame"]:
            t = (frame - a["frame"]) / (b["frame"] - a["frame"])
            p = [x + t * (y - x) for x, y in zip(a["position"], b["position"])]
            d = b["yaw"] - a["yaw"]
            return p, a["yaw"] + t * math.atan2(math.sin(d), math.cos(d))
    return keys[-1]["position"], keys[-1]["yaw"]


def _rotate_offset(base, offset, yaw):
    dx, dy, dz = offset
    cs, sn = math.cos(yaw), math.sin(yaw)
    return [base[0] + cs * dx + sn * dz, base[1] + dy, base[2] - sn * dx + cs * dz]


def _tracks(original, draft, entities, poses, start, duration):
    specs = {}
    for item in draft:
        i = _index(item["id"], entities)
        entity = entities[i]
        _require(
            entity["kind"] in ("person", "prop"),
            f"Fixed {entity['kind']} {entity['id']!r} cannot move. Use it as a support/camera anchor only.",
        )
        if i in specs:
            old = specs[i]
            if old == item or not item["k"]:
                continue
            _require(
                not old["k"],
                f"Duplicate moving tracks for {entity['id']!r}; combine its keys into one track.",
            )
        specs[i] = item
    named = {e["id"]: i for i, e in enumerate(entities)}
    for name in original.get("identity_ids", []):
        _require(name in named, f"Visible subject {name!r} has no geometry.")
        i = named[name]
        specs.setdefault(i, {"a": "", "k": []})
    keys_by_id = {}
    active = set()

    def compile_one(i):
        if i in keys_by_id:
            return keys_by_id[i]
        _require(i not in active, "Cyclic motion attachments.")
        active.add(i)
        base, yaw, prior_scene = poses[i]
        rows = specs[i]["k"]
        _time_rows(rows, duration)
        if prior_scene != original["scene_id"]:
            _require(
                rows and rows[0][0] == 0,
                f"Place {entities[i]['id']} explicitly at the cut into its new scene.",
            )
        keys = []

        def put(t, pos, angle):
            keys.append({"frame": start + t, "position": list(pos), "yaw": angle})

        if not rows or rows[0][0] > 0:
            put(0, base, yaw)
        for j, row in enumerate(rows):
            t, mode = row[:2]
            if mode == "xyz":
                vals = _numbers(row[2:], 4)
                put(t, vals[:3], vals[3])
                yaw = vals[3]
                continue
            _require(mode in ("at", "carry", "on") and len(row) >= 3, "Unknown motion instruction.")
            anchor = _index(row[2], entities)
            _require(i != anchor, "Choose a different motion anchor, or use xyz.")
            trajectory = compile_one(anchor) if anchor in specs else []

            def anchor_at(when):
                return _sample(trajectory, start + when) if trajectory else poses[anchor][:2]

            pos, facing = anchor_at(t)
            extra = row[3:]
            if mode == "at":
                dx, dy, dz, yaw = _numbers(extra, 4)
                put(t, [pos[0] + dx, pos[1] + dy, pos[2] + dz], yaw)
            elif mode == "on":
                dx, dz = _numbers(extra, 2) if extra else (0, 0)
                put(t, _rotate_offset(pos, [dx, entities[anchor]["size"][1], dz], facing), yaw)
            else:
                offset = _numbers(extra, 3) if extra else (0, entities[anchor]["size"][1] * 0.62, 0.22)
                following = rows[j + 1] if j + 1 < len(rows) else None
                until = following[0] - 1 if following else duration - 1
                next_offset = None
                if (
                    following
                    and following[1] == "carry"
                    and len(following) >= 3
                    and _index(following[2], entities) == anchor
                ):
                    next_offset = (
                        _numbers(following[3:], 3)
                        if following[3:]
                        else (0, entities[anchor]["size"][1] * 0.62, 0.22)
                    )
                elif following:
                    until = max(
                        t, until - 6
                    )  # Ease a held object onto its support rather than teleporting.
                times = {t, until} | {
                    k["frame"] - start for k in trajectory if t < k["frame"] - start < until
                }
                for when in sorted(times):
                    pos, yaw = anchor_at(when)
                    local = offset
                    if next_offset:
                        weight = (when - t) / (following[0] - t)
                        local = [a + (b - a) * weight for a, b in zip(offset, next_offset)]
                    put(when, _rotate_offset(pos, local, yaw), yaw)
        active.remove(i)
        keys_by_id[i] = keys
        return keys

    return [
        {"entity_id": entities[i]["id"], "action": spec.get("a", ""), "keys": compile_one(i)}
        for i, spec in specs.items()
    ]


def _clear_view(eye, target, boxes, ignore=""):
    # A center ray alone permits a wall or doorjamb to fill most of the picture.
    if _blocked(eye, eye, boxes, ignore):
        return False
    direction = [b - a for a, b in zip(eye, target)]
    length = math.hypot(direction[0], direction[2])
    if length < 0.03 or _blocked(eye, target, boxes, ignore):
        return False
    right = [direction[2] / length, 0, -direction[0] / length]
    for sx in (-0.06, 0.06):
        pt = [eye[0] + right[0] * sx, eye[1], eye[2] + right[2] * sx]
        if _blocked(eye, pt, boxes, ignore):
            return False
    for sy in (-0.06, 0.06):
        pt = [eye[0], eye[1] + sy, eye[2]]
        if _blocked(eye, pt, boxes, ignore):
            return False
    near = min(0.85, length * 0.55)
    midpoint = [eye[i] + direction[i] * near / length for i in range(3)]
    for side, height in ((-1, 0), (1, 0), (-1, 0.45), (1, 0.45), (0, -0.55)):
        point = [midpoint[i] + right[i] * side * near * 0.57 for i in range(3)]
        point[1] += height * near
        if _blocked(eye, point, boxes, ignore):
            return False
    return True


def _doorway_eye(anchor, path, distance, boxes, ignore, room_center, groups=()):
    # Evaluate the entire walk in advance so a pan never moves the camera through its actor.
    angle = math.atan2(room_center[0] - anchor[0], room_center[2] - anchor[2])
    cs, sn = math.cos(angle), math.sin(angle)
    choices = []
    for inset in (0.45, 0.9, 1.4, 1.9):
        for lateral in (0, -0.65, 0.65, -1.3, 1.3, -1.8, 1.8):
            eye = [
                anchor[0] + sn * inset + cs * lateral,
                anchor[1] + 1.55,
                anchor[2] + cs * inset - sn * lateral,
            ]
            gaps = [math.dist(eye, target) for target in path]
            clearance = min(gaps)
            if clearance < 0.45 or not _clear_view(eye, path[0], boxes, ignore):
                continue
            misses = sum(not _clear_view(eye, target, boxes, ignore) for target in path[1:])
            error = sum(abs(math.log(gap / distance)) for gap in gaps) / len(gaps)
            # A two-shot's midpoint can be well framed while the nearer face falls outside the image.
            group_error = 0.0
            for faces in groups:
                rays = [[p[k] - eye[k] for k in range(3)] for p in faces]
                lengths = [math.hypot(*ray) for ray in rays]
                if min(lengths) < 0.04:
                    group_error += 5
                    continue
                cosine = sum(a * b for a, b in zip(rays[0], rays[-1])) / (lengths[0] * lengths[-1])
                separation = math.degrees(math.acos(max(-1, min(1, cosine))))
                group_error += max(0, (separation - 68) / 20) ** 2 + max(0, (0.9 - min(lengths)) / 0.3) ** 2
            cost = (
                5 * group_error / max(1, len(groups))
                + 4 * misses
                + 3 * max(0, 1.3 - clearance)
                + error
                + 0.10 * inset
                + 0.08 * abs(lateral)
            )
            choices.append((cost, eye))
    return min(choices, key=lambda pair: pair[0])[1] if choices else None


def _cameras(rows, entities, poses, tracks, start, duration, scene_id, boxes, previous_camera):
    _time_rows(rows, duration)
    _require(rows and rows[0][0] == 0, "Start each camera at local frame 0.")
    tracks = {t["entity_id"]: t["keys"] for t in tracks}

    def focus(txt):
        if txt == -1:
            anchor = next(
                (
                    i
                    for i, e in enumerate(entities)
                    if e["kind"] == "architecture" and e["scene_id"] == scene_id
                ),
                None,
            )
            _require(anchor is not None, f"Scene {scene_id} needs an explicit camera.")
            return [anchor]
        return [_index(v, entities) for v in (txt.split("+") if isinstance(txt, str) else [txt])]

    def target_points(indices, when, height=None):
        points = []
        for i in indices:
            entity = entities[i]
            moving = tracks.get(entity["id"])
            pos = _sample(moving, start + when)[0] if moving else poses[i][0]
            lift = (
                height
                if height is not None
                else entity["size"][1] * (0.72 if entity["kind"] == "person" else 0.5)
            )
            points.append([pos[0], pos[1] + lift, pos[2]])
        return points

    def centroid(points):
        return [sum(p[k] for p in points) / len(points) for k in range(3)]

    def station_path(j, station):
        path, groups = [], []
        for k in range(j, len(rows)):
            row = rows[k]
            if len(row) != 5 or row[1] != "from" or _index(row[2], entities) != station:
                break
            subjects = focus(row[3])
            first = row[0]
            last = rows[k + 1][0] - 1 if k + 1 < len(rows) else duration - 1
            for frame in sorted(set(range(first, last, 8)) | {first, last}):
                points = target_points(subjects, frame)
                path.append(centroid(points))
                if len(points) > 1:
                    groups.append(points)
                    path.extend(points)
        return path, groups

    cameras = []
    held_anchor, held_eye = None, None
    for j, row in enumerate(rows):
        t = row[0]
        if isinstance(row[1], str) and row[1] in camera_moves.MOVES:
            targets = focus(row[2]) if len(row) > 2 else []
            _require(targets, "A camera move needs a focus entity.")
            stop = rows[j + 1][0] - 1 if j + 1 < len(rows) else duration - 1
            ignore = (
                entities[targets[0]]["id"]
                if len(targets) == 1 and entities[targets[0]]["kind"] == "architecture"
                else ""
            )

            def aim(when):
                return centroid(target_points(targets, when))

            cameras.extend(
                camera_moves.trajectory(
                    row,
                    start,
                    stop,
                    SIDE,
                    aim,
                    lambda eye, look: _clear_view(eye, look, boxes, ignore),
                    lambda a, b: math.dist(a, b) > 0.001 and _blocked(a, b, boxes),
                    previous_camera if j == 0 else None,
                )
            )
            continue
        if len(row) == 8:
            x, y, z, tx, ty, tz, fov = _numbers(row[1:], 7)
            _require([x, y, z] != [tx, ty, tz] and 0 < fov < 180, "Invalid explicit camera.")
            cameras.append({"frame": start + t, "position": [x, y, z], "target": [tx, ty, tz], "fov": fov})
            continue
        insert = len(row) == 4 and row[1] == "insert"
        if insert:
            idx = _index(row[2], entities)
            obj = entities[idx]
            pos = target_points([idx], t)[0]
            side = row[3]
            insert_angle = None
            if side not in SIDE:
                owner = _index(side, entities)
                body = target_points([owner], t, 0)[0]
                dx, dz = pos[0] - body[0], pos[2] - body[2]
                yaw = (
                    _sample(tracks[entities[owner]["id"]], start + t)[1]
                    if entities[owner]["id"] in tracks
                    else poses[owner][1]
                )
                if math.hypot(dx, dz) < 0.1:
                    dx, dz = math.sin(yaw), math.cos(yaw)
                insert_angle = math.atan2(dx, dz) + math.radians(22)
                side = min(
                    SIDE,
                    key=lambda k: abs(
                        math.atan2(math.sin(SIDE[k] - insert_angle), math.cos(SIDE[k] - insert_angle))
                    ),
                )
            distance = max(0.62, 2.5 * max(obj["size"]))
            row = [t, row[2], side, distance, obj["size"][1] * 0.55, min(0.45, distance * 0.46)]
        fixed = len(row) == 5 and row[1] == "from"
        backdrop = _index(row[3], entities) if len(row) == 5 and row[2] == "back" else None
        if backdrop is not None:
            row = [t, row[1], "S", row[4]]
        if fixed:
            station = _index(row[2], entities)
            _require(entities[station]["scene_id"] == scene_id, "Use a camera station in this scene.")
            row = [t, row[3], "S", row[4]]
        _require(
            len(row) in (4, 6) and row[2] in SIDE, "Use [t,focus,side,range] or add target height and lift."
        )
        targets = focus(row[1])
        framing = row[3]
        _require(
            framing in ("C", "M", "W") or (type(framing) in (int, float) and framing > 0),
            "Unknown framing/distance.",
        )
        overridden = _numbers(row[4:], 2) if len(row) == 6 else None
        end = rows[j + 1][0] - 1 if j + 1 < len(rows) else duration - 1
        times = {t}
        for i in targets:
            motion = tracks.get(entities[i]["id"], [])
            times.update(k["frame"] - start for k in motion if t < k["frame"] - start <= end)
            if motion and any(k["frame"] > start + end for k in motion):
                times.add(end)
        if insert:
            times = {t}
        # A fixed camera can be closest to a walking actor between their two movement keys.
        # Sample that interval for the lens as well as the pan to retain headroom.
        if fixed and len(times) > 1:
            times.update(range(t + 6, max(times), 6))
        eye_height = overridden[0] if overridden else None
        if eye_height is None and len(targets) == 1 and entities[targets[0]]["kind"] == "person":
            eye_height = entities[targets[0]]["size"][1] * 0.79
        for when in sorted(times):
            points = target_points(targets, when, eye_height)
            target = centroid(points)
            span = max(max(entities[i]["size"]) for i in targets)
            span = max(span, 2 * max(math.dist(p, target) for p in points))
            if isinstance(framing, str):
                distance = max(0.35, span * {"C": 0.76, "M": 1.55, "W": 2.55}[framing])
            else:
                distance = framing
            lift = overridden[1] if overridden else min(0.35, distance * 0.10)
            angle = insert_angle if insert and insert_angle is not None else SIDE[row[2]]
            if backdrop is not None:
                bg = poses[backdrop][0]
                angle = math.atan2(target[0] - bg[0], target[2] - bg[2])
            # Preserve authored side first; work inward when an interior wall obstructs it.
            ignore = (
                entities[targets[0]]["id"]
                if len(targets) == 1 and entities[targets[0]]["kind"] == "architecture"
                else ""
            )
            eye = None
            if fixed:
                architecture = [
                    e for e in entities if e["kind"] == "architecture" and e["scene_id"] == scene_id
                ]
                site = (
                    max(architecture, key=lambda e: e["size"][0] * e["size"][2])
                    if architecture
                    else entities[station]
                )
                path, groups = station_path(j, station) if held_anchor != station else ([], [])
                eye = (
                    held_eye
                    if held_anchor == station
                    else _doorway_eye(
                        entities[station]["position"],
                        path,
                        distance,
                        boxes,
                        ignore,
                        site["position"],
                        groups,
                    )
                )
                held_anchor, held_eye = station, eye
            for scale in () if eye is not None else (1, 0.8, 0.6, 0.4, 0.25):
                for turn in (0, 12, -12, 28, -28):
                    theta = angle + math.radians(turn)
                    candidate = [
                        target[0] + distance * scale * math.sin(theta),
                        target[1] + lift * scale,
                        target[2] + distance * scale * math.cos(theta),
                    ]
                    if _clear_view(candidate, target, boxes, ignore):
                        eye = candidate
                        break
                if eye is not None:
                    break
            _require(
                eye is not None,
                "Blocked symbolic camera; supply a visible target and explicit camera in navigable space.",
            )
            fov = 44
            if fixed:
                fov = min(
                    76,
                    max(
                        44,
                        math.degrees(
                            2 * math.atan(math.tan(math.radians(22)) * distance / math.dist(eye, target))
                        ),
                    ),
                )
                if len(cameras) > 1 and when == t and cameras[-1]["frame"] == start + t - 1:
                    cameras.pop()  # Pan into the new composition across adjacent focus cues.
            cameras.append({"frame": start + when, "position": eye, "target": target, "fov": fov})
    if previous_camera:
        cameras[0] = {**{k: previous_camera[k] for k in ("position", "target", "fov")}, "frame": start}
    return cameras


def _scene_supports(entities, scene_id):
    return [
        e
        for e in entities
        if e.get("scene_id") == scene_id
        and (
            e.get("structure_type") in ("table", "desk", "counter", "bench", "workbench")
            or (
                e.get("kind") in ("architecture", "prop")
                and re.search(
                    r"table|desk|counter|bench|workbench|桌|台",
                    f"{e['id']} {e.get('label', '')}",
                    re.I,
                )
            )
        )
    ]


def _prop_on_support(pos, supports):
    px, py, pz = pos
    for sup in supports:
        sx, sy, sz = sup.get("position", (0.0, 0.0, 0.0))
        sw, sh, sd = sup.get("size", (0.0, 0.0, 0.0))
        yaw = float(sup.get("yaw", 0.0))
        cs, sn = math.cos(yaw), math.sin(yaw)
        dx, dz = px - sx, pz - sz
        lx, lz = cs * dx - sn * dz, sn * dx + cs * dz
        top_y = max(
            (
                sy + part["position"][1] + part["size"][1] * 0.5
                for part in sup.get("parts", ())
                if "position" in part and "size" in part
            ),
            default=sy + sh,
        )
        if (abs(py - top_y) <= 0.25 or sy <= py <= top_y + 0.25) and (
            abs(lx) <= sw * 0.6 and abs(lz) <= sd * 0.6
        ):
            return True
    return False


def _camera_cue(shot, entities, passages, *, appearance=None):
    """Supply a replaceable preset only for an explicit, recognizable scripted camera."""
    vehicle = vehicle_camera.cue(shot, entities, appearance=appearance)
    if vehicle:
        return vehicle
    text = shot["description"].lower()
    visible = set(shot.get("identity_ids", ()))

    def matches(e):
        if e["id"] in visible:
            return True
        from .appearance_db import resolve_prompt_name
        return any(
            v and v.lower().replace("_", " ") in text
            for v in (e["id"], resolve_prompt_name(e, appearance), e.get("label"))
        )

    people = [e["id"] for e in entities if e["kind"] == "person" and matches(e)]
    props = [e["id"] for e in entities if e["kind"] == "prop" and matches(e)]
    # Follow cast order so that entry and exit cues center the narrative subject.
    order = {eid: i for i, eid in enumerate(shot.get("identity_ids", ()))}
    people.sort(key=lambda eid: order.get(eid, len(order)))
    props.sort(key=lambda eid: order.get(eid, len(order)))
    fallback = next(iter(people + props), None)
    options = [e for e in entities if e["scene_id"] == shot["scene_id"] or e["id"] in visible]
    scripted = camera_moves.scripted(text, options, fallback, appearance=appearance)
    if scripted is None:
        return []
    if scripted:
        return scripted
    if re.search(r"door(?:way)?|门口|门内", text) and re.search(
        r"from just inside|from (?:the )?door|门内|固定|fixed view", text
    ):
        anchors = [
            l["anchor_entity_id"] for l in passages if shot["scene_id"] in (l["from_scene"], l["to_scene"])
        ]
        if people and len(anchors) == 1:
            end_prop = props[0] if props and re.search(r"hold on|hold the.*rest|定格|停在", text) else ""
            return ["station", anchors[0], people[0], people[1] if len(people) > 1 else "", end_prop]
    if people and re.search(
        r"lateral tracking|track laterally|side.tracking|侧面跟拍|侧向跟拍|横移跟拍", text
    ):
        return ["track", people[0], "lateral", "M"]
    frames_person_or_bg = bool(
        people
        and re.search(
            r"\b(?:faces?\s+(?:the\s+)?camera|from\s+(?:the\s+)?(?:chest|waist|shoulders?|hips?)\s+up|"
            r"head\s+and\s+shoulders|upper\s+(?:body|torso)|background\s+behind|in\s+the\s+background)\b"
            r"|面向镜头|胸以上|半身|肩以上|身后背景|背景中",
            text,
        )
    )
    if props and not frames_person_or_bg and re.search(r"insert|close.?up|macro|tabletop|特写|近景", text) and re.search(
        r"hand|table|bench|workbench|desk|counter|surface|手|桌|台", text
    ):
        by_id = {e["id"]: e for e in entities}
        supports = _scene_supports(entities, shot.get("scene_id"))

        def _on_support(prop_ent):
            return _prop_on_support(prop_ent.get("position", (0.0, 0.0, 0.0)), supports)

        def _near_action_verb(eid):
            ent = by_id[eid]
            from .appearance_db import resolve_prompt_name

            names = [eid.replace("_", " "), resolve_prompt_name(ent, appearance) or "", ent.get("label") or ""]
            for nm in names:
                nm_l = nm.strip().lower()
                if not nm_l:
                    continue
                if re.search(
                    rf"(?:grasp|hold|lift|turn|flip|place|pick|slide|open|cut|inspect|work|tap|stitch|carve|拿|握|翻|放|切|提)\w*\s+(?:\w+\s+){{0,3}}{re.escape(nm_l)}",
                    text,
                ):
                    return True
            return False

        def _prop_rank(eid):
            ent = by_id[eid]
            on_sup = _on_support(ent)
            acted = _near_action_verb(eid)
            py = ent.get("position", (0.0, 0.0, 0.0))[1]
            chest_height = 1 if (not on_sup and py > 1.05) else 0
            return (0 if on_sup else 1, 0 if acted else 1, chest_height, order.get(eid, len(order)))

        best_prop = min(props, key=_prop_rank)
        return ["insert", best_prop, people[0] if people else "S"]
    if people and re.search(r"opposite side|reverse angle|反打|反向", text):
        return ["reverse", people[0], "C" if re.search(r"close.up|特写", text) else "M"]
    return []


def _preset_rows(
    rows,
    cue,
    tracks,
    start,
    duration,
    entities,
    prior_camera=None,
    *,
    scene_id=None,
    identity_ids=(),
):
    if cue and rows == [[0, *cue]]:
        rows = []
    if not rows and cue:
        if cue[0] == "station":
            _, station, actor, partner, end_prop = cue
            rows = [[0, "from", station, actor, "M"]]
            if partner and duration > 3:
                arrivals = [
                    t["keys"][-1]["frame"] - start
                    for t in tracks
                    if t["entity_id"] == actor and len(t["keys"]) > 1
                ]
                when = max(1, min(duration // 2, arrivals[0] if arrivals else duration // 2))
                rows.append([when, "from", station, actor + "+" + partner, "M"])
            if end_prop and duration > 6:
                release = next(
                    (t["keys"][-1]["frame"] - start for t in tracks if t["entity_id"] == end_prop),
                    duration - 1,
                )
                when = min(duration - 1, max(rows[-1][0] + 1, release))
                rows.append([when, "from", station, end_prop, "M"])
        elif cue[0] == "reverse":
            eid = cue[1]
            track = next((t for t in tracks if t["entity_id"] == eid), None)
            yaw = track["keys"][0]["yaw"] if track else entities[_index(eid, entities)]["yaw"]
            if prior_camera:
                eye, aim = prior_camera["position"], prior_camera["target"]
                angle = math.atan2(aim[0] - eye[0], aim[2] - eye[2])
            else:
                angle = yaw - math.pi / 2
            side = min(
                SIDE, key=lambda k: abs(math.atan2(math.sin(SIDE[k] - angle), math.cos(SIDE[k] - angle)))
            )
            rows = [[0, eid, side, cue[2]]]
        elif cue[0] == "insert":
            target_eid = cue[1]
            owner = cue[2] if len(cue) > 2 else ""
            by_eid = {e["id"]: e for e in entities}

            def _track_moves(tr):
                keys = tr.get("keys", ())
                if len(keys) <= 1:
                    return False
                p0, y0 = keys[0]["position"], keys[0].get("yaw", 0.0)
                return any(
                    math.dist(k["position"], p0) > 0.01 or abs(k.get("yaw", 0.0) - y0) > 0.05
                    for k in keys[1:]
                )

            cur_track = next((t for t in tracks if t["entity_id"] == target_eid), None)
            if not cur_track or not _track_moves(cur_track):
                cur_ent = by_eid.get(target_eid)
                owner_ent = by_eid.get(owner)
                shot_scene = scene_id or (cur_ent.get("scene_id") if cur_ent else None)
                supports = _scene_supports(entities, shot_scene) if shot_scene else []
                cur_pos = (
                    cur_track["keys"][0]["position"]
                    if (cur_track and cur_track.get("keys"))
                    else (cur_ent.get("position") if cur_ent else None)
                )
                cur_on_support = bool(cur_pos is not None and _prop_on_support(cur_pos, supports))
                id_set = set(identity_ids or ())

                def _within_reach(pos):
                    for ref in (owner_ent, cur_ent):
                        if ref and "position" in ref:
                            rp = ref["position"]
                            if math.hypot(pos[0] - rp[0], pos[2] - rp[2]) <= 1.2:
                                return True
                    return False

                def _eligible_moving(tr):
                    eid = tr["entity_id"]
                    ent = by_eid.get(eid)
                    if not ent or ent.get("kind") != "prop" or not _track_moves(tr):
                        return False
                    pos = tr["keys"][0]["position"]
                    on_sup = _prop_on_support(pos, supports)
                    if cur_on_support:
                        return on_sup
                    return on_sup or eid in id_set or _within_reach(pos)

                moving_prop = next((t["entity_id"] for t in tracks if _eligible_moving(t)), None)
                if moving_prop:
                    cue = ["insert", moving_prop, cue[2]]
            rows = [[0, *cue]]
        else:
            rows = [[0, *cue]]
    expanded = []
    for row in rows:
        if len(row) == 5 and row[1] == "track":
            frame, _, actor, side, scale = row
            if side == "lateral":
                eid = entities[_index(actor, entities)]["id"]
                tr = next((t for t in tracks if t["entity_id"] == eid), None)
                if tr:
                    p, q = tr["keys"][0]["position"], tr["keys"][-1]["position"]
                    side = "N" if abs(q[0] - p[0]) >= abs(q[2] - p[2]) else "E"
                else:
                    side = "S"
            row = [frame, actor, side, scale]
        expanded.append(row)
    return expanded


def _set_rows(staging, segment, *, appearance=None):
    from .appearance_db import resolve_prompt_name
    entities = staging["entities"]
    scripts = segment["shots"]
    locations = {s["scene_id"] for s in scripts}
    cast = {eid for s in scripts for eid in s.get("identity_ids", ())}
    passages = [
        c
        for c in staging.get("connections", ())
        if c["kind"] == "passage" and locations.intersection((c["from_scene"], c["to_scene"]))
    ]
    required = cast | {c["anchor_entity_id"] for c in passages}
    text = " ".join(s["description"] for s in scripts).lower()
    visible = []
    sets = {}
    for i, e in enumerate(entities):
        if (
            e["scene_id"] not in locations
            and e["id"] not in required
            and e["id"].replace("_", " ").lower() not in text
            and not any(v and v.lower() in text for v in (resolve_prompt_name(e, appearance), e.get("label")))
        ):
            continue
        visible.append(e)
        values = [format(v, ".2f").rstrip("0").rstrip(".") for v in (*e["position"], *e["size"])]
        if abs(e["yaw"]) > 0.005:
            values.append(str(round(e["yaw"], 2)))
        sets.setdefault(e["scene_id"], []).append(f"{i}:{e['id']} " + " ".join(str(v) for v in values))
    return visible, sets, passages


def frame_zero_layout(shot):
    """Describe the finalized first camera key and instantaneous travel-relative view."""
    camera = shot["camera"][0]

    def rounded(values):
        return [round(v, 3) for v in values]

    layout = {
        "eye_m": rounded(camera["position"]),
        "look_at_m": rounded(camera["target"]),
        "vertical_fov_deg": round(camera["fov"], 2),
    }
    placements = []
    cast = set(shot.get("identity_ids", ()))
    for track in shot.get("tracks", ()):
        keys = track["keys"]
        if (
            not keys
            or (cast and track["entity_id"] not in cast)
            or keys[0]["frame"] != shot["start_frame"]
        ):
            continue
        root = keys[0]["position"]
        row = {"id": track["entity_id"], "origin_m": rounded(root)}
        if len(keys) > 1:
            fx, fz = (keys[1]["position"][i] - root[i] for i in (0, 2))
            dx, dz = (camera["position"][i] - root[i] for i in (0, 2))
            if math.hypot(fx, fz) > 0.025 and math.hypot(dx, dz) > 0.025:
                angle = math.atan2(-fz * dx + fx * dz, fx * dx + fz * dz)
                sides = (
                    "front",
                    "front-right",
                    "right",
                    "rear-right",
                    "rear",
                    "rear-left",
                    "left",
                    "front-left",
                )
                row["view_relative_to_travel"] = sides[round(angle / (math.pi / 4)) % 8]
        placements.append(row)
    if placements:
        layout["subject_origins"] = placements
    return "Frame 0 spatial layout " + json.dumps(layout, ensure_ascii=False, separators=(",", ":"))


def _wants_locked_reference_camera(description):
    return bool(
        re.search(
            r"\b(?:exact\s+same|identical|unchanged|same)\s+(?:camera\s+)?(?:position|angle|framing|viewpoint|height|heading)\b"
            r"|\bback\s+at\s+the\s+exact\b|相同机位|原机位|同一机位",
            description or "",
            re.I,
        )
    )


def _select_reference_camera(description, reference_cameras):
    if not isinstance(reference_cameras, dict) or not reference_cameras:
        return None
    if (
        re.search(
            r"\b(?:first\s+shot|opening|segment\s*1|shot\s*1|initial)\b|第一段|开头|首帧|第一镜",
            description or "",
            re.I,
        )
        or "previous_segment_start" not in reference_cameras
    ):
        return reference_cameras.get("segment_01") or reference_cameras.get("previous_segment_start")
    return reference_cameras.get("previous_segment_start") or reference_cameras.get("segment_01")


def block(agent, context, staging, images):
    segment = context["segment"]
    entities = staging["entities"]
    segment_end = segment["duration"] * FPS
    starts = [s["start_frame"] for s in segment["shots"]]
    _require(
        starts and starts[0] == 0 and starts == sorted(set(starts)) and starts[-1] < segment_end,
        "Invalid shot timeline.",
    )
    appearance = (
        context.get("appearance")
        or context.get("appearance_library")
        or context.get("identities")
    )
    boundary = context.get("previous_end_frame_attachment")
    visible, sets, passages = _set_rows(staging, segment, appearance=appearance)
    cues = [_camera_cue(shot, entities, passages, appearance=appearance) for shot in segment["shots"]]
    data = {
        "shots": [
            [end - start, shot["scene_id"], shot["description"], shot.get("identity_ids", []), cue]
            for shot, start, end, cue in zip(segment["shots"], starts, starts[1:] + [segment_end], cues)
        ],
        "set": sets,
    }
    if passages:
        data["passages"] = [[c["from_scene"], c["to_scene"], c["anchor_entity_id"]] for c in passages]
    if context["entry_transition"] == "continue":
        data["entry"] = "continue"
    for key in ("previous_proxy_end_camera", "reference_cameras", "review", "validation_error"):
        if context.get(key):
            data[key] = context[key]
    prompt = (
        Path(__file__).with_name("instructions").joinpath("block.md").read_text()
        + Path(__file__).with_name("instructions").joinpath("camera.md").read_text()
        + "\n"
        + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    )
    draft = agent._request(
        "block-shots", prompt, _schema(visible), [images[boundary - 1]] if boundary else [], "high" if boundary else "low"
    )
    _require(len(draft["shots"]) == len(starts), "Return one camera/track group for each scripted shot.")
    _require(draft["opening"].strip(), "Describe the opening frame.")
    poses = [(e["position"], e["yaw"], e["scene_id"]) for e in entities]
    by_id = {e["id"]: i for i, e in enumerate(entities)}
    moving_prop_ids = {
        (t.get("id") or t.get("entity_id"))
        for made_shot in draft["shots"]
        for t in (made_shot.get("m") or ())
        if isinstance(t, dict)
        and (t.get("id") or t.get("entity_id"))
        and len({
            tuple(row[1:])
            for row in (t.get("k") or ())
            if isinstance(row, (list, tuple)) and len(row) >= 2
        }) > 1
    }
    boxes = _blocking_boxes(
        [e for e in entities if not (e["kind"] == "prop" and e["id"] in moving_prop_ids)],
        include_structural_props=True,
    )
    shots = []
    for j, (source, made, start, end) in enumerate(
        zip(segment["shots"], draft["shots"], starts, starts[1:] + [segment_end])
    ):
        tracks = _tracks(source, made["m"], entities, poses, start, end - start)
        previous = (
            context.get("previous_proxy_end_camera")
            if not j and context["entry_transition"] == "continue"
            else None
        )
        if isinstance(cues[j], dict) and cues[j].get("space") == "travel":
            subject = cues[j]["subject"]
            keys = next((t["keys"] for t in tracks if t["entity_id"] == subject), [])
            cameras = vehicle_camera.trajectory(
                cues[j],
                entities[by_id[subject]],
                keys,
                start,
                end - start,
                _sample,
                lambda a, b: _clear_view(a, b, boxes),
                lambda a, b: math.dist(a, b) > 0.001 and _blocked(a, b, boxes),
                appearance=appearance,
            )
        else:
            cameras = _cameras(
                _preset_rows(
                    made["c"],
                    cues[j],
                    tracks,
                    start,
                    end - start,
                    entities,
                    shots[-1]["camera"][-1]
                    if shots and shots[-1]["scene_id"] == source["scene_id"]
                    else context.get("previous_proxy_end_camera"),
                    scene_id=source["scene_id"],
                    identity_ids=source.get("identity_ids", ()),
                ),
                entities,
                poses,
                tracks,
                start,
                end - start,
                source["scene_id"],
                boxes,
                previous,
            )
            ref_cam = (
                _select_reference_camera(source.get("description", ""), context.get("reference_cameras"))
                if not previous and _wants_locked_reference_camera(source.get("description", ""))
                else None
            )
            if ref_cam and all(k in ref_cam for k in ("position", "target", "fov")):
                is_symbolic = not (
                    isinstance(made.get("c"), list)
                    and made["c"]
                    and isinstance(made["c"][0], (list, tuple))
                    and len(made["c"][0]) == 8
                )
                deviates = (
                    math.dist(cameras[0]["position"], ref_cam["position"]) > 0.35
                    or abs(cameras[0]["fov"] - ref_cam["fov"]) > 4.0
                )
                if (is_symbolic or deviates) and _clear_view(ref_cam["position"], ref_cam["target"], boxes):
                    locked_cam = {
                        "position": list(ref_cam["position"]),
                        "target": list(ref_cam["target"]),
                        "fov": ref_cam["fov"],
                    }
                    if all(
                        k["position"] == cameras[0]["position"] and k["target"] == cameras[0]["target"]
                        for k in cameras
                    ):
                        cameras = [{**locked_cam, "frame": k["frame"]} for k in cameras]
                    else:
                        cameras[0] = {**locked_cam, "frame": cameras[0]["frame"]}
        desc = source.get("description", "")
        if re.search(
            r"\b(?:faces?\s+(?:the\s+)?camera|from\s+(?:the\s+)?(?:chest|waist|shoulders?)\s+up|"
            r"head\s+and\s+shoulders|eyes?|chin|expression)\b|面向镜头|胸以上|脸|眼|下巴",
            desc,
            re.I,
        ):
            from .opening_camera import _angles, _screen

            cam0 = cameras[0]
            yaw0, pitch0 = _angles(cam0)
            track_map = {t["entity_id"]: t["keys"] for t in tracks if t.get("entity_id") and t.get("keys")}
            shot_cast = set(source.get("identity_ids") or ()) | set(track_map)
            for eid in shot_cast:
                idx = by_id.get(eid)
                if idx is None or entities[idx].get("kind") != "person":
                    continue
                ent = entities[idx]
                if ent.get("scene_id") != source.get("scene_id") and eid not in track_map:
                    continue
                p0 = _sample(track_map[eid], start)[0] if eid in track_map else poses[idx][0]
                head_pt = [[p0[0], p0[1] + 0.90 * ent["size"][1], p0[2]]]
                uv, depth = _screen(head_pt, cam0["position"], yaw0, pitch0, cam0["fov"], 16.0 / 9.0)
                if float(depth[0]) <= 0.03 or float(uv[0][1]) < 0.0:
                    raise InvalidModelData(
                        "Camera pitch/crop cuts off the scripted subject's head/face above the top edge; "
                        "raise target/level pitch or pull back so the head and background remain in frame."
                    )
        shots.append({**source, "camera": cameras, "tracks": tracks})
        for track in tracks:
            last = track["keys"][-1]
            poses[by_id[track["entity_id"]]] = (last["position"], last["yaw"], source["scene_id"])
    return shots, draft["opening"]
