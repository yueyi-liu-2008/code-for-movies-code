"""Resolve camera bearings relative to a moving subject and its measured geometry."""

import math
import re

from .appearance_db import resolve_prompt_name
from .media import FPS
from .pipeline import InvalidModelData

VEHICLE = re.compile(r"\b(car|truck|vehicle|buggy|van|motorcycle|kart)\b|汽车|赛车|车辆|卡车")
FRONT = re.compile(
    r"head.?lamp|head.?light|grill|front.?(bumper|wheel|axle)|前灯|大灯|格栅|前轮|前保险杠"
)
REAR = re.compile(
    r"tail.?lamp|tail.?light|rear.?(wing|lamp|light|bumper|wheel|axle)|spoiler|尾灯|尾翼|后轮|后保险杠"
)


def cue(shot, entities, *, appearance=None):
    text = shot.get("description", "").lower()
    direction = re.search(
        r"\bown (right|left)\b|\b(?:on|along|via) (?:the )?(right|left)\b|([右左])侧", text
    )
    passing = (
        re.search(r"directly behind|from behind|正后|车尾后", text)
        and re.search(r"accelerates past|overtak|超车|超越", text)
        and direction
        and re.search(r"center ahead|directly ahead|dead ahead|正前", text)
    )
    low = (
        re.search(r"front[ -](?:right|left)|(?:right|left)[ -]front|[右左]前", text)
        and re.search(
            r"half a met(?:er|re)|[0-9.]+\s*(?:m(?:et(?:er|re)s?)?\b|米)|半米|低机位|low angle", text
        )
        and re.search(r"tracks? backward|retreat|matching speed|tracks? with|倒退|等速|跟拍", text)
    )
    if not (passing or low):
        return []
    ids = set(shot.get("identity_ids", ()))
    matches = [
        e
        for e in entities
        if e["kind"] in ("prop", "person")
        and (e["id"] in ids if ids else e["scene_id"] == shot["scene_id"])
    ]
    if len(matches) > 1:
        matches = [
            e
            for e in matches
            if any(
                v and str(v).lower().replace("_", " ") in text
                for v in (e["id"], e.get("label"), resolve_prompt_name(e, appearance))
            )
        ]
    if len(matches) != 1:
        return []
    subject = matches[0]
    positive = not (direction and ("left" in direction.group() or "左" in direction.group()))
    if low and not passing:
        positive = not re.search(r"front[ -]left|left[ -]front|左前", text)
    sign = 1 if positive else -1
    if passing:
        bearings = [sign * 180, 0]
        eye_height = 0.8 * subject["size"][1] + 0.2
    else:
        bearings = [sign * 34]
        height = re.search(
            r"(\d+(?:\.\d+)?)\s*m(?:et(?:er|re)s?)?\s*(?:above|off|high)\b"
            r"|(?:距地|离地|机位高)\s*(\d+(?:\.\d+)?)\s*米",
            text,
        )
        if re.search(r"half a met(?:er|re)|半米", text):
            eye_height = 0.5
        elif height:
            eye_height = float(next(n for n in height.groups() if n))
        else:
            eye_height = 0.36 * subject["size"][1]
    control = {
        "space": "travel",
        "subject": subject["id"],
        "bearing_deg": bearings,
        "height_m": round(eye_height, 4),
    }
    if re.search(
        r"match(?:es|ing)? speed|continues? (?:forward|moving|running)|keeps? moving|等速|同速|继续(?:前进|行进|跑)",
        text,
    ):
        control["continue_motion"] = True
    if passing:
        timed = re.search(r"(?:by local second|by second|到第|第)\s*(\d+(?:\.\d+)?)", text)
        if timed:
            control["arrive_s"] = float(timed.group(1))
        elif re.search(r"(?:final|last) second|最后一秒", text):
            control["hold_s"] = 1.0
    return control


def _rotated(vector, angles):
    """Three.js intrinsic XYZ Euler rotation, applied Z then Y then X to the vector."""
    x, y, z = vector
    rx, ry, rz = angles
    x, y = x * math.cos(rz) - y * math.sin(rz), x * math.sin(rz) + y * math.cos(rz)
    x, z = x * math.cos(ry) + z * math.sin(ry), -x * math.sin(ry) + z * math.cos(ry)
    return [x, y * math.cos(rx) - z * math.sin(rx), y * math.sin(rx) + z * math.cos(rx)]


def _part_locations(car):
    parts = {p["id"]: p for p in car["parts"]}
    for p in parts.values():
        pos = list(p["position"])
        parent = p["parent_id"]
        while parent in parts:
            ancestor = parts[parent]
            pos = [a + b for a, b in zip(ancestor["position"], _rotated(pos, ancestor["rotation"]))]
            parent = ancestor["parent_id"]
        yield p["id"].lower(), (pos[0], pos[2])


def forward_axis(car, keys, locations):
    groups = [[], []]
    for name, pos in locations:
        if FRONT.search(name):
            groups[0].append(pos)
        elif REAR.search(name):
            groups[1].append(pos)
    if any(groups):
        front, rear = (
            [sum(p[i] for p in pts) / len(pts) for i in (0, 1)] if pts else [0, 0] for pts in groups
        )
        dx, dz = front[0] - rear[0], front[1] - rear[1]
        w, _, d = car["size"]
        if math.hypot(dx, dz) > 0.08 * max(w, d):
            if w > 1.25 * d and abs(dx) > abs(dz):
                dz = 0
            elif d > 1.25 * w and abs(dz) > abs(dx):
                dx = 0
            return math.atan2(dx, dz)
    # Register the model's local axis from the first sufficiently long submitted motion vector.
    for a, b in zip(keys, keys[1:]):
        dx = b["position"][0] - a["position"][0]
        dz = b["position"][2] - a["position"][2]
        if math.hypot(dx, dz) > 0.02:
            return math.atan2(dx, dz) - a["yaw"]
    raise InvalidModelData("Supply a subject track with an identifiable direction of travel.")


def _directions(keys):
    dirs = []
    for a, b in zip(keys, keys[1:]):
        dx, dz = (b["position"][i] - a["position"][i] for i in (0, 2))
        dist = math.hypot(dx, dz)
        dirs.append((dx / dist, dz / dist) if dist > 0.025 else None)
    return dirs


def trajectory(control, car, keys, start, duration, sample, clear_view, camera_blocked, *, appearance=None):
    """Sample the specified bearing in the subject's evolving travel coordinate system."""
    end = start + duration - 1
    if len(keys) < 2 or sum(
        math.dist(a["position"], b["position"]) for a, b in zip(keys, keys[1:])
    ) < 0.15 * max(car["size"]):
        raise InvalidModelData(
            "The subject needs a forward trajectory continuing through the camera move."
        )
    if control.get("continue_motion") and keys[-1]["frame"] < end:
        span = keys[-1]["frame"] - start
        if not span:
            raise InvalidModelData("Supply distinct start and end times for the moving subject.")
        for k in keys:
            k["frame"] = start + round((k["frame"] - start) * (duration - 1) / span)
    if control.get("continue_motion"):
        # Continue a translation through the hold only when the script calls for it.
        while len(keys) > 2 and keys[-2]["position"] == keys[-1]["position"]:
            del keys[-2]
    is_vehicle = VEHICLE.search(
        " ".join(
            str(v).replace("_", " ")
            for v in (car.get("id"), car.get("label"), resolve_prompt_name(car, appearance))
            if v
        ).lower()
    )
    path = keys if is_vehicle else [key.copy() for key in keys]
    axis = forward_axis(car, keys, _part_locations(car) if is_vehicle else ())
    directions = _directions(keys)
    for i, key in enumerate(path):
        before = next((v for v in reversed(directions[:i]) if v), None)
        after = next((v for v in directions[i:] if v), None)
        pair = [v for v in (before, after) if v]
        if not pair:
            raise InvalidModelData("Supply horizontal motion to resolve the travel-relative view.")
        dx, dz = (sum(v[k] for v in pair) for k in (0, 1))
        if math.hypot(dx, dz) < 0.15:
            raise InvalidModelData("The path reverses during the explicitly forward movement.")
        key["yaw"] = math.atan2(dx, dz) - axis
    w, h, d = car["size"]
    length = abs(math.sin(axis)) * w + abs(math.cos(axis)) * d
    width = abs(math.cos(axis)) * w + abs(math.sin(axis)) * d
    # A subject may travel sideways or upright. Include its whole volume in the standoff.
    framing_size = max(length, width, h)
    bearings = [math.radians(angle) for angle in control["bearing_deg"]]
    end_offset = duration - 1
    if "arrive_s" in control:
        arrive = round(control["arrive_s"] * FPS)
    elif "hold_s" in control:
        arrive = duration - round(control["hold_s"] * FPS)
    else:
        arrive = end_offset
    hold = max(1, min(end_offset, arrive))
    approach = max(1, round(hold * 0.23))

    def smooth(x):
        return x * x * (3 - 2 * x)

    frames = sorted(
        {0, duration - 1, hold, approach, *range(0, duration, 3), *(k["frame"] - start for k in keys)}
    )
    # Retain the mandated camera sector; try different clearances without crossing to the opposite side.
    for scale in (1, 0.88, 1.15, 1.35, 0.76):
        cameras = []
        for f in frames:
            ground, yaw = sample(path, start + f)
            facing = axis + yaw
            fx, fz = math.sin(facing), math.cos(facing)
            # Three.js uses a right-handed, Y-up world. The driver's right is
            # forward × up, regardless of how the asset labels its wheels or lights.
            rx, rz = -fz, fx
            if len(bearings) == 1:
                az = bearings[0]
                radius = 0.91 * framing_size
                target_y = 0.62 * h
                target_f = 0.18 * length
                target_r = math.copysign(0.12 * width, az)
                lens = 54
            else:
                if f <= approach:
                    u = smooth(f / approach)
                    az = bearings[0]
                    radius = (1.95 - 0.87 * u) * framing_size
                else:
                    u = smooth(min(1, (f - approach) / max(1, hold - approach)))
                    az = (1 - u) * bearings[0] + u * bearings[-1]
                    radius = (1.08 - 0.12 * u) * framing_size
                target_y = 0.52 * h
                target_f = 0
                target_r = 0
                lens = 48
            along, side = scale * radius * math.cos(az), scale * radius * math.sin(az)
            if abs(along) < length / 2 + 0.25 and abs(side) < width / 2 + 0.25:
                break
            eye = [
                ground[0] + along * fx + side * rx,
                ground[1] + control["height_m"],
                ground[2] + along * fz + side * rz,
            ]
            aim = [
                ground[0] + target_f * fx + target_r * rx,
                ground[1] + target_y,
                ground[2] + target_f * fz + target_r * rz,
            ]
            if not clear_view(eye, aim) or cameras and camera_blocked(cameras[-1]["position"], eye):
                break
            cameras.append({"frame": start + f, "position": eye, "target": aim, "fov": lens})
        else:
            return cameras
    raise InvalidModelData(
        "The camera path is obstructed. Provide a clear route that preserves the scripted view."
    )
