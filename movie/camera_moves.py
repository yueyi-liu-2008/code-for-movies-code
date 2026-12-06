"""Parametric camera paths. Positions use meters; lens rotations use degrees."""

import math
import re

from .appearance_db import resolve_prompt_name
from .pipeline import InvalidModelData

MOVES = {"dolly", "arc", "pedestal", "pan", "tilt"}

# Use camera-specific language so ordinary character/prop actions remain untouched.
_CUES = (
    (
        "dolly",
        -1,
        r"dolly[ -]in|push[ -]in(?= shot| on| toward| to)|camera (?:slowly )?pushes in|推镜|镜头.{0,5}(?:推近|推进)|摄影机.{0,3}前推",
    ),
    (
        "dolly",
        1,
        r"dolly[ -]out|pull[ -]back(?= shot| from| to)|camera (?:slowly )?pulls back|拉镜|镜头.{0,5}(?:拉远|后退)|摄影机.{0,3}后拉",
    ),
    (
        "arc",
        1,
        r"arc shot|(?:arc|orbit)(?:s|ing)? (?:around|left|right|clockwise|counterclockwise)|环绕(?:拍摄|镜头)|弧线(?:运镜|绕拍)|绕拍",
    ),
    (
        "pedestal",
        1,
        r"pedestal (?:up|down)|camera (?:rises|descends) vertically|(?:机位|摄影机|镜头)(?:垂直|缓慢|缓缓)?(?:升高|下降|升起)|升降镜头",
    ),
    (
        "pan",
        1,
        r"\bpan(?:s|ning)? (?:slowly )?(?:left|right)\b|(?:机位|镜头)(?:向左|向右)摇|(?:向左|向右)摇摄|左摇镜头|右摇镜头",
    ),
    (
        "tilt",
        1,
        r"\btilt(?:s|ing)? (?:slowly )?(?:up|down)\b|(?:机位|镜头)(?:向上|向下)摇|(?:向上|向下)摇摄|上摇镜头|下摇镜头",
    ),
)


def scripted(text, entities, fallback, *, appearance=None):
    matches = [(op, sign, m) for op, sign, p in _CUES if (m := re.search(p, text))]
    if len(matches) > 1:
        return None  # The planner must author the order and local timing of a compound instruction.
    if not matches:
        return []
    op, sign, match = matches[0]
    phrase = text[match.start() :]
    mentioned = []
    for e in entities:
        for name in (e["id"].replace("_", " "), resolve_prompt_name(e, appearance), e.get("label")):
            if name and name.lower() in phrase:
                mentioned.append((phrase.index(name.lower()), -len(name), e["id"]))
    subject = min(mentioned)[2] if mentioned else fallback
    if subject is None:
        return []
    e = next((x for x in entities if x["id"] == subject), None)
    if e is None:
        return []
    radius = round(min(4.5, max(0.7, 1.6 * max(e["size"]))), 2)
    side = "S"
    for label, direction in (("north", "N"), ("east", "E"), ("west", "W"), ("south", "S")):
        if re.search(r"from (?:the )?" + label + r"\b", text):
            side = direction
    if op == "dolly":
        near = round(radius * 0.66, 2)
        return [op, subject, side, radius, near] if sign < 0 else [op, subject, side, near, radius]
    if re.search(
        r"\b(?:left|down|descends|clockwise)\b|向左|左摇|向下|下摇|下降|顺时针",
        text[max(0, match.start() - 8) :],
    ) and not re.search(r"逆时针|counter[- ]?clockwise", text):
        sign = -1
    angle = re.search(r"(\d+(?:\.\d+)?)\s*(?:°|degrees?\b|度)", phrase)
    lift = re.search(r"(\d+(?:\.\d+)?)\s*(?:meters?\b|metres?\b|m\b|米)", phrase)
    if op == "pedestal":
        amount = float(lift.group(1)) if lift else min(0.95, max(0.30, e["size"][1] * 0.42))
    else:
        amount = float(angle.group(1)) if angle else {"arc": 52, "pan": 28, "tilt": 18}[op]
    return [op, subject, side, radius, round(sign * amount, 2)]


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def trajectory(row, start, stop, side_angles, target_at, clear_view, camera_blocked, previous=None):
    """Fit one coherent move to available space. stop and move-end are shot-local inclusive frames."""
    if len(row) not in (6, 7) or row[3] not in side_angles or not all(_number(v) for v in row[4:6]):
        raise InvalidModelData("Camera move needs target, compass side, positive distance, and amount.")
    t, op, _, side, radius, amount = row[:6]
    finish = row[6] if len(row) == 7 else stop
    if (
        type(finish) is not int
        or not t <= finish <= stop
        or radius <= 0.03
        or op == "dolly"
        and amount <= 0.03
        or op in ("pan", "tilt")
        and abs(amount) > 170
        or op == "arc"
        and abs(amount) > 360
    ):
        raise InvalidModelData("Invalid camera distance, travel, rotation or local end frame.")
    target0 = target_at(t)
    heading = side_angles[side]
    lift = min(0.32, 0.10 * radius)
    lens = 44
    if previous:
        x, y, z = previous["position"]
        heading = math.atan2(x - target0[0], z - target0[2])
        radius = math.hypot(x - target0[0], z - target0[2])
        lift = y - target0[1]
        lens = previous["fov"]
    # Ease in/out. Keep at least one sample per 12 degrees for broad arcs and pans.
    intervals = max(
        1, math.ceil((finish - t) / 6), math.ceil(abs(amount) / 12) if op in ("arc", "pan", "tilt") else 1
    )
    frames = sorted({t + round(i * (finish - t) / intervals) for i in range(intervals + 1)})
    rotating = op in ("pan", "tilt")
    for scale in (1,) if previous else (1, 0.8, 0.6, 0.4):
        for turn in (0,) if previous else (0, 15, -15, 35, -35, 65, -65):
            az = heading + math.radians(turn)
            origin = [
                target0[0] + radius * scale * math.sin(az),
                target0[1] + lift,
                target0[2] + radius * scale * math.cos(az),
            ]
            if previous:
                origin = list(previous["position"])
            if not clear_view(origin, target0):
                continue
            first_aim = previous["target"] if previous else target0
            fx, fy, fz = (b - a for a, b in zip(origin, first_aim))
            sight = max(0.05, math.hypot(fx, fy, fz))
            base_pitch = math.atan2(fy, math.hypot(fx, fz))
            base_heading = math.atan2(fx, fz)
            keys = []
            for frame in frames:
                u = (frame - t) / (finish - t) if finish > t else 0.0
                u = u * u * (3 - 2 * u)
                target = list(target_at(frame))
                if rotating:
                    yaw = base_heading - (math.radians(amount) * u if op == "pan" else 0)
                    pitch = base_pitch + (math.radians(amount) * u if op == "tilt" else 0)
                    if abs(pitch) >= math.pi * 0.495:
                        raise InvalidModelData("Tripod tilt would cross the vertical camera singularity.")
                    eye = origin
                    target = [
                        eye[0] + sight * math.sin(yaw) * math.cos(pitch),
                        eye[1] + sight * math.sin(pitch),
                        eye[2] + sight * math.cos(yaw) * math.cos(pitch),
                    ]
                elif op == "pedestal":
                    eye = [origin[0], origin[1] + scale * amount * u, origin[2]]
                else:
                    bearing = az + math.radians(amount) * u if op == "arc" else az
                    span = radius if op == "arc" else radius + (amount - radius) * u
                    # A dolly travels on a straight rail. An arc orbits the moving subject.
                    pivot = target if op == "arc" else target0
                    eye = [
                        pivot[0] + span * scale * math.sin(bearing),
                        origin[1],
                        pivot[2] + span * scale * math.cos(bearing),
                    ]
                if previous and not rotating:
                    target = [v + (a - b) * (1 - u) for v, a, b in zip(target, first_aim, target0)]
                if (
                    keys
                    and camera_blocked(keys[-1]["position"], eye)
                    or not rotating
                    and not clear_view(eye, target)
                ):
                    break
                keys.append({"frame": start + frame, "position": list(eye), "target": target, "fov": lens})
            else:
                if finish < stop:
                    keys.append({**keys[-1], "frame": start + stop})
                return keys
    raise InvalidModelData(
        "Camera move is blocked along its path. Choose another side, distance or travel."
    )
