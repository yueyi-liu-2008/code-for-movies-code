"""Full MuJoCo rigid-body & articulated-humanoid physics engine (mj_step dynamics + actuators + weld constraints + native renderer)."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .appearance_db import resolve_identity_color
from .geometry import FPS, HEIGHT, WIDTH, _passage_components
from .proxy_physics import (
    apply_door_openings,
    apply_terrain_clearances,
    normalize_person_proportions,
    resolve_proxy_collisions,
)


# ---------------------------------------------------------------------------
# Exact right-handed coordinate mapping: Pipeline Y-up <-> MuJoCo Z-up
# R_y2z maps (x, y, z)_world -> (x, -z, y)_mujoco, det(R) = +1 (no mirroring).
# ---------------------------------------------------------------------------

_R_Y2Z = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
_R_Z2Y = _R_Y2Z.T

SUBSTEPS_PER_FRAME = 8
SETTLE_STEPS = 40
HARD_CUT_SETTLE_STEPS = 16
TIMESTEP = 1.0 / (FPS * SUBSTEPS_PER_FRAME)

# Person root PD actuator gains (feedforward velocity compensated for zero lag on open floor,
# force-limited so solid walls/tables/benches physically block rather than letting actors clip).
_ROOT_XY_KP = 1800.0
_ROOT_XY_KV = 200.0
_ROOT_XY_FORCE = 520.0
_ROOT_Z_KP = 1600.0
_ROOT_Z_KV = 200.0
_ROOT_Z_FORCE_DOWN = -120.0
_ROOT_Z_FORCE_UP = 1100.0
_ROOT_YAW_KP = 220.0
_ROOT_YAW_KV = 28.0
_ROOT_YAW_FORCE = 160.0

ACTION_LIBRARY = (
    "stand_idle",
    "walk_natural",
    "walk_carry_two_hand",
    "walk_carry_one_hand",
    "sit_relaxed",
    "sit_read_sketch",
    "bend_pickup",
    "bend_set_down",
    "reach_operate",
    "pour_water",
    "shoot_throw",
    "handoff_give",
    "handoff_receive",
    "look_at",
)


def w2m_pos(p: list[float] | tuple[float, ...] | np.ndarray) -> np.ndarray:
    """World Y-up (x, y, z) -> MuJoCo Z-up (x, -z, y)."""
    return np.array([float(p[0]), -float(p[2]), float(p[1])], dtype=np.float64)


def m2w_pos(p: list[float] | tuple[float, ...] | np.ndarray) -> list[float]:
    """MuJoCo Z-up (X, Y, Z) -> World Y-up (X, Z, -Y)."""
    return [float(p[0]), float(p[2]), -float(p[1])]


def _euler_xyz_world(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return np.array(
        [
            [cy * cz, -cy * sz, sy],
            [cx * sz + cz * sx * sy, cx * cz - sx * sy * sz, -cy * sx],
            [sx * sz - cx * cz * sy, cz * sx + cx * sy * sz, cx * cy],
        ],
        dtype=np.float64,
    )


def _mat_to_euler_xyz_intrinsic(R: np.ndarray) -> tuple[float, float, float]:
    """Decompose 3x3 rotation matrix R = Rx(rx) @ Ry(ry) @ Rz(rz) for MuJoCo 3-hinge joints."""
    sy = float(np.clip(R[0, 2], -1.0, 1.0))
    ry = math.asin(sy)
    if abs(math.cos(ry)) > 1e-5:
        rx = math.atan2(-float(R[1, 2]), float(R[2, 2]))
        rz = math.atan2(-float(R[0, 1]), float(R[0, 0]))
    else:
        rx = math.atan2(float(R[2, 1]), float(R[1, 1]))
        rz = 0.0
    return (rx, ry, rz)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    m = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(m, np.ascontiguousarray(q, dtype=np.float64))
    return m.reshape(3, 3)


def _mat_to_quat_wxyz(mat: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(mat, dtype=np.float64).ravel())
    if np.linalg.norm(q) < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / np.linalg.norm(q)


def _yaw_to_quat_mj(yaw: float) -> np.ndarray:
    half = 0.5 * float(yaw)
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    out = np.zeros(4, dtype=np.float64)
    mujoco.mju_mulQuat(out, q1, q2)
    return out


def _quat_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    a = axis / max(1e-9, float(np.linalg.norm(axis)))
    half = 0.5 * angle
    s = math.sin(half)
    return np.array([math.cos(half), a[0] * s, a[1] * s, a[2] * s], dtype=np.float64)


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    t = max(0.0, min(1.0, float(t)))
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        out = q0 + t * (q1 - q0)
        return out / max(1e-9, float(np.linalg.norm(out)))
    theta0 = math.acos(min(1.0, dot))
    sin0 = math.sin(theta0)
    w0 = math.sin((1.0 - t) * theta0) / sin0
    w1 = math.sin(t * theta0) / sin0
    return w0 * q0 + w1 * q1


def _smoothstep(x: float, edge0: float, edge1: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _blend_yaw(a: float, b: float, w: float) -> float:
    return _wrap_angle(a + w * _wrap_angle(b - a))


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    try:
        return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)
    except Exception:
        return (0.82, 0.81, 0.78)


# ---------------------------------------------------------------------------
# Lighting / visual mood presets (calibrated clay-studio exposure)
# ---------------------------------------------------------------------------

_MOOD_PRESETS = {
    "day": {
        "sky1": (0.72, 0.79, 0.87),
        "sky2": (0.85, 0.87, 0.89),
        "head_amb": (0.20, 0.21, 0.23),
        "head_dif": (0.22, 0.22, 0.21),
        "key_dif": (0.56, 0.53, 0.48),
        "fill_dif": (0.18, 0.21, 0.26),
    },
    "dusk": {
        "sky1": (0.48, 0.54, 0.62),
        "sky2": (0.64, 0.66, 0.69),
        "head_amb": (0.18, 0.19, 0.22),
        "head_dif": (0.20, 0.19, 0.18),
        "key_dif": (0.50, 0.45, 0.39),
        "fill_dif": (0.16, 0.19, 0.24),
    },
    "interior": {
        "sky1": (0.44, 0.48, 0.53),
        "sky2": (0.54, 0.56, 0.60),
        "head_amb": (0.30, 0.31, 0.33),
        "head_dif": (0.34, 0.33, 0.32),
        "key_dif": (0.52, 0.49, 0.45),
        "fill_dif": (0.24, 0.26, 0.30),
    },
    "night": {
        "sky1": (0.14, 0.18, 0.25),
        "sky2": (0.20, 0.25, 0.33),
        "head_amb": (0.24, 0.27, 0.33),
        "head_dif": (0.28, 0.30, 0.35),
        "key_dif": (0.52, 0.56, 0.64),
        "fill_dif": (0.20, 0.24, 0.31),
    },
}

_NIGHT_RE = re.compile(
    r"\b(?:night|nighttime|midnight|moonlight|moonlit|after dark|pitch[- ]dark|darkness|streetlamp)\b|"
    r"夜里|夜晚|夜间|深夜|黑夜|月光|路灯亮",
    re.I,
)
_DUSK_RE = re.compile(
    r"\b(?:dusk|twilight|dawn|sunrise|sunset|overcast|rain|rainy|drizzle|storm|fog|mist|dim|gloomy|cloudy)\b|"
    r"黄昏|傍晚|黎明|清晨|阴天|阴雨|小雨|微光|薄雾",
    re.I,
)
_DAY_RE = re.compile(r"\b(?:day|daytime|daylight|sunny|noon|midday|afternoon|bright sun)\b|白天|晴天|正午|日光", re.I)

_VISUAL_ONLY_PART_RE = re.compile(
    r"(?:^|_)(?:foliage|canopy|crown|frond|fronds|fern|netting|safety_net|mesh_bay|net_c\d+|net_bot_ring|basketball_net|glass|pane|glazing|"
    r"carpet|scatter|drift|litter|fallen|leaf_bed|snow_sheet|snow_drift|rug|mat|curtain|veil|"
    r"wire|cable|cord|rope|chain|bulb|lightbulb|lamp_glow|flame|steam|smoke|"
    r"brow|upper_cheek|cheek|nose|ear|chin|jaw|hair|ponytail|collar|cuff|apron|strap|thumb|heel|toe|"
    r"clavicle|deltoid|elbow|knee|calf|forearm_taper|palm|ribcage|abdomen|shirt_body|coat_hem|jacket_hem|face)(?:_|\d|$)",
    re.I,
)
_FLOOR_PART_RE = re.compile(
    r"(?:^|_)(?:floor|ground|road|rut|verge|paving|pavement|paver|roadbed|grass|flag|threshold|sill|slab|deck|courtyard_ground)(?:_|\d|$)",
    re.I,
)
_GLAZING_RE = re.compile(
    r"^(?:.*[_ -])?(?:glass[_ -]?pane|window[_ -]?(?:glass|pane)|clear[_ -]?glass|glazing)(?:[_ -]?\d+)?$",
    re.I,
)
_ANCHORED_PROP_RE = re.compile(
    r"(?:^|_)(?:bench|table|desk|counter|shelf|bookshelf|rack|cabinet|wardrobe|tree|lamp|lamppost|streetlight|"
    r"washer|dryer|machine|stove|oven|fridge|sink|stall|booth|kiosk|stand|pillar|post|sign|fence|railing|cart|"
    r"stool|chair|sofa|couch|planter|terracotta_pot|pot_monstera|potted|pedestal|plinth|trash_bin|"
    r"planter_bench|potting_bench|workbench|checkout|display_case|vending|awning|banner|hydrant|mailbox)(?:_|\d|$)",
    re.I,
)
_BALL_PROP_RE = re.compile(
    r"(?:^|_)(?:basketball|soccer|football|volleyball|tennis|baseball|softball|bowling|billiard|rubber_ball|ball)(?:_|\d|$)",
    re.I,
)
_CART_PROP_RE = re.compile(
    r"(?:^|_)(?:cart|trolley|wagon|stroller|wheelbarrow|dolly|gurney)(?:_|\d|$)",
    re.I,
)
_STATIC_FURNITURE_RE = re.compile(
    r"(?:^|_)(?:piano|desk|table|counter|cabinet|bench|shelf|bookshelf|stall|washer|dryer|fridge|oven|stove|kiln|bed|sofa|couch|armchair|clock|pillar|column|statue|arch|booth|kiosk|workbench|lectern|podium|altar|well|rack|case|showcase|stand)(?:_|\d|$)",
    re.I,
)
_HUMAN_HEAD_DETAIL_RE = re.compile(
    r"^(?:face|jaw|chin|nose|brow|cheek|upper_cheek|ear_|hair|ponytail|lips|eye_|cranium|head_hub)",
    re.I,
)


def use_bear_head() -> bool:
    """True when bipedal upright characters render with an anthropomorphic bear head (round ears + snout)
    to avoid human-face moderation false positives while preserving exact upright humanoid rigging."""
    raw = os.environ.get("CODE_MOVIES_BEAR_HEAD", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")
_TERRAIN_TONES = {
    "ground": "#c1beb2",
    "road": "#d2cfc6",
    "rut": "#bebbb1",
    "verge": "#bab6aa",
    "bank": "#b9b7af",
    "stone": "#9c9b95",
    "grass": "#aaa89d",
    "flag": "#94928d",
}
_STRUCTURAL_TONES = {
    "floor": "#bebbb3",
    "plinth": "#c6c3bb",
    "roof": "#c8c6be",
    "ceiling": "#d5d3cc",
    "trim": "#e6e4de",
    "neutral": "#dad8d1",
}

_ARTICULATED_PERSON_JOINTS = {
    "pelvis",
    "chest",
    "head",
    "thigh_left",
    "thigh_right",
    "shin_left",
    "shin_right",
    "upper_arm_left",
    "upper_arm_right",
    "forearm_left",
    "forearm_right",
}


def _infer_mood(world: dict, shot: dict, look: str = "") -> dict:
    scene_meta = next((s for s in world.get("scenes", ()) if s["id"] == shot["scene_id"]), None)
    enc = (scene_meta or {}).get("enclosure") or {}
    has_enc = bool((enc.get("ceiling") or []) or len(enc.get("walls") or []) >= 3)
    has_ceil = any(
        e.get("scene_id") == shot["scene_id"]
        and e.get("kind") == "architecture"
        and any(p["id"] == "ceiling" for p in e.get("parts", ()))
        for e in world.get("entities", ())
    )
    enclosed = has_enc or has_ceil
    for text in (shot.get("description", ""), (scene_meta or {}).get("description", ""), look):
        if not text:
            continue
        if _NIGHT_RE.search(text):
            return _MOOD_PRESETS["night"]
        if _DUSK_RE.search(text):
            return _MOOD_PRESETS["dusk"]
        if _DAY_RE.search(text):
            return _MOOD_PRESETS["interior" if enclosed else "day"]
    return _MOOD_PRESETS["interior" if enclosed else "day"]


def _part_rgba(part: dict, entity: dict, tint_hex: str | None, framed: bool) -> tuple[float, float, float, float]:
    pid = (part.get("id") or "").lower()
    eid = (entity.get("id") or "").lower()
    st = (entity.get("structure_type") or "").lower()
    w, h, d = (float(v) for v in part.get("size", (0.1, 0.1, 0.1)))

    if part.get("shape") == "box":
        thin = min(w, d) <= min(0.12, 0.13 * min(h, max(w, d)))
        if thin and not re.search(r"opaque|frosted|shutter|sash|jamb|frame|mullion|post|blind|curtain|board", pid):
            if _GLAZING_RE.match(pid) or (framed and re.match(r"^window(?:[_ -]?\d+)?$", pid)):
                return (0.72, 0.80, 0.82, 0.12)
    if (st == "tree" or re.search(r"(?:^|_)(?:tree|foliage|canopy|hedge|shrub|bush)(?:_|\d|$)", eid)) and re.search(
        r"(?:^|_)(?:canopy|crown|foliage|frond|fronds|leaf|leaves|tuft|hedge|shrub|bush)(?:_|\d|$)", pid
    ) and h >= 0.25:
        return (0.76, 0.78, 0.74, 0.42)
    if h <= 0.20 and re.search(r"(?:^|_)(?:carpet|scatter|drift|litter|fallen|leaf_bed|snow_sheet|snow_drift)(?:_|\d|$)", pid):
        return (0.77, 0.78, 0.75, 0.25)

    if tint_hex:
        r, g, b = _hex_to_rgb(tint_hex)
        if entity.get("kind") == "person":
            if re.search(r"hair|ponytail|brow", pid) or part.get("shape") == "tied_hair_form":
                return (r * 0.28, g * 0.28, b * 0.28, 1.0)
            if re.match(r"^(?:head|face|nose|jaw|chin|ear|neck(?:$|_)|hand|thumb|palm|finger)", pid):
                return (min(1.0, r * 1.05), min(1.0, g * 1.05), min(1.0, b * 1.05), 1.0)
            if re.search(r"apron_|collar|cuff|bag|satchel|strap|shoe|foot_|neckerchief", pid):
                return (r * 0.50, g * 0.50, b * 0.50, 1.0)
        return (r * 0.85, g * 0.85, b * 0.85, 1.0)

    if entity.get("kind") == "architecture" and pid.startswith("terrain_"):
        tok = pid.split("_")[1] if "_" in pid else ""
        if tok in _TERRAIN_TONES:
            r, g, b = _hex_to_rgb(_TERRAIN_TONES[tok])
            return (r, g, b, 1.0)

    if re.search(r"(?:^|_)(?:plinth|pedestal)(?:_|\d|$)", eid):
        tone = _STRUCTURAL_TONES["plinth"]
    elif re.search(r"(?:^|_)(?:floor|deck|plinth|paving|ground|step|stair|tread|ramp|landing|threshold|sill)(?:_|\d|$)", pid):
        tone = _STRUCTURAL_TONES["floor"]
    elif part.get("shape") in ("gable", "wedge", "hip") or re.search(
        r"(?:^|_)(?:roof|eave|gable|hip|ridge|rafter|fascia|canopy|arch|voussoir)(?:_|\d|$)", pid
    ):
        tone = _STRUCTURAL_TONES["roof"]
    elif re.search(r"(?:^|_)(?:ceiling|soffit|beam|tie)(?:_|\d|$)", pid):
        tone = _STRUCTURAL_TONES["ceiling"]
    elif re.search(r"(?:^|_)(?:rail|balustrade|mullion|jamb|lintel|pilaster|column|pillar|post|frame|handle)(?:_|\d|$)", pid):
        tone = _STRUCTURAL_TONES["trim"]
    else:
        tone = _STRUCTURAL_TONES["neutral"]
    r, g, b = _hex_to_rgb(tone)
    return (r, g, b, 1.0)


def _geom_spec_for_part(part: dict) -> list[tuple[str, str, tuple[float, float, float]]]:
    shape = part.get("shape", "box")
    sx, sy, sz = (max(0.008, float(v)) for v in part.get("size", (0.1, 0.1, 0.1)))
    hx, hy, hz = 0.5 * sx, 0.5 * sz, 0.5 * sy

    if isinstance(shape, dict):
        if "arch_span" in shape:
            t = float(shape["arch_span"].get("thickness", 0.18))
            pier_w = max(0.04, min(0.35 * sx, t * sx))
            crown_h = max(0.04, min(0.35 * sy, t * sy))
            return [
                ("box", f"{0.5 * pier_w:.4f} {hy:.4f} {hz:.4f}", (-hx + 0.5 * pier_w, 0.0, 0.0)),
                ("box", f"{0.5 * pier_w:.4f} {hy:.4f} {hz:.4f}", (hx - 0.5 * pier_w, 0.0, 0.0)),
                ("box", f"{hx:.4f} {hy:.4f} {0.5 * crown_h:.4f}", (0.0, 0.0, hz - 0.5 * crown_h)),
            ]
        if "profile" in shape:
            return [("ellipsoid", f"{hx:.4f} {hy:.4f} {hz:.4f}", (0.0, 0.0, 0.0))]
        return [("box", f"{hx:.4f} {hy:.4f} {hz:.4f}", (0.0, 0.0, 0.0))]

    s = str(shape)
    if s in ("box", "gable", "wedge", "hip", "arch"):
        return [("box", f"{hx:.4f} {hy:.4f} {hz:.4f}", (0.0, 0.0, 0.0))]
    if s == "torus":
        # True hollow 12-capsule ring so hoop rims and rings stay physically open (balls can pass straight through!)
        tube_r = max(0.005, min(hz, 0.25 * (hx + hy)))
        major_r = max(0.012, 0.5 * (hx + hy) - tube_r)
        n_seg = 12
        segs = []
        for k in range(n_seg):
            a0 = 2.0 * math.pi * k / n_seg
            a1 = 2.0 * math.pi * (k + 1) / n_seg
            p0 = (major_r * math.cos(a0), major_r * math.sin(a0), 0.0)
            p1 = (major_r * math.cos(a1), major_r * math.sin(a1), 0.0)
            segs.append(("capsule_ft", f"{tube_r:.4f}", (p0, p1)))
        return segs
    if s in ("cylinder", "cone"):
        rad = max(0.006, 0.5 * (hx + hy))
        return [("cylinder", f"{rad:.4f} {hz:.4f}", (0.0, 0.0, 0.0))]
    if s == "capsule":
        rad = max(0.006, 0.5 * (hx + hy))
        if hz > rad + 0.004:
            return [("capsule", f"{rad:.4f} {hz - rad:.4f}", (0.0, 0.0, 0.0))]
        return [("ellipsoid", f"{hx:.4f} {hy:.4f} {hz:.4f}", (0.0, 0.0, 0.0))]
    if s == "dome":
        return [("ellipsoid", f"{hx:.4f} {hy:.4f} {max(0.01, 0.85 * hz):.4f}", (0.0, 0.0, -0.10 * hz))]
    if s == "sphere" and max(hx, hy, hz) / max(1e-5, min(hx, hy, hz)) <= 1.08:
        rad = max(0.006, (hx + hy + hz) / 3.0)
        return [("sphere", f"{rad:.4f}", (0.0, 0.0, 0.0))]
    return [("ellipsoid", f"{hx:.4f} {hy:.4f} {hz:.4f}", (0.0, 0.0, 0.0))]


def _fmt_vec(vals) -> str:
    return " ".join(f"{float(v):.5f}" for v in vals)


def _sample_track(keys: list[dict], frame: float) -> tuple[list[float], float]:
    if not keys:
        return [0.0, 0.0, 0.0], 0.0
    if frame <= keys[0]["frame"]:
        return list(keys[0]["position"]), float(keys[0].get("yaw", 0.0))
    if frame >= keys[-1]["frame"]:
        return list(keys[-1]["position"]), float(keys[-1].get("yaw", 0.0))
    for a, b in zip(keys, keys[1:]):
        if a["frame"] <= frame <= b["frame"]:
            if a["frame"] == b["frame"]:
                return list(a["position"]), float(a.get("yaw", 0.0))
            w = (frame - a["frame"]) / (b["frame"] - a["frame"])
            pos = [a["position"][i] + w * (b["position"][i] - a["position"][i]) for i in range(3)]
            yaw = _blend_yaw(float(a.get("yaw", 0.0)), float(b.get("yaw", 0.0)), w)
            return pos, yaw
    return list(keys[-1]["position"]), float(keys[-1].get("yaw", 0.0))


def _sample_track_vel(keys: list[dict], frame: int) -> list[float]:
    """Finite-difference world velocity (m/s) along a track for PD feedforward."""
    if not keys or len(keys) < 2:
        return [0.0, 0.0, 0.0]
    p0, _ = _sample_track(keys, max(0, frame - 1))
    p1, _ = _sample_track(keys, frame + 1)
    dt = (min(keys[-1]["frame"], frame + 1) - max(keys[0]["frame"], frame - 1)) / FPS
    if dt <= 1e-4:
        return [0.0, 0.0, 0.0]
    return [(p1[i] - p0[i]) / dt for i in range(3)]


def _sample_camera(cam_keys: list[dict], frame: int) -> tuple[list[float], list[float], float]:
    if frame <= cam_keys[0]["frame"]:
        k = cam_keys[0]
        return list(k["position"]), list(k["target"]), float(k["fov"])
    if frame >= cam_keys[-1]["frame"]:
        k = cam_keys[-1]
        return list(k["position"]), list(k["target"]), float(k["fov"])
    for a, b in zip(cam_keys, cam_keys[1:]):
        if a["frame"] <= frame <= b["frame"]:
            if a["frame"] == b["frame"]:
                return list(a["position"]), list(a["target"]), float(a["fov"])
            w = (frame - a["frame"]) / (b["frame"] - a["frame"])
            pos = [a["position"][i] + w * (b["position"][i] - a["position"][i]) for i in range(3)]
            tgt = [a["target"][i] + w * (b["target"][i] - a["target"][i]) for i in range(3)]
            fov = float(a["fov"]) + w * (float(b["fov"]) - float(a["fov"]))
            return pos, tgt, fov
    k = cam_keys[-1]
    return list(k["position"]), list(k["target"]), float(k["fov"])


# ---------------------------------------------------------------------------
# Full Real MuJoCo Dynamics Scene Session (mj_step + Actuators + Weld)
# ---------------------------------------------------------------------------

class MuJoCoSceneSession:
    """
    Live MuJoCo rigid-body & articulated-humanoid simulation session powered by real `mj_step` dynamics:
    - Gravity (-9.81 m/s^2), mass/inertia, friction, and convex contact impulse solver (`implicitfast`)
    - Upright articulated humanoids driven by force-limited `<position>` actuators (cannot clip walls/tables)
    - Dynamic 6-DOF props with real gravity settling & toggleable `<equality><weld>` grasp constraints
    - Exact `mjData.contact` & `mj_contactForce` telemetry + native OpenGL white-model renderer
    """

    def __init__(
        self,
        world: dict,
        plan: dict,
        *,
        appearance: dict | None = None,
        run_initial_physics: bool = True,
        identity_colors: dict[str, str] | None = None,
        prop_colors: dict[str, str] | None = None,
        mujoco_state: dict[str, Any] | None = None,
    ):
        self.appearance = appearance
        self.world = copy.deepcopy(world)
        self.plan = copy.deepcopy(plan)
        normalize_person_proportions(self.world)

        self.physics_stats: dict[str, Any] = {}
        if run_initial_physics:
            self.plan, self.physics_stats = resolve_proxy_collisions(self.world, self.plan)
            apply_door_openings(self.world, self.plan)
            apply_terrain_clearances(self.world, self.plan)

        self.fps = FPS
        self.width = WIDTH
        self.height = HEIGHT
        self.frame_count = int(self.plan.get("frame_count") or self.plan["duration"] * self.fps)
        self.shots = self.plan["shots"]
        self.identity_colors: dict[str, str] = {}
        self.prop_colors: dict[str, str] = {}
        self._prepare_shots_metadata()
        if identity_colors:
            self.identity_colors.update(identity_colors)
        if prop_colors:
            self.prop_colors.update(prop_colors)

        # Persisted MuJoCo interactive state controllable by Python or LLM tools
        mj_state = mujoco_state or self.plan.get("mujoco_state") or {}
        self.person_poses: dict[str, dict[str, Any]] = copy.deepcopy(mj_state.get("person_poses") or {})
        self.person_actions: dict[str, list[dict[str, Any]]] = copy.deepcopy(mj_state.get("person_actions") or {})
        self.attached_props: dict[str, dict[str, Any]] = copy.deepcopy(mj_state.get("attached_props") or {})
        self.released_props: dict[str, int] = copy.deepcopy(mj_state.get("released_props") or {})
        self.placed_props: dict[str, int] = copy.deepcopy(mj_state.get("placed_props") or {})
        self.lowering_ik_windows: dict[str, dict[str, Any]] = copy.deepcopy(mj_state.get("lowering_ik_windows") or {})
        self.prop_dynamics: dict[str, str] = copy.deepcopy(mj_state.get("prop_dynamics") or {})
        self._support_below_cache: dict[tuple[str, int, int, int], bool] = {}
        self._cum_detour_xy: dict[str, list[float]] = {}
        self.impulses: list[dict[str, Any]] = copy.deepcopy(mj_state.get("impulses") or [])
        self.tool_history: list[dict[str, Any]] = copy.deepcopy(mj_state.get("tool_history") or [])
        self.auto_fixes: list[dict[str, Any]] = []

        # Compiled MuJoCo model/data & ID maps
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.geom_to_owner: dict[int, tuple[str, str]] = {}
        self.dynamic_props: dict[str, dict[str, Any]] = {}
        self.person_rigs: dict[str, dict[str, Any]] = {}
        self.cam_id: int = 0

        # Cached causal mj_step rollout trajectory
        self.traj_qpos: list[np.ndarray] = []
        self.sim_metrics: dict[str, Any] = {}
        self._sim_dirty: bool = True

        self.rebuild()
        if run_initial_physics:
            self._auto_resolve_static_physics()
            self.simulate()

    def _prepare_shots_metadata(self) -> None:
        scenes = {s["id"] for s in self.world.get("scenes", ())}
        entities = {e["id"] for e in self.world.get("entities", ())}
        person_ids = {e["id"] for e in self.world.get("entities", ()) if e.get("kind") == "person"}
        connected = "connections" in self.world
        vis_map = _passage_components(scenes, self.world.get("connections", ())) if connected else {s: [s] for s in scenes}
        cut_frames = [sh["start_frame"] for sh in self.shots]
        held_poses: dict[str, dict] = {}
        conditioned_ids: set[str] = set()
        for shot, end_frame in zip(self.shots, cut_frames[1:] + [self.frame_count]):
            shot["end_frame"] = end_frame
            shot["visible_scene_ids"] = vis_map.get(shot["scene_id"], [shot["scene_id"]])
            used = {t["entity_id"] for t in shot.get("tracks", ())}
            hidden = set(shot.get("hidden_entity_ids") or ())
            if "identity_ids" in shot:
                active = set(shot.get("identity_ids") or ()) | used
                hidden.update(pid for pid in person_ids if pid not in active)
            hidden &= entities
            shot["hidden_entity_ids"] = sorted(hidden)
            if connected:
                shot["held_poses"] = {
                    eid: pose for eid, pose in held_poses.items() if eid not in used and eid not in hidden
                }
                for t in shot.get("tracks", ()):
                    end_pose = t["keys"][-1]
                    held_poses[t["entity_id"]] = {
                        "scene_id": shot["scene_id"],
                        "position": list(end_pose["position"]),
                        "yaw": float(end_pose.get("yaw", 0.0)),
                    }
            conditioned_ids.update(used)
            conditioned_ids.update(shot.get("identity_ids") or ())

        from .handoff import add_hand_contacts
        add_hand_contacts(self.shots, self.world["entities"], appearance=self.appearance)

        self.prop_colors = {}
        self.identity_colors = {}
        for ent in self.world.get("entities", ()):
            eid = ent["id"]
            if ent.get("kind") == "prop" and eid in conditioned_ids:
                c = resolve_identity_color(ent, self.appearance)
                if c:
                    self.prop_colors[eid] = c
                    self.identity_colors[eid] = c
            elif ent.get("kind") == "person":
                c = resolve_identity_color(ent, self.appearance)
                if c:
                    self.identity_colors[eid] = c

    def _entity_map(self) -> dict[str, dict]:
        return {e["id"]: e for e in self.world.get("entities", ())}

    def _shot_at(self, frame: int) -> dict:
        for shot in self.shots:
            if shot["start_frame"] <= frame < shot["end_frame"]:
                return shot
        return self.shots[-1]

    def _is_bouncy_ball(self, ent: dict) -> bool:
        """True for spherical bouncy sports/rubber balls (need true sphere shape + elastic restitution e~0.79!)."""
        if not ent or ent.get("kind") != "prop":
            return False
        eid = ent.get("id", "")
        if not _BALL_PROP_RE.search(eid):
            return False
        return any(str(p.get("shape", "")) == "sphere" for p in ent.get("parts") or ())

    def _is_vehicle(self, ent: dict) -> bool:
        """True for external motorized vehicles (bus, car, train, bike, etc.) that move on their own power."""
        if not ent or ent.get("kind") != "prop":
            return False
        eid = ent.get("id", "")
        if re.search(r"(?:^|_)(?:bus|coach|car|van|truck|taxi|bike|bicycle|scooter|motorcycle|boat|train|tram|subway|airplane|drone)(?:_|\d|$)", eid, re.I):
            return True
        sz = [float(v) for v in ent.get("size", (0.2, 0.2, 0.2))]
        return max(sz) >= 1.8

    def _is_wheeled_cart(self, ent: dict) -> bool:
        """True for wheeled push-carts/trolleys (need low rolling friction + low CoM + upright rolling stability!)."""
        if not ent or ent.get("kind") != "prop":
            return False
        eid = ent.get("id", "")
        if _CART_PROP_RE.search(eid):
            return True
        wheel_cnt = sum(1 for p in ent.get("parts") or () if re.search(r"(?:^|_)wheel", p.get("id", ""), re.I))
        return wheel_cnt >= 2

    def _is_dynamic_prop(self, ent: dict, tracked_ids: set[str], interactive_ids: set[str] | None = None) -> bool:
        eid = ent["id"]
        if ent.get("kind") != "prop":
            return False
        override = self.prop_dynamics.get(eid)
        if override == "static":
            return False
        if override in ("dynamic", "kinematic_guided"):
            return True
        # Heavy stationary furniture (piano, banquet table, display counter, bench, shelf, stall, etc.)
        # must remain rock-solid static unless explicitly tracked-moving (>0.12m), wheeled, attached, or released!
        if (
            eid not in self.attached_props
            and eid not in self.released_props
            and not self._is_wheeled_cart(ent)
            and not re.search(r"(?:^|_)(?:bus|coach|car|van|truck|taxi|bike|bicycle|scooter|motorcycle|boat|train)(?:_|\d|$)", eid, re.I)
        ):
            sz = [float(v) for v in ent.get("size", (0.2, 0.2, 0.2))]
            is_heavy_furn = max(sz) >= 1.15 or bool(_STATIC_FURNITURE_RE.search(eid))
            if is_heavy_furn:
                moves_in_tracks = False
                if eid in tracked_ids:
                    for sh in self.shots:
                        for tr in sh.get("tracks", ()):
                            if tr["entity_id"] == eid and len(tr.get("keys") or ()) >= 2:
                                ks = tr["keys"]
                                if any(math.dist(ks[0]["position"], k["position"]) > 0.12 for k in ks[1:]):
                                    moves_in_tracks = True
                                    break
                if not moves_in_tracks:
                    return False
        if (
            eid in tracked_ids
            or eid in self.attached_props
            or eid in self.released_props
            or eid in self.prop_colors
            or (interactive_ids is not None and eid in interactive_ids)
        ):
            return True
        return False

    def rebuild(self) -> None:
        """Compile full dynamic MJCF with gravity, implicitfast solver, person actuators, prop freejoints & weld constraints."""
        shot0 = self.shots[0]
        mood = _infer_mood(self.world, shot0, self.plan.get("look") or self.plan.get("prompt", ""))
        root_xml = ET.Element("mujoco", model="white_model_full_dynamics")

        ET.SubElement(root_xml, "compiler", angle="radian", autolimits="true", boundmass="0.08", boundinertia="0.008")
        ET.SubElement(
            root_xml,
            "option",
            gravity="0 0 -9.81",
            timestep=f"{TIMESTEP:.8f}",
            integrator="implicitfast",
            cone="pyramidal",
            iterations="50",
            noslip_iterations="4",
        )
        # Generous constraint/stack arena so dense multi-prop scenes never overflow mj_stackAlloc
        ET.SubElement(root_xml, "size", memory="128M")

        default_el = ET.SubElement(root_xml, "default")
        ET.SubElement(default_el, "geom", solref="0.015 1.0", solimp="0.9 0.96 0.002", friction="0.65 0.01 0.001", margin="0.002")
        ET.SubElement(default_el, "joint", damping="1.2", armature="0.02")

        vis = ET.SubElement(root_xml, "visual")
        ET.SubElement(vis, "global", offwidth=str(self.width), offheight=str(self.height), fovy="45")
        ET.SubElement(vis, "quality", shadowsize="0", offsamples="4")
        ET.SubElement(vis, "map", znear="0.01", zfar="100")
        # Clean, bright, shadowless matte white-model shading (no harsh sunlight, no dark muddy interiors)
        ET.SubElement(
            vis,
            "headlight",
            ambient="0.46 0.46 0.47",
            diffuse="0.46 0.46 0.46",
            specular="0.0 0.0 0.0",
        )

        asset = ET.SubElement(root_xml, "asset")
        ET.SubElement(
            asset,
            "texture",
            type="skybox",
            builtin="gradient",
            rgb1="0.86 0.88 0.91",
            rgb2="0.93 0.94 0.95",
            width="512",
            height="512",
        )

        worldbody = ET.SubElement(root_xml, "worldbody")
        actuator_el = ET.SubElement(root_xml, "actuator")
        equality_el = ET.SubElement(root_xml, "equality")
        contact_el = ET.SubElement(root_xml, "contact")

        ET.SubElement(worldbody, "camera", name="shot_cam", pos="0 -3 1.5", quat="0.7071 0.7071 0 0", fovy="45")
        ET.SubElement(
            worldbody,
            "light",
            name="soft_top_fill",
            directional="true",
            pos="4 -6 14",
            dir="-0.25 0.35 -0.90",
            diffuse="0.22 0.22 0.22",
            specular="0.0 0.0 0.0",
            castshadow="false",
        )
        ET.SubElement(
            worldbody,
            "light",
            name="soft_back_fill",
            directional="true",
            pos="-6 6 10",
            dir="0.45 -0.45 -0.77",
            diffuse="0.16 0.16 0.16",
            specular="0.0 0.0 0.0",
            castshadow="false",
        )

        # Ground safety plane: visible clay ground if no scene floor, invisible physical safety floor in connected scenes
        # so dynamic rigid bodies never fall into the void through gaps between procedural floor slabs.
        has_connections = isinstance(self.world.get("connections"), list)
        ET.SubElement(
            worldbody,
            "geom",
            name="__fallback_ground__",
            type="plane",
            pos="0 0 -0.002" if not has_connections else "0 0 -0.015",
            size="60 60 0.1",
            rgba="0.82 0.81 0.78 1" if not has_connections else "0 0 0 0",
            contype="1",
            conaffinity="6",
        )

        tracked_ids = {t["entity_id"] for sh in self.shots for t in sh.get("tracks", ())}
        interactive_ids = {
            ev["prop"] for sh in self.shots for ev in (sh.get("hand_contacts") or ()) if ev.get("prop")
        }
        geom_owner_by_name: dict[str, tuple[str, str]] = {}
        person_rig_meta: dict[str, dict[str, Any]] = {}
        dyn_prop_ids: list[str] = []

        for ent in self.world.get("entities", ()):
            eid = ent["id"]
            kind = ent.get("kind", "prop")
            is_person = kind == "person"
            is_dyn_prop = self._is_dynamic_prop(ent, tracked_ids, interactive_ids)
            is_ball = self._is_bouncy_ball(ent)
            is_cart = self._is_wheeled_cart(ent)
            tint_hex = self.identity_colors.get(eid) or self.prop_colors.get(eid) or (
                ent.get("color") if is_person else None
            )
            parts = ent.get("parts") or []
            if is_person and parts:
                part_ids_present = {p["id"] for p in parts}
                if "pelvis" in part_ids_present and "chest" in part_ids_present:
                    _canon_person = {
                        "pelvis", "chest", "neck", "head", "face", "jaw", "nose_bridge",
                        "abdomen", "ribcage",
                        "thigh_left", "shin_left", "foot_left", "calf_left",
                        "thigh_right", "shin_right", "foot_right", "calf_right",
                        "upper_arm_left", "forearm_left", "hand_left", "palm_left", "deltoid_left",
                        "upper_arm_right", "forearm_right", "hand_right", "palm_right", "deltoid_right",
                    }
                    # Drop unparented duplicate static statue overlays (upper_arm_r, paw_r, thigh_r, coat_*, cranium, etc.)
                    # that never articulate with MuJoCo joints and create ghost double-limbs when the rig moves!
                    kept_parts: list[dict[str, Any]] = []
                    for p in parts:
                        pid_c = p["id"]
                        par_c = p.get("parent_id")
                        if pid_c in _canon_person or (par_c in _canon_person and par_c is not None):
                            kept_parts.append(dict(p))
                    # Re-parent orphaned `neck` (parent_id=None) onto `chest` and snap snugly onto chest top
                    # so heads follow spine lean/twist and never float detached above shorter/seated torsos!
                    p_by_id_c = {p["id"]: p for p in kept_parts}
                    if "neck" in p_by_id_c:
                        nk_d = p_by_id_c["neck"]
                        if nk_d.get("parent_id") is None:
                            pelv_p = p_by_id_c["pelvis"].get("position", (0.0, 0.0, 0.0))
                            ch_p = p_by_id_c["chest"].get("position", (0.0, 0.0, 0.0))
                            nk_p = nk_d.get("position", (0.0, 0.0, 0.0))
                            nk_d["parent_id"] = "chest"
                            nk_d["position"] = [
                                float(nk_p[0]) - (float(pelv_p[0]) + float(ch_p[0])),
                                float(nk_p[1]) - (float(pelv_p[1]) + float(ch_p[1])),
                                float(nk_p[2]) - (float(pelv_p[2]) + float(ch_p[2])),
                            ]
                        if nk_d.get("parent_id") == "chest":
                            ch_hy = 0.5 * max(0.10, float(p_by_id_c["chest"]["size"][1]))
                            nk_hy = 0.5 * max(0.04, float(nk_d["size"][1]))
                            nk_pos = list(nk_d["position"])
                            nk_pos[1] = min(float(nk_pos[1]), ch_hy + 0.45 * nk_hy)
                            nk_d["position"] = nk_pos
                    # Clamp abnormally wide/deep bounding-box person proportions (prevents pancake torso / UFO heads!)
                    e_sz = ent.get("size") or [0.55, 1.72, 0.35]
                    p_h = max(0.85, float(e_sz[1]))
                    ent_w = max(0.10, float(e_sz[0]))
                    ent_d = max(0.10, float(e_sz[2]))
                    sx_fix = min(1.0, (0.38 * p_h) / ent_w)
                    sz_fix = min(1.0, (0.28 * p_h) / ent_d)
                    for p in kept_parts:
                        pos_c = list(p.get("position", (0.0, 0.0, 0.0)))
                        sz_c = list(p.get("size", (0.1, 0.1, 0.1)))
                        pos_c[0] = float(pos_c[0]) * sx_fix
                        pos_c[2] = float(pos_c[2]) * sz_fix
                        sz_c[0] = float(sz_c[0]) * sx_fix
                        sz_c[2] = float(sz_c[2]) * sz_fix
                        if p["id"] == "head":
                            h_iso = max(0.14, float(sz_c[1]))
                            sz_c[0] = min(float(sz_c[0]), 1.12 * h_iso)
                            sz_c[2] = min(float(sz_c[2]), 1.12 * h_iso)
                        p["position"] = pos_c
                        p["size"] = sz_c
                    # Clamp abnormally thick/tall pipe-like person necks relative to head width and height
                    if "neck" in p_by_id_c:
                        nk_d = p_by_id_c["neck"]
                        hd_d = p_by_id_c.get("head")
                        hd_w = float(hd_d["size"][0]) if hd_d else 0.24
                        hd_h = float(hd_d["size"][1]) if hd_d else 0.24
                        max_nw = min(0.085 * p_h, 0.52 * hd_w)
                        max_nh = 0.055 * p_h
                        nk_sz = list(nk_d["size"])
                        nk_sz[0] = min(float(nk_sz[0]), max_nw)
                        nk_sz[2] = min(float(nk_sz[2]), max_nw)
                        nk_sz[1] = min(float(nk_sz[1]), max_nh)
                        nk_d["size"] = nk_sz
                        if nk_d.get("parent_id") == "chest" and "chest" in p_by_id_c:
                            ch_hy = 0.5 * max(0.10, float(p_by_id_c["chest"]["size"][1]))
                            nk_hy = 0.5 * max(0.03, float(nk_sz[1]))
                            nk_pos = list(nk_d["position"])
                            nk_pos[1] = min(float(nk_pos[1]), ch_hy + 0.35 * nk_hy)
                            nk_d["position"] = nk_pos
                        if hd_d is not None and hd_d.get("parent_id") == "neck":
                            nk_hy = 0.5 * max(0.03, float(nk_sz[1]))
                            hd_pos = list(hd_d["position"])
                            hd_pos[1] = min(float(hd_pos[1]), nk_hy + 0.45 * hd_h)
                            hd_d["position"] = hd_pos
                    # Prevent authored legs/feet from starting sunk underground below local y=0 (causes 200kN frame-0 floor pops!)
                    if "pelvis" in p_by_id_c and "thigh_left" in p_by_id_c and "shin_left" in p_by_id_c and "foot_left" in p_by_id_c:
                        pelv_y = float(p_by_id_c["pelvis"]["position"][1])
                        th_y = float(p_by_id_c["thigh_left"]["position"][1])
                        sh_y = float(p_by_id_c["shin_left"]["position"][1])
                        ft_y = float(p_by_id_c["foot_left"]["position"][1])
                        ft_hy = 0.5 * float(p_by_id_c["foot_left"]["size"][1])
                        foot_bot = pelv_y + th_y + sh_y + ft_y - ft_hy
                        if foot_bot < -0.015:
                            pelv_pos = list(p_by_id_c["pelvis"]["position"])
                            pelv_pos[1] = pelv_y - foot_bot
                            p_by_id_c["pelvis"]["position"] = pelv_pos
                    parts = kept_parts
            elif not is_person and parts and re.search(r"bag|tote|purse|satchel|pouch|handbag|backpack", eid, re.I):
                # Sanitize absurdly tall/tilted rigid T-bar straps on tote/canvas bags (which look like mops/trolleys!)
                _strap_re = re.compile(r"strap|handle|loop|sling|cord|shoulder_pad", re.I)
                body_ps = [p for p in parts if not _strap_re.search(p.get("id", ""))]
                strap_ps = [p for p in parts if _strap_re.search(p.get("id", ""))]
                if body_ps and strap_ps:
                    bx0 = min(float(p["position"][0]) - 0.5 * float(p["size"][0]) for p in body_ps)
                    bx1 = max(float(p["position"][0]) + 0.5 * float(p["size"][0]) for p in body_ps)
                    by0 = min(float(p["position"][1]) - 0.5 * float(p["size"][1]) for p in body_ps)
                    by1 = max(float(p["position"][1]) + 0.5 * float(p["size"][1]) for p in body_ps)
                    bz0 = min(float(p["position"][2]) - 0.5 * float(p["size"][2]) for p in body_ps)
                    bz1 = max(float(p["position"][2]) + 0.5 * float(p["size"][2]) for p in body_ps)
                    body_h = max(0.10, by1 - by0)
                    body_w = max(0.10, bx1 - bx0)
                    body_d = max(0.05, bz1 - bz0)
                    bcx = 0.5 * (bx0 + bx1)
                    bcz = 0.5 * (bz0 + bz1)
                    strap_top = max(float(p["position"][1]) + 0.5 * float(p["size"][1]) for p in strap_ps)
                    strap_tilted = any(abs(float((p.get("rotation") or (0, 0, 0))[0])) > 0.12 for p in strap_ps)
                    if strap_top > by1 + max(0.24, 0.58 * body_h) or strap_tilted:
                        h_loop = min(0.16, 0.42 * body_h)
                        half_span = min(0.11, 0.30 * body_w)
                        z_off = 0.42 * body_d
                        sw, st = 0.022, 0.012
                        clean_handles = []
                        for s_lbl, z_sgn in (("front", -1.0), ("back", 1.0)):
                            hz = bcz + z_sgn * z_off
                            clean_handles.extend([
                                {
                                    "id": f"handle_{s_lbl}_l", "parent_id": None, "shape": "box",
                                    "position": [bcx - half_span, by1 + 0.5 * h_loop, hz],
                                    "size": [sw, h_loop, st], "rotation": [0.0, 0.0, 0.0],
                                },
                                {
                                    "id": f"handle_{s_lbl}_r", "parent_id": None, "shape": "box",
                                    "position": [bcx + half_span, by1 + 0.5 * h_loop, hz],
                                    "size": [sw, h_loop, st], "rotation": [0.0, 0.0, 0.0],
                                },
                                {
                                    "id": f"handle_{s_lbl}_top", "parent_id": None, "shape": "box",
                                    "position": [bcx, by1 + h_loop, hz],
                                    "size": [2.0 * half_span + sw, sw, st], "rotation": [0.0, 0.0, 0.0],
                                },
                            ])
                        parts = [dict(p) for p in body_ps] + clean_handles
                        # Keep entity bbox height consistent with compacted clean handles so auto-carry recognizes it!
                        if isinstance(ent.get("size"), list) and len(ent["size"]) >= 2:
                            ent["size"][1] = round(min(float(ent["size"][1]), body_h + h_loop + sw), 3)
            framed = any(re.search(r"jamb|mullion|window[_ -]?frame", p["id"], re.I) for p in parts)

            pos_mj = w2m_pos(ent["position"])
            quat_mj = _yaw_to_quat_mj(float(ent.get("yaw", 0.0)))

            if is_person:
                # Upright 4-DOF dynamic root (px, py, pz, pyaw) at world origin so qpos == exact MuJoCo world coords!
                body_el = ET.SubElement(worldbody, "body", name=f"ent__{eid}", pos="0 0 0", quat="1 0 0 0")
                ET.SubElement(body_el, "joint", name=f"px__{eid}", type="slide", axis="1 0 0", damping="10", armature="0.4")
                ET.SubElement(body_el, "joint", name=f"py__{eid}", type="slide", axis="0 1 0", damping="10", armature="0.4")
                ET.SubElement(body_el, "joint", name=f"pz__{eid}", type="slide", axis="0 0 1", damping="12", armature="0.4")
                ET.SubElement(body_el, "joint", name=f"pyaw__{eid}", type="hinge", axis="0 0 1", damping="4", armature="0.2")

                ET.SubElement(
                    actuator_el, "position", name=f"act_px__{eid}", joint=f"px__{eid}",
                    kp=f"{_ROOT_XY_KP}", kv=f"{_ROOT_XY_KV}", forcerange=f"{-_ROOT_XY_FORCE} {_ROOT_XY_FORCE}",
                )
                ET.SubElement(
                    actuator_el, "position", name=f"act_py__{eid}", joint=f"py__{eid}",
                    kp=f"{_ROOT_XY_KP}", kv=f"{_ROOT_XY_KV}", forcerange=f"{-_ROOT_XY_FORCE} {_ROOT_XY_FORCE}",
                )
                ET.SubElement(
                    actuator_el, "position", name=f"act_pz__{eid}", joint=f"pz__{eid}",
                    kp=f"{_ROOT_Z_KP}", kv=f"{_ROOT_Z_KV}", forcerange=f"{_ROOT_Z_FORCE_DOWN} {_ROOT_Z_FORCE_UP}",
                )
                ET.SubElement(
                    actuator_el, "position", name=f"act_pyaw__{eid}", joint=f"pyaw__{eid}",
                    kp=f"{_ROOT_YAW_KP}", kv=f"{_ROOT_YAW_KV}", forcerange=f"{-_ROOT_YAW_FORCE} {_ROOT_YAW_FORCE}",
                )
                person_rig_meta[eid] = {
                    "parts": {p["id"]: p for p in parts},
                    "joints": {},
                    "actuators": {},
                    "rest_arm_quats": {},
                    "bodies": [f"ent__{eid}"],
                }
            elif is_dyn_prop:
                # True 6-DOF rigid body + paired mocap target + toggleable compliant weld constraint!
                body_el = ET.SubElement(worldbody, "body", name=f"ent__{eid}", pos=_fmt_vec(pos_mj), quat=_fmt_vec(quat_mj))
                ET.SubElement(body_el, "freejoint", name=f"free__{eid}")
                ET.SubElement(worldbody, "body", name=f"mc__{eid}", mocap="true", pos=_fmt_vec(pos_mj), quat=_fmt_vec(quat_mj))
                ET.SubElement(
                    equality_el,
                    "weld",
                    name=f"weld__{eid}",
                    body1=f"mc__{eid}",
                    body2=f"ent__{eid}",
                    active="false",
                    solref="0.020 1.0" if is_cart else "0.032 1.0",
                    solimp="0.85 0.95 0.004" if is_cart else "0.72 0.90 0.008",
                )
                dyn_prop_ids.append(eid)
            else:
                body_el = ET.SubElement(worldbody, "body", name=f"ent__{eid}", pos=_fmt_vec(pos_mj), quat=_fmt_vec(quat_mj))

            by_parent: dict[str | None, list[dict]] = {}
            for p in parts:
                by_parent.setdefault(p.get("parent_id"), []).append(p)
            bear_head_on = is_person and use_bear_head()

            def emit_parts(parent_el: ET.Element, parent_id: str | None) -> None:
                for p in by_parent.get(parent_id, ()):
                    pid = p["id"]
                    pid_l = pid.lower()
                    # Skip spurious procedural trophy/vase decorations (sg_base_ring, sg_finial, etc.) glued onto round balls!
                    if is_ball and pid_l.startswith("sg_"):
                        continue
                    # In bear-head mode, replace human face/hair/ear/jaw sub-parts with sculpted clay bear head features!
                    if bear_head_on and (parent_id == "head" or bool(_HUMAN_HEAD_DETAIL_RE.search(pid_l))):
                        continue
                    lpos_mj = w2m_pos(p.get("position", (0, 0, 0)))
                    rx, ry, rz = (float(v) for v in p.get("rotation", (0, 0, 0)))
                    rmat_w = _euler_xyz_world(rx, ry, rz)
                    rmat_mj = _R_Y2Z @ rmat_w @ _R_Z2Y
                    lquat_mj = _mat_to_quat_wxyz(rmat_mj)
                    rgba = _part_rgba(p, ent, tint_hex, framed)
                    specs = _geom_spec_for_part(p)

                    visual_only = rgba[3] < 0.85 or bool(_VISUAL_ONLY_PART_RE.search(pid_l))
                    if is_person:
                        # Only the 15 canonical articulated limbs participate in rigid-body collisions;
                        # sculpted cosmetic overlays (hair, collars, buttons, duplicate *_l/*_r limb shells,
                        # fingers, facial features) stay visual-only so they never snag or double-collide!
                        _core_person_parts = (
                            "pelvis", "chest", "head", "thigh_left", "thigh_right",
                            "shin_left", "shin_right", "foot_left", "foot_right",
                            "upper_arm_left", "upper_arm_right", "forearm_left", "forearm_right",
                            "hand_left", "hand_right",
                        )
                        visual_only = pid not in _core_person_parts
                    elif not is_dyn_prop and (eid.endswith("_shell") or kind == "architecture" or re.search(r"door|passage|window|arch|portal", eid, re.I)):
                        # Purely decorative thin wall moldings/trim strips on room shells (often generated
                        # continuously across door openings) and phantom procedural doorstop rebates stay visual-only!
                        if (
                            re.search(r"chair_rail|baseboard|cornice|crown|molding|moulding|wainscot|dado|skirting|jamb_rebate|jamb_backstop|frame_stop", pid_l, re.I)
                            and min(float(v) for v in p["size"]) <= 0.14
                        ):
                            visual_only = True

                    # Collision bitmasking:
                    # bit 0 (1): static architecture/furniture
                    # bit 1 (2): person body/legs/feet (collides with arch + people + props)
                    # bit 2 (4): dynamic props (collides with arch + person torso/legs + other props)
                    # bit 3 (8): person hands/forearms (collides with arch/tables, won't explode gripped prop)
                    friction_str = "0.65 0.01 0.001"
                    geom_mass = "0.35"
                    extra_geom_attrs: dict[str, str] = {}
                    if visual_only:
                        ctype, caff = "0", "0"
                        geom_mass = "0.02"
                    elif is_person:
                        if pid in ("hand_left", "hand_right", "forearm_left", "forearm_right"):
                            ctype, caff = "8", "1"
                            geom_mass = "0.45"
                        elif pid in ("foot_left", "foot_right"):
                            ctype, caff = "2", "7"
                            friction_str = "0.005 0.001 0.001"
                            geom_mass = "0.9"
                        elif pid in ("pelvis", "chest"):
                            ctype, caff = "2", "7"
                            friction_str = "0.35 0.01 0.001"
                            geom_mass = "6.5"
                        else:
                            ctype, caff = "2", "7"
                            friction_str = "0.30 0.01 0.001"
                            geom_mass = "1.4"
                    elif is_dyn_prop:
                        ctype, caff = "4", "7"
                        if is_ball:
                            # Calibrated real inflated sports ball restitution (e ~ 0.79, smooth rolling!)
                            friction_str = "0.65 0.002 0.0005"
                            geom_mass = "0.62"
                            extra_geom_attrs = {
                                "solref": "-15000 -18",
                                "solimp": "0.95 0.99 0.001",
                                "priority": "1",
                            }
                        elif is_cart:
                            # Low rolling wheel friction + low center of gravity so rolling carts glide upright!
                            friction_str = "0.03 0.001 0.0003"
                            if re.search(r"wheel|caster|bottom|base|bed|fork", pid_l, re.I):
                                geom_mass = "2.2"
                            else:
                                geom_mass = "0.10"
                        else:
                            friction_str = "0.75 0.015 0.002"
                            geom_mass = "0.25"
                    else:
                        # Low street curbs / thresholds / terrain trim (<= 24cm tall on terrain/floor entities):
                        # MuJoCo collides when (c1&a2)|(c2&a1)!=0, so ctype=16,caff=4 collides ONLY with props (ctype=4),
                        # letting walking feet (ctype=2,caff=7) step smoothly over 10-20cm street curbs without shin-tripping!
                        st_ent = (ent.get("structure_type") or "").lower()
                        is_low_curb = (
                            (st_ent in ("terrain", "floor") or bool(re.search(r"ground|road|alley|street|sidewalk|courtyard", eid, re.I)))
                            and bool(re.search(r"curb|kerb|gutter|threshold|sill|step|trim|edging|border", pid_l, re.I))
                            and float(p["size"][1]) <= 0.24
                        )
                        ctype = "16" if is_low_curb else "1"
                        caff = "4" if is_low_curb else "6"
                        friction_str = "0.75 0.01 0.001"

                    needs_body = (
                        is_person and (pid in _ARTICULATED_PERSON_JOINTS or pid in ("hand_left", "hand_right", "chest", "head"))
                    ) or bool(by_parent.get(pid))

                    if needs_body:
                        bname = f"p__{eid}__{pid}"
                        part_body = ET.SubElement(
                            parent_el, "body", name=bname, pos=_fmt_vec(lpos_mj), quat=_fmt_vec(lquat_mj),
                        )
                        if is_person:
                            person_rig_meta[eid]["bodies"].append(bname)
                        if is_person and pid in _ARTICULATED_PERSON_JOINTS:
                            half_h = 0.5 * max(0.02, float(p["size"][1]))
                            if pid == "pelvis":
                                jname = f"j__{eid}__{pid}"
                                aname = f"a__{eid}__{pid}"
                                ET.SubElement(part_body, "joint", name=jname, type="slide", axis="0 0 1", range="-0.55 0.25", damping="10", armature="0.08")
                                ET.SubElement(actuator_el, "position", name=aname, joint=jname, kp="850", kv="85", forcerange="-400 400")
                                person_rig_meta[eid]["joints"][pid] = (jname, "slide")
                                person_rig_meta[eid]["actuators"][pid] = aname
                            elif pid == "chest":
                                # 2-DOF waist/spine hinge with restrained anatomical range (prevents unnatural duck-butt kinks!)
                                jp, jy = f"j__{eid}__chest__pitch", f"j__{eid}__chest__yaw"
                                ap, ay = f"a__{eid}__chest__pitch", f"a__{eid}__chest__yaw"
                                ET.SubElement(part_body, "joint", name=jp, type="hinge", axis="1 0 0", pos=f"0 0 {-half_h:.5f}", range="-0.20 0.36", damping="5.0", armature="0.05")
                                ET.SubElement(part_body, "joint", name=jy, type="hinge", axis="0 0 1", pos=f"0 0 {-half_h:.5f}", range="-0.40 0.40", damping="4.0", armature="0.04")
                                ET.SubElement(actuator_el, "position", name=ap, joint=jp, kp="460", kv="46", forcerange="-240 240")
                                ET.SubElement(actuator_el, "position", name=ay, joint=jy, kp="280", kv="30", forcerange="-150 150")
                                person_rig_meta[eid]["joints"][pid] = ((jp, jy), "hinge2")
                                person_rig_meta[eid]["actuators"][pid] = (ap, ay)
                            elif pid == "head":
                                # 2-DOF neck hinge with restrained natural gaze limits
                                jp, jy = f"j__{eid}__head__pitch", f"j__{eid}__head__yaw"
                                ap, ay = f"a__{eid}__head__pitch", f"a__{eid}__head__yaw"
                                ET.SubElement(part_body, "joint", name=jp, type="hinge", axis="1 0 0", pos=f"0 0 {-half_h:.5f}", range="-0.26 0.32", damping="1.8", armature="0.02")
                                ET.SubElement(part_body, "joint", name=jy, type="hinge", axis="0 0 1", pos=f"0 0 {-half_h:.5f}", range="-0.52 0.52", damping="1.8", armature="0.02")
                                ET.SubElement(actuator_el, "position", name=ap, joint=jp, kp="100", kv="14", forcerange="-60 60")
                                ET.SubElement(actuator_el, "position", name=ay, joint=jy, kp="100", kv="14", forcerange="-60 60")
                                person_rig_meta[eid]["joints"][pid] = ((jp, jy), "hinge2")
                                person_rig_meta[eid]["actuators"][pid] = (ap, ay)
                            elif pid in ("upper_arm_left", "upper_arm_right"):
                                # 3 orthogonal 1-DOF hinges (X, Y, Z) at shoulder pivot so native MuJoCo <position> actuators drive full 3-DOF arms!
                                part_body.set("quat", "1 0 0 0")
                                pivot_local = np.array([0.0, 0.0, half_h], dtype=np.float64)
                                joint_in_parent = lpos_mj + rmat_mj @ pivot_local
                                neutral_pos = joint_in_parent - pivot_local
                                part_body.set("pos", _fmt_vec(neutral_pos))
                                jnames, anames = [], []
                                for ax_lbl, ax_vec in (("x", "1 0 0"), ("y", "0 1 0"), ("z", "0 0 1")):
                                    jn = f"j__{eid}__{pid}__{ax_lbl}"
                                    an = f"a__{eid}__{pid}__{ax_lbl}"
                                    ET.SubElement(part_body, "joint", name=jn, type="hinge", axis=ax_vec, pos=f"0 0 {half_h:.5f}", damping="2.4", armature="0.03")
                                    ET.SubElement(actuator_el, "position", name=an, joint=jn, kp="360", kv="32", forcerange="-180 180")
                                    jnames.append(jn)
                                    anames.append(an)
                                person_rig_meta[eid]["joints"][pid] = (tuple(jnames), "euler3")
                                person_rig_meta[eid]["actuators"][pid] = tuple(anames)
                                person_rig_meta[eid]["rest_arm_quats"][pid] = lquat_mj
                            else:
                                jname = f"j__{eid}__{pid}"
                                aname = f"a__{eid}__{pid}"
                                is_leg = pid.startswith(("thigh_", "shin_"))
                                ET.SubElement(part_body, "joint", name=jname, type="hinge", axis="1 0 0", pos=f"0 0 {half_h:.5f}", damping="3.5" if is_leg else "2.6", armature="0.05" if is_leg else "0.03")
                                ET.SubElement(
                                    actuator_el, "position", name=aname, joint=jname,
                                    kp="950" if is_leg else "360",
                                    kv="55" if is_leg else "32",
                                    forcerange="-480 480" if is_leg else "-180 180",
                                )
                                person_rig_meta[eid]["joints"][pid] = (jname, "hinge")
                                person_rig_meta[eid]["actuators"][pid] = aname
                        for gi, (gtype, gsize, goff) in enumerate(specs):
                            gname = f"g__{eid}__{pid}" if gi == 0 else f"g__{eid}__{pid}__{gi}"
                            if gtype == "capsule_ft":
                                p0_l, p1_l = goff
                                ft_str = f"{_fmt_vec(p0_l)} {_fmt_vec(p1_l)}"
                                ET.SubElement(
                                    part_body, "geom", name=gname, type="capsule", fromto=ft_str,
                                    size=gsize, rgba=_fmt_vec(rgba), contype=ctype, conaffinity=caff,
                                    friction=friction_str, mass=geom_mass, **extra_geom_attrs,
                                )
                            else:
                                ET.SubElement(
                                    part_body, "geom", name=gname, type=gtype, pos=_fmt_vec(goff),
                                    size=gsize, rgba=_fmt_vec(rgba), contype=ctype, conaffinity=caff,
                                    friction=friction_str, mass=geom_mass, **extra_geom_attrs,
                                )
                            geom_owner_by_name[gname] = (eid, pid)
                        if is_person and pid == "head":
                            # High-contrast front-only face & gaze orientation markers (visual-only -> zero physics change!)
                            # Local MuJoCo frame of head: +X=right, -Y=forward(face/gaze), +Z=up.
                            # Back (+Y) remains pure solid identity color so front/profile/rear polarity is unmistakable.
                            hsx, hsy, hsz = (max(0.08, float(v)) for v in p.get("size", (0.24, 0.24, 0.24)))
                            rx = max(0.095, min(0.145, 0.5 * hsx))
                            ry = max(0.095, min(0.140, 0.5 * hsz))
                            rz = max(0.095, min(0.140, 0.5 * hsy))
                            face_ivory = (0.96, 0.94, 0.89, 1.0)
                            snout_ivory = (0.99, 0.98, 0.94, 1.0)
                            ear_ivory = (0.96, 0.93, 0.87, 1.0)
                            eye_white = (0.99, 0.99, 0.99, 1.0)
                            jet_black = (0.04, 0.04, 0.05, 1.0)
                            brow_dark = (0.09, 0.09, 0.11, 1.0)
                            if bear_head_on:
                                head_geoms = [
                                    # Round outer bear ears (solid actor color) + FRONT-ONLY ivory inner ear cups
                                    ("bear_ear_l", (-0.78 * rx, 0.08 * ry, 0.84 * rz), (0.42 * rx, 0.22 * ry, 0.42 * rz), rgba),
                                    ("bear_ear_r", (0.78 * rx, 0.08 * ry, 0.84 * rz), (0.42 * rx, 0.22 * ry, 0.42 * rz), rgba),
                                    ("bear_ear_in_l", (-0.78 * rx, -0.09 * ry, 0.82 * rz), (0.26 * rx, 0.11 * ry, 0.26 * rz), ear_ivory),
                                    ("bear_ear_in_r", (0.78 * rx, -0.09 * ry, 0.82 * rz), (0.26 * rx, 0.11 * ry, 0.26 * rz), ear_ivory),
                                    # Full bear cheeks (solid actor color)
                                    ("bear_cheek_l", (-0.56 * rx, -0.52 * ry, -0.22 * rz), (0.34 * rx, 0.28 * ry, 0.28 * rz), rgba),
                                    ("bear_cheek_r", (0.56 * rx, -0.52 * ry, -0.22 * rz), (0.34 * rx, 0.28 * ry, 0.28 * rz), rgba),
                                    # FRONT-ONLY high-contrast ivory face plate + boldly protruding ivory snout
                                    ("bear_face_mask", (0.0, -0.72 * ry, 0.02 * rz), (0.64 * rx, 0.34 * ry, 0.62 * rz), face_ivory),
                                    ("bear_snout", (0.0, -0.98 * ry, -0.20 * rz), (0.50 * rx, 0.50 * ry, 0.38 * rz), snout_ivory),
                                    # Bold jet-black button nose at snout tip + dark mouth bar
                                    ("bear_nose", (0.0, -1.44 * ry, -0.08 * rz), (0.25 * rx, 0.17 * ry, 0.19 * rz), jet_black),
                                    ("bear_mouth", (0.0, -1.30 * ry, -0.34 * rz), (0.22 * rx, 0.10 * ry, 0.06 * rz), brow_dark),
                                    # High-contrast white eye sclera + jet-black pupils + dark brow bars (unmistakable gaze)
                                    ("bear_eye_w_l", (-0.36 * rx, -0.93 * ry, 0.24 * rz), (0.17 * rx, 0.10 * ry, 0.18 * rz), eye_white),
                                    ("bear_eye_w_r", (0.36 * rx, -0.93 * ry, 0.24 * rz), (0.17 * rx, 0.10 * ry, 0.18 * rz), eye_white),
                                    ("bear_eye_l", (-0.36 * rx, -1.02 * ry, 0.24 * rz), (0.11 * rx, 0.07 * ry, 0.12 * rz), jet_black),
                                    ("bear_eye_r", (0.36 * rx, -1.02 * ry, 0.24 * rz), (0.11 * rx, 0.07 * ry, 0.12 * rz), jet_black),
                                    ("bear_brow_l", (-0.36 * rx, -0.92 * ry, 0.45 * rz), (0.19 * rx, 0.08 * ry, 0.06 * rz), brow_dark),
                                    ("bear_brow_r", (0.36 * rx, -0.92 * ry, 0.45 * rz), (0.19 * rx, 0.08 * ry, 0.06 * rz), brow_dark),
                                ]
                            else:
                                head_geoms = [
                                    ("face_front_mask", (0.0, -0.74 * ry, 0.0), (0.64 * rx, 0.34 * ry, 0.68 * rz), face_ivory),
                                    ("face_nose", (0.0, -1.16 * ry, -0.04 * rz), (0.16 * rx, 0.22 * ry, 0.22 * rz), snout_ivory),
                                    ("face_eye_l", (-0.34 * rx, -1.02 * ry, 0.20 * rz), (0.12 * rx, 0.08 * ry, 0.10 * rz), jet_black),
                                    ("face_eye_r", (0.34 * rx, -1.02 * ry, 0.20 * rz), (0.12 * rx, 0.08 * ry, 0.10 * rz), jet_black),
                                    ("face_brow_l", (-0.34 * rx, -0.98 * ry, 0.38 * rz), (0.18 * rx, 0.08 * ry, 0.06 * rz), brow_dark),
                                    ("face_brow_r", (0.34 * rx, -0.98 * ry, 0.38 * rz), (0.18 * rx, 0.08 * ry, 0.06 * rz), brow_dark),
                                ]
                            for b_pid, b_pos, b_sz, b_rgba in head_geoms:
                                bg_name = f"g__{eid}__{b_pid}"
                                ET.SubElement(
                                    part_body, "geom", name=bg_name, type="ellipsoid",
                                    pos=_fmt_vec(b_pos), size=_fmt_vec(b_sz), rgba=_fmt_vec(b_rgba),
                                    contype="0", conaffinity="0", mass="0.005",
                                )
                                geom_owner_by_name[bg_name] = (eid, b_pid)
                        elif is_person and pid == "chest":
                            # FRONT-ONLY matte ivory chest plastron so torso facing direction stays unmistakable
                            # even in distant shots or when the head is cropped at the top of frame.
                            csx, csy, csz = (max(0.10, float(v)) for v in p.get("size", (0.36, 0.44, 0.22)))
                            cx, cy, cz = 0.5 * csx, 0.5 * csz, 0.5 * csy
                            bg_name = f"g__{eid}__front_chest_mark"
                            ET.SubElement(
                                part_body, "geom", name=bg_name, type="ellipsoid",
                                pos=_fmt_vec((0.0, -0.84 * cy, -0.02 * cz)),
                                size=_fmt_vec((0.50 * cx, 0.24 * cy, 0.54 * cz)),
                                rgba=_fmt_vec((0.95, 0.93, 0.88, 1.0)),
                                contype="0", conaffinity="0", mass="0.005",
                            )
                            geom_owner_by_name[bg_name] = (eid, "front_chest_mark")
                        emit_parts(part_body, pid)
                    else:
                        for gi, (gtype, gsize, goff) in enumerate(specs):
                            gname = f"g__{eid}__{pid}" if gi == 0 else f"g__{eid}__{pid}__{gi}"
                            if gtype == "capsule_ft":
                                p0_l, p1_l = goff
                                w0 = lpos_mj + rmat_mj @ np.array(p0_l, dtype=np.float64)
                                w1 = lpos_mj + rmat_mj @ np.array(p1_l, dtype=np.float64)
                                ft_str = f"{_fmt_vec(w0)} {_fmt_vec(w1)}"
                                ET.SubElement(
                                    parent_el, "geom", name=gname, type="capsule", fromto=ft_str,
                                    size=gsize, rgba=_fmt_vec(rgba), contype=ctype, conaffinity=caff,
                                    friction=friction_str, mass=geom_mass, **extra_geom_attrs,
                                )
                            else:
                                off_rot = lpos_mj + rmat_mj @ np.array(goff, dtype=np.float64)
                                ET.SubElement(
                                    parent_el, "geom", name=gname, type=gtype, pos=_fmt_vec(off_rot),
                                    quat=_fmt_vec(lquat_mj), size=gsize, rgba=_fmt_vec(rgba),
                                    contype=ctype, conaffinity=caff, friction=friction_str, mass=geom_mass,
                                    **extra_geom_attrs,
                                )
                            geom_owner_by_name[gname] = (eid, pid)

            emit_parts(body_el, None)

        # Exclude internal self-collisions within each person's own skeleton (all inter-entity collisions remain 100% active!)
        for eid, meta in person_rig_meta.items():
            bodies = meta["bodies"]
            for i in range(len(bodies)):
                for j in range(i + 1, len(bodies)):
                    ET.SubElement(contact_el, "exclude", body1=bodies[i], body2=bodies[j])

        # Real Newtonian body-to-body <weld> constraints for attached/carried props (one weld per unique carrier
        # so multi-person handoffs transfer cleanly from giver to receiver under Newton's 3rd law!).
        carry_weld_pairs: dict[str, list[str]] = {}
        for prop_id, raw_att in self.attached_props.items():
            if prop_id not in dyn_prop_ids:
                continue
            segs = raw_att if isinstance(raw_att, list) else [raw_att]
            seen_carriers: set[str] = set()
            for att in segs:
                if not isinstance(att, dict):
                    continue
                carrier = att.get("person_id", "")
                if carrier not in person_rig_meta or carrier in seen_carriers:
                    continue
                seen_carriers.add(carrier)
                rel_p = [float(att["lat"]), -float(att["fwd"]), float(att["rel_y"])]
                rel_q = _yaw_to_quat_mj(float(att.get("yaw_offset", 0.0)))
                ET.SubElement(
                    equality_el,
                    "weld",
                    name=f"carry__{prop_id}__{carrier}",
                    body1=f"ent__{carrier}",
                    body2=f"ent__{prop_id}",
                    relpose=f"{_fmt_vec(rel_p)} {_fmt_vec(rel_q)}",
                    active="false",
                    solref="0.025 1.0",
                    solimp="0.82 0.94 0.004",
                )
                carry_weld_pairs.setdefault(prop_id, []).append(carrier)
                if att.get("mode") == "shoulder_bag":
                    for b_arm in (
                        f"p__{carrier}__upper_arm_left", f"p__{carrier}__upper_arm_right",
                        f"p__{carrier}__chest", f"p__{carrier}__pelvis",
                        f"p__{carrier}__thigh_left", f"p__{carrier}__thigh_right",
                    ):
                        if b_arm in person_rig_meta[carrier]["bodies"]:
                            ET.SubElement(contact_el, "exclude", body1=b_arm, body2=f"ent__{prop_id}")

        xml_str = ET.tostring(root_xml, encoding="unicode")
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self._orig_geom_alpha = self.model.geom_rgba[:, 3].copy()
        # Pin metric near/far clip planes independent of model.stat.extent
        extent = max(1.0, float(self.model.stat.extent))
        self.model.vis.map.znear = 0.08 / extent
        self.model.vis.map.zfar = max(200.0, 3.0 * extent) / extent

        self.data = mujoco.MjData(self.model)
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "shot_cam")

        self.geom_to_owner = {}
        for gname, owner in geom_owner_by_name.items():
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid >= 0:
                self.geom_to_owner[gid] = owner

        # Map dynamic 6-DOF props (freejoint + mocap body + equality welds) and add calm velocity damping
        self.dynamic_props = {}
        for eid in dyn_prop_ids:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"free__{eid}")
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"ent__{eid}")
            mc_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"mc__{eid}")
            eq_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, f"weld__{eid}")
            if jid >= 0 and bid >= 0 and mc_bid >= 0 and eq_id >= 0:
                qadr = int(self.model.jnt_qposadr[jid])
                vadr = int(self.model.jnt_dofadr[jid])
                mc_id = int(self.model.body_mocapid[mc_bid])
                self.model.dof_damping[vadr : vadr + 3] = 0.65
                self.model.dof_damping[vadr + 3 : vadr + 6] = 0.45
                carry_by_p: dict[str, int] = {}
                for carrier in carry_weld_pairs.get(eid, ()):
                    ceq = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, f"carry__{eid}__{carrier}")
                    if ceq >= 0:
                        carry_by_p[carrier] = ceq
                self.dynamic_props[eid] = {
                    "qadr": qadr,
                    "vadr": vadr,
                    "bid": bid,
                    "mc_id": mc_id,
                    "eq_id": eq_id,
                    "carry_eq_by_person": carry_by_p,
                }

        # Map articulated dynamic person rigs (root slide/hinge joints + actuators + limb joints/actuators)
        self.person_rigs = {}
        ent_map = self._entity_map()
        for eid, meta in person_rig_meta.items():
            root_q: dict[str, int] = {}
            root_v: dict[str, int] = {}
            root_a: dict[str, int] = {}
            for key in ("px", "py", "pz", "pyaw"):
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{key}__{eid}")
                aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{key}__{eid}")
                root_q[key] = int(self.model.jnt_qposadr[jid])
                root_v[key] = int(self.model.jnt_dofadr[jid])
                root_a[key] = aid

            qadrs: dict[str, tuple[Any, str]] = {}
            vadrs: dict[str, Any] = {}
            act_ids: dict[str, Any] = {}
            for pid, (jinfo, jtype) in meta["joints"].items():
                if jtype in ("euler3", "hinge2"):
                    jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn in jinfo]
                    qadrs[pid] = (tuple(int(self.model.jnt_qposadr[j]) for j in jids), jtype)
                    vadrs[pid] = tuple(int(self.model.jnt_dofadr[j]) for j in jids)
                    act_ids[pid] = tuple(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, an) for an in meta["actuators"][pid])
                else:
                    jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jinfo)
                    qadrs[pid] = (int(self.model.jnt_qposadr[jid]), jtype)
                    vadrs[pid] = int(self.model.jnt_dofadr[jid])
                    act_ids[pid] = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, meta["actuators"][pid])

            bids: dict[str, int] = {"root": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"ent__{eid}")}
            for pid in (
                "pelvis", "chest", "head",
                "thigh_left", "thigh_right", "shin_left", "shin_right", "foot_left", "foot_right",
                "upper_arm_left", "upper_arm_right", "forearm_left", "forearm_right", "hand_left", "hand_right",
            ):
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"p__{eid}__{pid}")
                if bid >= 0:
                    bids[pid] = bid

            total_mass = 0.0
            for bname in meta["bodies"]:
                mbid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
                if mbid >= 0:
                    total_mass += float(self.model.body_mass[mbid])

            ent = ent_map[eid]
            self.person_rigs[eid] = {
                "entity": ent,
                "height": max(1.0, float(ent["size"][1])),
                "mass": max(5.0, total_mass),
                "parts": meta["parts"],
                "root_q": root_q,
                "root_v": root_v,
                "root_a": root_a,
                "qadrs": qadrs,
                "vadrs": vadrs,
                "act_ids": act_ids,
                "bids": bids,
                "rest_arm_quats": meta["rest_arm_quats"],
            }

        self._support_below_cache.clear()
        self._sim_dirty = True
        self._set_kinematic_pose_at(0)

    # ------------------------------------------------------------------
    # Kinematic Target Evaluation & Analytical 2-Link Arm IK (feeds PD Actuators!)
    # ------------------------------------------------------------------

    def _motion_state(self, keys: list[dict], frame: int, person_height: float = 1.70) -> tuple[float, float, float]:
        """Return (speed_mps, arc_m, monotonic_stride_cycles) with speed-adaptive stride length."""
        if not keys or len(keys) < 2:
            return 0.0, 0.0, 0.0
        if frame <= keys[0]["frame"]:
            return 0.0, 0.0, 0.0
        arc = 0.0
        cycles = 0.0
        h = max(1.2, float(person_height))
        for i in range(len(keys) - 1):
            a, b = keys[i], keys[i + 1]
            seg = math.hypot(b["position"][0] - a["position"][0], b["position"][2] - a["position"][2])
            dt = (b["frame"] - a["frame"]) / self.fps
            seg_spd = (seg / dt) if (dt > 0 and seg >= 0.06) else 0.0
            # Adaptive stride per segment -> slow strolls take visibly shorter distinct steps, strictly monotonic!
            seg_stride = max(0.38, min(0.74, 0.34 + 0.44 * seg_spd)) * h
            if frame >= b["frame"]:
                if seg >= 0.06:
                    arc += seg
                    cycles += seg / max(0.32, seg_stride)
                continue
            if frame >= a["frame"] and dt > 0:
                w = (frame - a["frame"]) / (b["frame"] - a["frame"])
                if seg >= 0.06:
                    arc += w * seg
                    cycles += (w * seg) / max(0.32, seg_stride)
                spd = seg_spd
                prev_static = True if i == 0 else math.hypot(
                    a["position"][0] - keys[i - 1]["position"][0], a["position"][2] - keys[i - 1]["position"][2]
                ) < 0.08
                next_static = True if i + 2 >= len(keys) else math.hypot(
                    keys[i + 2]["position"][0] - b["position"][0], keys[i + 2]["position"][2] - b["position"][2]
                ) < 0.08
                if prev_static and frame - a["frame"] < 10:
                    spd *= _smoothstep(frame, a["frame"], a["frame"] + 10)
                if next_static and b["frame"] - frame < 10:
                    spd *= _smoothstep(b["frame"] - frame, 0, 10)
                return spd, arc, cycles
        return 0.0, arc, cycles

    def _prop_grip_target_mj(
        self, person_id: str, side: str, prop_id: str, use_both: bool, shoulder: np.ndarray, actor_mat: np.ndarray
    ) -> np.ndarray | None:
        """Compute exact 3D grasp point on prop handle/rim or live geom AABB surface in MuJoCo Z-up coords."""
        side_sign = -1.0 if side == "left" else 1.0
        side_dir = actor_mat @ np.array([side_sign, 0.0, 0.0], dtype=np.float64)

        # 1. Collect all live collision/visual geoms of prop_id and check for explicit handles/rims/grips!
        all_pts_lo: list[np.ndarray] = []
        all_pts_hi: list[np.ndarray] = []
        handle_geoms: list[tuple[str, np.ndarray]] = []
        for gid, (eid, part_name) in self.geom_to_owner.items():
            if eid != prop_id:
                continue
            gpos = self.data.geom_xpos[gid].copy()
            gmat = self.data.geom_xmat[gid].reshape(3, 3)
            gtype = int(self.model.geom_type[gid])
            sz = self.model.geom_size[gid]
            if gtype in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                ext = np.abs(gmat) @ sz
            elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
                ext = np.abs(gmat) @ np.array([sz[0], sz[0], sz[1]])
            elif gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
                ext = np.abs(gmat) @ np.array([sz[0], sz[0], sz[0] + sz[1]])
            else:
                ext = np.array([sz[0], sz[0], sz[0]])
            all_pts_lo.append(gpos - ext)
            all_pts_hi.append(gpos + ext)
            if re.search(r"(?:handle|grip|rim|ear|strap|tote|knob)", part_name, re.I):
                handle_geoms.append((part_name.lower(), gpos))

        if not all_pts_lo:
            return None
        lo = np.min(np.vstack(all_pts_lo), axis=0)
        hi = np.max(np.vstack(all_pts_hi), axis=0)
        center = 0.5 * (lo + hi)
        span = hi - lo

        # Prefer explicit handle geom if present and sensibly reachable (supports long handles like umbrellas/tools!)
        if handle_geoms:
            if use_both and len(handle_geoms) >= 2:
                # Pick handle furthest in `side_dir` from prop center
                best_h = max(handle_geoms, key=lambda h: float(np.dot(h[1] - center, side_dir)))
                if np.linalg.norm(best_h[1] - center) <= 0.55:
                    return best_h[1]
            elif not use_both:
                # Pick handle closest to the gripping shoulder (check shoulder distance so umbrella handles are kept!)
                best_h = min(handle_geoms, key=lambda h: float(np.linalg.norm(h[1] - shoulder)))
                if np.linalg.norm(best_h[1] - shoulder) <= 0.85:
                    return best_h[1]

        if use_both:
            # Exact left/right outer side of live AABB along actor's lateral axis (supports wide boards/baskets up to 0.32m half-width!)
            half_lat = 0.5 * float(np.dot(np.abs(side_dir), span))
            grip = center + side_dir * min(0.32, max(0.05, 0.92 * half_lat))
            # Slightly toward actor front edge so fingers wrap naturally around side-front corners
            fwd_dir = actor_mat @ np.array([0.0, -1.0, 0.0], dtype=np.float64)
            half_fwd = 0.5 * float(np.dot(np.abs(fwd_dir), span))
            grip = grip - fwd_dir * min(0.05, 0.25 * half_fwd)
            return grip

        # One-hand grip: aim at nearest upper-side grip surface toward shoulder
        diff_xy = shoulder - center
        diff_xy[2] = 0.0
        n = float(np.linalg.norm(diff_xy))
        u_xy = diff_xy / n if n > 1e-5 else side_dir
        half_r = 0.5 * float(np.dot(np.abs(u_xy), span))
        grip = center + u_xy * min(0.18, 0.85 * half_r)
        grip[2] = lo[2] + 0.65 * span[2]
        return grip

    def _compute_arm_ik_targets(
        self, person_id: str, side: str, prop_id: str, blend: float, use_both: bool
    ) -> tuple[tuple[float, float, float], float] | None:
        """Solve exact arm posture via 2-link analytical seed + over-table clearance arc + MuJoCo `mj_jacBody` DLS IK."""
        rig = self.person_rigs.get(person_id)
        if not rig or blend <= 1e-4:
            return None
        ua_key, fa_key, hand_key = f"upper_arm_{side}", f"forearm_{side}", f"hand_{side}"
        if ua_key not in rig["qadrs"] or fa_key not in rig["qadrs"] or hand_key not in rig["bids"]:
            return None
        prop_ent = self._entity_map().get(prop_id)
        prop_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"ent__{prop_id}")
        actor_bid = rig["bids"]["root"]
        if not prop_ent or prop_bid < 0 or actor_bid < 0:
            return None

        ua_adrs, _ = rig["qadrs"][ua_key]
        fa_adr, _ = rig["qadrs"][fa_key]
        ua_vadrs = rig["vadrs"][ua_key]
        fa_vadr = rig["vadrs"][fa_key]
        ua_bid, fa_bid, h_bid = rig["bids"][ua_key], rig["bids"][fa_key], rig["bids"][hand_key]
        live_hand_pos = self.data.xpos[h_bid].copy()

        saved_ua = [float(self.data.qpos[a]) for a in ua_adrs]
        saved_fa = float(self.data.qpos[fa_adr])
        for a in ua_adrs:
            self.data.qpos[a] = 0.0
        self.data.qpos[fa_adr] = 0.0
        mujoco.mj_kinematics(self.model, self.data)

        ua_h = 0.5 * float(rig["parts"][ua_key]["size"][1])
        fa_h = 0.5 * float(rig["parts"][fa_key]["size"][1])
        ua_mat = self.data.xmat[ua_bid].reshape(3, 3)
        fa_mat = self.data.xmat[fa_bid].reshape(3, 3)
        shoulder = self.data.xpos[ua_bid] + ua_mat @ np.array([0.0, 0.0, ua_h])
        elbow = self.data.xpos[fa_bid] + fa_mat @ np.array([0.0, 0.0, fa_h])
        rest_hand = self.data.xpos[h_bid].copy()
        actor_mat = self.data.xmat[actor_bid].reshape(3, 3)
        chest_bid = rig["bids"].get("chest", actor_bid)
        chest_mat = self.data.xmat[chest_bid].reshape(3, 3)

        exact_grip = self._prop_grip_target_mj(person_id, side, prop_id, use_both, shoulder, actor_mat)
        a_len = float(np.linalg.norm(elbow - shoulder))
        b_len = float(np.linalg.norm(rest_hand - elbow))
        max_arm = a_len + b_len
        reach_dist = float(np.linalg.norm(exact_grip - shoulder)) if exact_grip is not None else 999.0
        if exact_grip is None or max_arm < 1e-4 or reach_dist > max_arm * 1.75:
            for a, val in zip(ua_adrs, saved_ua):
                self.data.qpos[a] = val
            self.data.qpos[fa_adr] = saved_fa
            mujoco.mj_kinematics(self.model, self.data)
            return None
        if reach_dist > max_arm * 1.45:
            blend *= 1.0 - _smoothstep(reach_dist, max_arm * 1.45, max_arm * 1.75)
            if blend <= 1e-4:
                for a, val in zip(ua_adrs, saved_ua):
                    self.data.qpos[a] = val
                self.data.qpos[fa_adr] = saved_fa
                mujoco.mj_kinematics(self.model, self.data)
                return None

        # Over-table clearance arc: if current hand is below target (e.g. hanging beside a workbench) and a static
        # obstacle blocks the path, sits directly overhead, or is currently pressing against hand/forearm from above,
        # curl the hand BACK toward the actor's own shoulder side (guaranteed clear of tabletop!) and lift ABOVE it!
        target = rest_hand + blend * (exact_grip - rest_hand)
        need_over_arc = False
        if exact_grip[2] > live_hand_pos[2] + 0.04:
            # Check 0: live MuJoCo contacts on hand or forearm against any non-prop external obstacle!
            for ci in range(self.data.ncon):
                c = self.data.contact[ci]
                o1 = self.geom_to_owner.get(int(c.geom1))
                o2 = self.geom_to_owner.get(int(c.geom2))
                if not o1 or not o2:
                    continue
                if o1[0] == person_id and o1[1] in (hand_key, fa_key) and o2[0] not in (person_id, prop_id):
                    need_over_arc = True
                    break
                if o2[0] == person_id and o2[1] in (hand_key, fa_key) and o1[0] not in (person_id, prop_id):
                    need_over_arc = True
                    break
            # Check 1: direct ray from outside hand sphere toward exact_grip (stepping past any self-body hit)
            if not need_over_arc and exact_grip[2] > live_hand_pos[2] + 0.06:
                ray_vec = exact_grip - live_hand_pos
                ray_d_len = float(np.linalg.norm(ray_vec))
                if ray_d_len > 0.06:
                    ray_u = ray_vec / ray_d_len
                    p0 = live_hand_pos + 0.055 * ray_u
                    rem = ray_d_len - 0.055
                    for _ in range(2):
                        if rem <= 0.03:
                            break
                        gid_hit = np.array([-1], dtype=np.int32)
                        hit_d = mujoco.mj_ray(self.model, self.data, p0, ray_u, None, 1, h_bid, gid_hit)
                        if hit_d <= 0.0 or hit_d >= rem - 0.015:
                            break
                        hit_own = self.geom_to_owner.get(int(gid_hit[0]))
                        if hit_own and hit_own[0] == person_id:
                            p0 = p0 + (hit_d + 0.02) * ray_u
                            rem -= hit_d + 0.02
                            continue
                        if hit_own and hit_own[0] != prop_id:
                            need_over_arc = True
                        break
            # Check 2: straight UP above live hand to catch hands already tucked under a tabletop overhang!
            if not need_over_arc:
                up_p0 = live_hand_pos + np.array([0.0, 0.0, 0.055])
                gid_hit = np.array([-1], dtype=np.int32)
                hit_d = mujoco.mj_ray(self.model, self.data, up_p0, np.array([0.0, 0.0, 1.0]), None, 1, h_bid, gid_hit)
                hit_own = self.geom_to_owner.get(int(gid_hit[0])) if hit_d > 0 else None
                if hit_own and hit_own[0] not in (person_id, prop_id) and 0.0 < hit_d < (exact_grip[2] - live_hand_pos[2] + 0.16):
                    need_over_arc = True

        side_sign = -1.0 if side == "left" else 1.0
        if blend < 0.92 and exact_grip[2] > rest_hand[2] + 0.08:
            # Smooth bell-shaped lift over table rim during approach
            target = target.copy()
            target[2] += 0.24 * math.sin(math.pi * blend)
        if need_over_arc:
            # Pull hand BACK toward actor's own shoulder side (guaranteed clear of tabletop!) and lift ABOVE target!
            fwd_dir = actor_mat @ np.array([0.0, -1.0, 0.0], dtype=np.float64)
            side_dir = actor_mat @ np.array([side_sign, 0.0, 0.0], dtype=np.float64)
            clear_xy = shoulder[:2] + 0.14 * side_dir[:2] + 0.06 * fwd_dir[:2]
            target = np.array(
                [clear_xy[0], clear_xy[1], max(exact_grip[2] + 0.18, live_hand_pos[2] + 0.34)],
                dtype=np.float64,
            )

        # 1. Analytical 2-link arm seed
        aim = target - shoulder
        a_len = float(np.linalg.norm(elbow - shoulder))
        b_len = float(np.linalg.norm(rest_hand - elbow))
        aim_len = float(np.linalg.norm(aim))
        if a_len < 1e-4 or b_len < 1e-4 or aim_len < 1e-4:
            for a, val in zip(ua_adrs, saved_ua):
                self.data.qpos[a] = val
            self.data.qpos[fa_adr] = saved_fa
            mujoco.mj_kinematics(self.model, self.data)
            return None
        dist = max(abs(a_len - b_len) + 1e-4, min(a_len + b_len - 1e-4, aim_len))
        aim_u = aim / aim_len
        along = (a_len * a_len - b_len * b_len + dist * dist) / (2.0 * dist)
        bend = math.sqrt(max(0.0, a_len * a_len - along * along))

        pole_z = -0.35 if (need_over_arc or exact_grip[2] > shoulder[2] - 0.32) else -0.95
        pole = actor_mat @ np.array([0.50 * side_sign, 0.28, pole_z])
        pole = pole - np.dot(pole, aim_u) * aim_u
        if np.linalg.norm(pole) < 1e-5:
            pole = np.cross(aim_u, np.array([0.0, 1.0, 0.0]))
        pole = pole / max(1e-8, float(np.linalg.norm(pole)))

        joint_elbow = shoulder + along * aim_u + bend * pole
        u_dir = (joint_elbow - shoulder) / max(1e-8, float(np.linalg.norm(joint_elbow - shoulder)))
        f_dir = shoulder + dist * aim_u - joint_elbow
        f_dir = f_dir / max(1e-8, float(np.linalg.norm(f_dir)))
        z_axis = -u_dir
        x_axis = np.cross(f_dir, u_dir)
        if np.linalg.norm(x_axis) < 1e-5:
            x_axis = actor_mat @ np.array([1.0, 0.0, 0.0])
            x_axis = x_axis - np.dot(x_axis, z_axis) * z_axis
        x_axis = x_axis / max(1e-8, float(np.linalg.norm(x_axis)))
        y_axis = np.cross(z_axis, x_axis)
        R_world_ua = np.column_stack([x_axis, y_axis, z_axis])
        R_local_ua = chest_mat.T @ R_world_ua
        sh_euler = list(_mat_to_euler_xyz_intrinsic(R_local_ua))
        cos_e = float(np.clip(np.dot(u_dir, f_dir), -1.0, 1.0))
        elbow_ang = max(-2.45, min(0.0, -math.acos(cos_e)))

        # 2. Exact MuJoCo Jacobian Damped-Least-Squares IK refinement (`mj_jacBody`) -> sub-centimeter grasp precision!
        for a, ang in zip(ua_adrs, sh_euler):
            self.data.qpos[a] = ang
        self.data.qpos[fa_adr] = elbow_ang
        dof_cols = list(ua_vadrs) + [fa_vadr]
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        for _ in range(6):
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            err = target - self.data.xpos[h_bid]
            if float(np.linalg.norm(err)) < 0.005:
                break
            mujoco.mj_jacBody(self.model, self.data, jacp, None, h_bid)
            J = jacp[:, dof_cols]
            dq = J.T @ np.linalg.solve(J @ J.T + 0.012 * np.eye(3), err)
            dq = np.clip(dq, -0.35, 0.35)
            for idx_a, a in enumerate(ua_adrs):
                sh_euler[idx_a] = max(-2.4, min(2.4, sh_euler[idx_a] + float(dq[idx_a])))
                self.data.qpos[a] = sh_euler[idx_a]
            elbow_ang = max(-2.45, min(0.0, elbow_ang + float(dq[3])))
            self.data.qpos[fa_adr] = elbow_ang

        # Restore live qpos before returning actuator setpoints
        for a, val in zip(ua_adrs, saved_ua):
            self.data.qpos[a] = val
        self.data.qpos[fa_adr] = saved_fa
        mujoco.mj_kinematics(self.model, self.data)
        return (float(sh_euler[0]), float(sh_euler[1]), float(sh_euler[2])), float(elbow_ang)

    def _target_gaze_angles(self, pid: str, target_entity: str, frame: int, tracks: dict) -> tuple[float, float]:
        """Compute natural local (head_pitch, head_yaw) in radians to look at `target_entity`."""
        rig = self.person_rigs.get(pid)
        ent_map = self._entity_map()
        tgt_ent = ent_map.get(target_entity)
        if not rig or not tgt_ent:
            return (0.14, 0.0)
        # Actor live (or sampled) head position and facing yaw
        rq = rig["root_q"]
        px_mj, py_mj, pz_mj = float(self.data.qpos[rq["px"]]), float(self.data.qpos[rq["py"]]), float(self.data.qpos[rq["pz"]])
        yaw = float(self.data.qpos[rq["pyaw"]])
        head_mj = np.array([px_mj, py_mj, pz_mj + 0.88 * rig["height"]], dtype=np.float64)

        if target_entity in self.dynamic_props:
            dp = self.dynamic_props[target_entity]
            t_mj = self.data.qpos[dp["qadr"] : dp["qadr"] + 3].copy()
            t_mj[2] += 0.4 * float(tgt_ent["size"][1])
        elif target_entity in self.person_rigs:
            trq = self.person_rigs[target_entity]["root_q"]
            t_mj = np.array([
                float(self.data.qpos[trq["px"]]),
                float(self.data.qpos[trq["py"]]),
                float(self.data.qpos[trq["pz"]]) + 0.82 * self.person_rigs[target_entity]["height"],
            ])
        elif target_entity in tracks:
            tw, _ = _sample_track(tracks[target_entity], frame)
            t_mj = w2m_pos([tw[0], tw[1] + 0.45 * float(tgt_ent["size"][1]), tw[2]])
        else:
            tp = tgt_ent["position"]
            t_mj = w2m_pos([tp[0], tp[1] + 0.45 * float(tgt_ent["size"][1]), tp[2]])

        diff = t_mj - head_mj
        # Transform diff into actor local frame (yaw rotation around +Z: local -Y is forward, +X is right)
        c, s = math.cos(-yaw), math.sin(-yaw)
        lx = c * diff[0] - s * diff[1]
        ly = s * diff[0] + c * diff[1]
        lz = diff[2]
        fwd = -ly  # forward distance
        horiz = max(0.08, math.hypot(lx, fwd))
        # Positive head_yaw turns head LEFT (+Z CCW from -Y toward +X? Wait: Rz(+a)@[0,-1,0] = [sin(a),-cos(a),0] -> right (+X)!)
        # So to look at (lx, fwd), head_yaw = atan2(lx, fwd)!
        head_yaw = max(-0.42, min(0.42, math.atan2(lx, max(0.08, fwd))))
        head_pitch = max(-0.20, min(0.28, math.atan2(-lz, horiz)))
        return (head_pitch, head_yaw)

    def _target_height_world(self, target_entity: str, frame: int, tracks: dict) -> float:
        """Return actual 3D World Y-up center height of `target_entity` so pickup/set-down actions are height-aware!"""
        if target_entity and re.search(r"(?:^|_)(?:floor|ground|terrain|road|courtyard|sidewalk|pavement|shell)(?:_|\d|$)", target_entity, re.I):
            return 0.0
        ent_map = self._entity_map()
        tgt_ent = ent_map.get(target_entity)
        if not tgt_ent:
            return 0.80  # Safe default: waist/table height (never blindly squat under an unknown surface!)
        if (tgt_ent.get("structure_type") or "").lower() in ("floor", "terrain", "room"):
            return 0.0
        th = float(tgt_ent.get("size", (0.2, 0.2, 0.2))[1])
        if target_entity in self.dynamic_props:
            dp = self.dynamic_props[target_entity]
            return float(self.data.qpos[dp["qadr"] + 2]) + 0.5 * th
        if target_entity in tracks:
            tw, _ = _sample_track(tracks[target_entity], frame)
            return float(tw[1]) + 0.5 * th
        return float(tgt_ent["position"][1]) + 0.5 * th

    def _action_weight(self, frame: int, f0: int, f1: int, fade: int = 8) -> float:
        lo = 0 if f0 < 0 else f0
        hi = self.frame_count - 1 if f1 < 0 else f1
        if frame < lo or frame > hi:
            return 0.0
        w = 1.0
        if f0 > 0 and frame < lo + fade:
            w *= _smoothstep(frame, lo, lo + fade)
        if f1 >= 0 and f1 < self.frame_count - 1 and frame > hi - fade:
            w *= 1.0 - _smoothstep(frame, hi - fade, hi)
        return w

    def _desired_limb_targets(self, pid: str, frame: int, shot: dict, tracks: dict) -> dict[str, Any]:
        """Compute expressive articulated joint targets (pelvis, chest, head, legs, arms) from ACTION_LIBRARY + walk + poses."""
        rig = self.person_rigs[pid]
        t_sec = frame / self.fps
        breath = math.sin(2.0 * math.pi * 0.30 * t_sec)
        sway_slow = math.sin(2.0 * math.pi * 0.14 * t_sec)
        gaze_drift = math.sin(2.0 * math.pi * 0.18 * t_sec + 0.7)
        ws = 0.5 * (1.0 + sway_slow)  # gentle 0..1 weight shift for living idle poise
        targets: dict[str, Any] = {
            "pelvis": 0.004 * breath,
            "chest": (0.03 + 0.030 * breath, 0.045 * sway_slow),
            "head": (0.05 - 0.020 * breath, 0.11 * gaze_drift),
            "thigh_left": -0.05 * ws,
            "thigh_right": -0.05 * (1.0 - ws),
            "shin_left": 0.08 * ws,
            "shin_right": 0.08 * (1.0 - ws),
        }
        # Always start unengaged arms in a relaxed natural stance beside the torso (never freeze at baked static rest poses;
        # live Jacobian IK + ACTION_LIBRARY smoothly drive any reaching, grasping, carrying, or gesturing arms!)
        for side, sgn in (("left", -1.0), ("right", 1.0)):
            uk, fk = f"upper_arm_{side}", f"forearm_{side}"
            targets[uk] = (-0.06 + 0.030 * math.sin(1.2 * t_sec + 0.6 * sgn), 0.0, 0.04 * sgn)
            targets[fk] = -0.18 + 0.05 * math.sin(1.4 * t_sec - 0.5 * sgn)

        pose_ov = self.person_poses.get(pid)
        active_seated = False
        # Compute walking speed early so a seated person who begins walking smoothly stands up instead of
        # dragging 90-degree bent seated legs through chairs and tables!
        spd, arc, cycles = (0.0, 0.0, 0.0)
        if pid in tracks and len(tracks[pid]) >= 2:
            spd, arc, cycles = self._motion_state(tracks[pid], frame, rig["height"])
        if pose_ov:
            pf0 = int(pose_ov.get("frame_start", -1))
            pf1 = int(pose_ov.get("frame_end", -1))
            in_win = (pf0 < 0 or frame >= pf0) and (pf1 < 0 or frame <= pf1)
            if pose_ov.get("pose") == "seated":
                # Smooth 10-frame sit-down / stand-up transition + automatic stand-up if walking starts early!
                seat_w = 1.0
                if pf0 > 0 and frame < pf0:
                    seat_w = _smoothstep(frame, pf0 - 10, pf0)
                elif pf1 >= 0 and pf1 < self.frame_count - 1 and frame > pf1:
                    seat_w = 1.0 - _smoothstep(frame, pf1, pf1 + 10)
                if spd > 0.05:
                    seat_w *= 1.0 - _smoothstep(spd, 0.05, 0.16)
                if seat_w > 1e-4:
                    if seat_w > 0.45:
                        active_seated = True
                    pelv_s = float(pose_ov.get("pelvis_drop", -0.14))
                    hip_ang = float(pose_ov.get("hip_angle", -1.48))
                    knee_ang = float(pose_ov.get("knee_angle", 1.48))
                    targets["pelvis"] = targets["pelvis"] * (1.0 - seat_w) + pelv_s * seat_w
                    cp0, cy0 = targets["chest"]
                    hp0, hy0 = targets["head"]
                    targets["chest"] = (cp0 * (1.0 - seat_w) + (0.08 + 0.025 * breath) * seat_w, cy0 * (1.0 - seat_w) + 0.03 * sway_slow * seat_w)
                    targets["head"] = (hp0 * (1.0 - seat_w) + (0.10 + 0.02 * math.sin(0.8 * t_sec)) * seat_w, hy0 * (1.0 - seat_w) + 0.10 * gaze_drift * seat_w)
                    for side in ("left", "right"):
                        targets[f"thigh_{side}"] = targets[f"thigh_{side}"] * (1.0 - seat_w) + hip_ang * seat_w
                        targets[f"shin_{side}"] = targets[f"shin_{side}"] * (1.0 - seat_w) + knee_ang * seat_w
                        u0 = targets[f"upper_arm_{side}"]
                        targets[f"upper_arm_{side}"] = (u0[0] * (1.0 - seat_w) + (-0.38) * seat_w, u0[1] * (1.0 - seat_w), u0[2] * (1.0 - seat_w))
                        targets[f"forearm_{side}"] = targets[f"forearm_{side}"] * (1.0 - seat_w) + (-0.82) * seat_w
            elif in_win and pose_ov.get("pose") == "relaxed_arms":
                for side, sgn in (("left", -1.0), ("right", 1.0)):
                    targets[f"upper_arm_{side}"] = (-0.07 + 0.03 * math.sin(1.2 * t_sec + 0.6 * sgn), 0.0, 0.02 * sgn)
                    targets[f"forearm_{side}"] = -0.18 + 0.05 * math.sin(1.4 * t_sec - 0.5 * sgn)

        # Gather active scripted actions from ACTION_LIBRARY for this person at `frame`
        active_actions: list[tuple[dict[str, Any], float]] = []
        for act in self.person_actions.get(pid, ()):
            w = self._action_weight(frame, int(act.get("frame_start", -1)), int(act.get("frame_end", -1)))
            if w > 1e-4:
                active_actions.append((act, w))
        action_names = {a["action"] for a, _w in active_actions}

        # Biomechanical bipedal walk cycle (speed-adaptive stride so even slow strolls 0.20-0.45 m/s take crisp steps!)
        yaw_spd = 0.0
        if not active_seated and pid in tracks and len(tracks[pid]) >= 2:
            f_prev = max(shot["start_frame"], frame - 2)
            f_next = min(shot["end_frame"] - 1, frame + 2)
            if f_next > f_prev:
                _, y_prev = _sample_track(tracks[pid], f_prev)
                _, y_next = _sample_track(tracks[pid], f_next)
                yaw_spd = _wrap_angle(y_next - y_prev) / ((f_next - f_prev) / self.fps)

            if spd > 0.10:
                carry_two = "walk_carry_two_hand" in action_names or any(
                    (att := self._active_attachment_at(pr_id, frame)) is not None
                    and att.get("person_id") == pid and att.get("mode") in ("two_hand_front", "lap")
                    for pr_id in self.attached_props
                )
                busy_sides: set[str] = set()
                for pr_id in self.attached_props:
                    att_s = self._active_attachment_at(pr_id, frame)
                    if att_s and att_s.get("person_id") == pid:
                        m_s = att_s.get("mode", "")
                        if m_s == "left_hand":
                            busy_sides.add("left")
                        elif m_s == "right_hand":
                            busy_sides.add("right")
                        elif m_s == "shoulder_bag":
                            busy_sides.add("left" if float(att_s.get("lat", 0.0)) < 0 else "right")
                stride_scale = 0.78 if carry_two else 1.0
                # Smooth biomechanical gait envelope (returns cleanly to upright neutral stance on stops — never freezes mid-air!)
                amp = _smoothstep(spd, 0.10, 0.30) * min(1.08, 0.80 + 0.18 * spd) * stride_scale
                phi = cycles * math.pi * 2.0 * (1.08 if carry_two else 1.0)
                sL, sR = math.sin(phi), -math.sin(phi)
                # True biomechanical hip swing + swing-only knee flexion (extends cleanly before heel strike, grounded during stance!)
                knee_swing_l = max(0.0, math.cos(phi - 0.45)) ** 1.35
                knee_swing_r = max(0.0, math.cos(phi + math.pi - 0.45)) ** 1.35
                targets["thigh_left"] = -0.34 * amp * sL
                targets["thigh_right"] = -0.34 * amp * sR
                targets["shin_left"] = 0.06 + amp * 0.48 * knee_swing_l
                targets["shin_right"] = 0.06 + amp * 0.48 * knee_swing_r
                targets["pelvis"] = 0.014 * amp * math.cos(2.0 * phi)
                targets["chest"] = (0.045 * amp, -0.065 * amp * sL if not carry_two else -0.025 * amp * sL)
                targets["head"] = (0.08 if carry_two else 0.035, 0.03 * math.sin(0.5 * phi))

                relax = min(1.0, amp * 1.15)
                ident = np.array([1.0, 0.0, 0.0, 0.0])
                x_ax = np.array([1.0, 0.0, 0.0])
                for side, sgn in (("left", sL), ("right", sR)):
                    uk, fk = f"upper_arm_{side}", f"forearm_{side}"
                    side_swing = 0.10 if (carry_two or side in busy_sides) else 0.36
                    swing_q = _quat_axis_angle(x_ax, side_swing * amp * sgn)
                    targets[uk] = _mat_to_euler_xyz_intrinsic(_quat_to_mat(swing_q))
                    targets[fk] = -0.18 - amp * (0.10 + 0.22 * max(0.0, -sgn))
            elif spd > 0.04:
                # Subtle grounded weight-shift step for tiny posture adjustments (never kicks a leg into mid-air!)
                micro_amp = _smoothstep(spd, 0.04, 0.10) * 0.28
                phi_m = cycles * math.pi * 2.0
                sL_m = math.sin(phi_m)
                targets["thigh_left"] = -0.14 * micro_amp * sL_m
                targets["thigh_right"] = 0.14 * micro_amp * sL_m
                targets["shin_left"] = 0.06 + 0.18 * micro_amp * max(0.0, math.cos(phi_m - 0.45))
                targets["shin_right"] = 0.06 + 0.18 * micro_amp * max(0.0, math.cos(phi_m + math.pi - 0.45))
                targets["pelvis"] = 0.005 * micro_amp * math.cos(2.0 * phi_m)
            elif abs(yaw_spd) > 0.32:
                # Natural in-place pivot footsteps when turning on the spot instead of spinning like a rigid statue!
                turn_amp = _smoothstep(abs(yaw_spd), 0.32, 0.95)
                phi_t = 2.0 * math.pi * 1.4 * t_sec
                sL_t = math.sin(phi_t)
                targets["thigh_left"] = -0.15 * turn_amp * sL_t
                targets["thigh_right"] = 0.15 * turn_amp * sL_t
                targets["shin_left"] = 0.06 + 0.24 * turn_amp * max(0.0, math.cos(phi_t - 0.45))
                targets["shin_right"] = 0.06 + 0.24 * turn_amp * max(0.0, math.cos(phi_t + math.pi - 0.45))
                targets["pelvis"] = 0.008 * turn_amp * math.cos(2.0 * phi_t)
                targets["chest"] = (0.04, 0.09 * turn_amp * (1.0 if yaw_spd > 0 else -1.0))

        # Apply composable ACTION_LIBRARY modifiers smoothly blended by `w * intensity` (lively, natural, height-aware!)
        has_active_ik = any(
            (ev.get("receiver") == pid or ev.get("giver") == pid)
            and (ev.get("start_frame") is None or frame >= int(ev["start_frame"]) - 10)
            and (ev.get("end_frame") is None or frame <= int(ev["end_frame"]) + 6)
            for ev in self._ik_events_for_shot(shot)
        )
        for act, w in active_actions:
            name = act["action"]
            inten = max(0.2, min(1.3, float(act.get("intensity", 1.0)))) * w
            tgt_ent = act.get("target_entity", "")
            f0 = 0 if int(act.get("frame_start", -1)) < 0 else int(act["frame_start"])
            f1 = self.frame_count - 1 if int(act.get("frame_end", -1)) < 0 else int(act["frame_end"])
            phase = (frame - f0) / max(1, f1 - f0)

            cp, cy = targets["chest"]
            hp, hy = targets["head"]

            if name == "stand_idle":
                targets["chest"] = (0.03 + 0.032 * breath, 0.05 * sway_slow)
                targets["head"] = (0.05 + 0.03 * math.sin(0.55 * t_sec), 0.15 * math.sin(0.75 * t_sec))
                if not has_active_ik:
                    for side, sgn in (("left", -1.0), ("right", 1.0)):
                        targets[f"upper_arm_{side}"] = (-0.07 + 0.035 * math.sin(1.2 * t_sec + 0.6 * sgn), 0.0, 0.02 * sgn)
                        targets[f"forearm_{side}"] = -0.18 + 0.05 * math.sin(1.4 * t_sec - 0.5 * sgn)
            elif name == "sit_relaxed":
                targets["chest"] = (0.05 + 0.028 * breath, 0.04 * sway_slow)
                targets["head"] = (0.06 + 0.025 * math.sin(0.55 * t_sec), 0.15 * math.sin(0.65 * t_sec))
            elif name == "sit_read_sketch":
                targets["chest"] = (min(0.22, cp + 0.12 * inten + 0.02 * breath), cy + 0.04 * math.sin(1.3 * t_sec))
                targets["head"] = (
                    min(0.30, hp + 0.20 * inten + 0.035 * math.sin(1.8 * t_sec)),
                    hy + 0.14 * math.sin(1.15 * t_sec),
                )
            elif name == "walk_carry_two_hand":
                targets["chest"] = (0.04 * inten, cy * 0.35)
                targets["head"] = (0.10 * inten, hy)
            elif name == "walk_carry_one_hand":
                targets["chest"] = (0.05 * inten, cy)
                targets["head"] = (0.06 * inten, hy)
            elif name == "bend_pickup":
                # HEIGHT-AWARE pickup: waist/table props (>=0.55m) stay UPRIGHT (zero squatting under a workbench!!);
                # only floor props (<0.32m) trigger a clean, dignified floor crouch!
                ty = self._target_height_world(tgt_ent, frame, tracks) if tgt_ent else 0.80
                bend = math.sin(math.pi * min(1.0, phase / 0.90)) ** 1.15 * inten
                if ty >= 0.55:
                    # Tabletop/counter pickup: stand upright, slight dignified lean & downward gaze!
                    targets["chest"] = (min(0.18, cp + 0.11 * bend), cy)
                    targets["head"] = (min(0.26, hp + 0.18 * bend), hy)
                elif ty >= 0.30:
                    # Stool / bench height pickup: gentle lean + slight knee soften
                    targets["pelvis"] = min(targets["pelvis"], -0.04 * bend)
                    targets["thigh_left"] = targets["thigh_left"] * (1.0 - 0.35 * bend) + (-0.16) * (0.35 * bend)
                    targets["thigh_right"] = targets["thigh_right"] * (1.0 - 0.35 * bend) + (-0.16) * (0.35 * bend)
                    targets["shin_left"] = targets["shin_left"] * (1.0 - 0.35 * bend) + 0.20 * (0.35 * bend)
                    targets["shin_right"] = targets["shin_right"] * (1.0 - 0.35 * bend) + 0.20 * (0.35 * bend)
                    targets["chest"] = (min(0.24, cp + 0.18 * bend), cy)
                    targets["head"] = (min(0.28, hp + 0.20 * bend), hy)
                else:
                    # True floor pickup (e.g. laundry_basket on floor): clean balanced crouch, NO duck-butt kink!
                    targets["pelvis"] = min(targets["pelvis"], -0.10 * bend)
                    targets["thigh_left"] = targets["thigh_left"] * (1.0 - 0.85 * bend) + (-0.38) * (0.85 * bend)
                    targets["thigh_right"] = targets["thigh_right"] * (1.0 - 0.85 * bend) + (-0.38) * (0.85 * bend)
                    targets["shin_left"] = targets["shin_left"] * (1.0 - 0.85 * bend) + 0.50 * (0.85 * bend)
                    targets["shin_right"] = targets["shin_right"] * (1.0 - 0.85 * bend) + 0.50 * (0.85 * bend)
                    targets["chest"] = (min(0.32, cp + 0.28 * bend), cy)
                    targets["head"] = (min(0.30, hp + 0.22 * bend), hy)
            elif name == "bend_set_down":
                ty = self._target_height_world(tgt_ent, frame, tracks) if tgt_ent else 0.50
                bend = math.sin(math.pi * min(1.0, phase)) * inten
                if ty >= 0.55:
                    # Tabletop/counter set-down: upright with gentle forward lean
                    targets["chest"] = (min(0.18, cp + 0.10 * bend), cy)
                    targets["head"] = (min(0.26, hp + 0.18 * bend), hy)
                elif ty >= 0.25:
                    # Stool/bench set-down: modest knee soften + forward lean
                    targets["pelvis"] = min(targets["pelvis"], -0.06 * bend)
                    targets["thigh_left"] = targets["thigh_left"] * (1.0 - 0.42 * bend) + (-0.20) * (0.42 * bend)
                    targets["thigh_right"] = targets["thigh_right"] * (1.0 - 0.42 * bend) + (-0.20) * (0.42 * bend)
                    targets["shin_left"] = targets["shin_left"] * (1.0 - 0.42 * bend) + 0.28 * (0.42 * bend)
                    targets["shin_right"] = targets["shin_right"] * (1.0 - 0.42 * bend) + 0.28 * (0.42 * bend)
                    targets["chest"] = (min(0.24, cp + 0.18 * bend), cy)
                    targets["head"] = (min(0.28, hp + 0.20 * bend), hy)
                else:
                    # Floor set-down (e.g. setting a laundry basket onto the floor): real balanced crouch
                    # so hands stay on the basket all the way down instead of dropping it from waist height!
                    targets["pelvis"] = min(targets["pelvis"], -0.20 * bend)
                    targets["thigh_left"] = targets["thigh_left"] * (1.0 - 0.88 * bend) + (-0.56) * (0.88 * bend)
                    targets["thigh_right"] = targets["thigh_right"] * (1.0 - 0.88 * bend) + (-0.56) * (0.88 * bend)
                    targets["shin_left"] = targets["shin_left"] * (1.0 - 0.88 * bend) + 0.76 * (0.88 * bend)
                    targets["shin_right"] = targets["shin_right"] * (1.0 - 0.88 * bend) + 0.76 * (0.88 * bend)
                    targets["chest"] = (min(0.34, cp + 0.30 * bend), cy)
                    targets["head"] = (min(0.30, hp + 0.24 * bend), hy)
            elif name == "reach_operate":
                sway = 0.075 * math.sin(2.1 * t_sec)
                targets["chest"] = (min(0.20, cp + 0.12 * inten + 0.025 * math.sin(3.0 * t_sec)), cy + sway)
                targets["head"] = (
                    min(0.28, hp + 0.19 * inten + 0.03 * math.sin(2.4 * t_sec)),
                    hy + 0.08 * math.sin(1.6 * t_sec),
                )
                if spd < 0.08 and not has_active_ik:
                    stroke = math.sin(2.8 * t_sec)
                    targets["upper_arm_left"] = (-0.46 * inten + 0.09 * stroke, 0.0, 0.06)
                    targets["upper_arm_right"] = (-0.50 * inten - 0.09 * stroke, 0.0, -0.06)
                    targets["forearm_left"] = -0.66 * inten + 0.18 * stroke
                    targets["forearm_right"] = -0.70 * inten - 0.18 * stroke
            elif name == "pour_water":
                sweep = math.sin(2.0 * math.pi * 0.45 * t_sec)
                tilt = (0.35 + 0.65 * math.sin(math.pi * min(1.0, phase))) * inten
                targets["chest"] = (min(0.22, cp + 0.15 * tilt), cy + 0.10 * sweep * inten)
                targets["head"] = (min(0.30, hp + 0.22 * tilt), hy + 0.14 * sweep * inten)
            elif name == "shoot_throw":
                # Athletic knee dip (0..0.35) -> smooth rise + upward two-hand shooting release & follow-through (0.35..1.0)
                if phase < 0.35:
                    dip = math.sin(math.pi * (phase / 0.35)) * inten
                    targets["pelvis"] = min(targets["pelvis"], -0.09 * dip)
                    targets["thigh_left"] = targets["thigh_left"] * (1.0 - 0.55 * dip) + (-0.30) * (0.55 * dip)
                    targets["thigh_right"] = targets["thigh_right"] * (1.0 - 0.55 * dip) + (-0.30) * (0.55 * dip)
                    targets["shin_left"] = targets["shin_left"] * (1.0 - 0.55 * dip) + 0.44 * (0.55 * dip)
                    targets["shin_right"] = targets["shin_right"] * (1.0 - 0.55 * dip) + 0.44 * (0.55 * dip)
                    targets["chest"] = (min(0.18, cp + 0.10 * dip), cy)
                else:
                    follow = _smoothstep(phase, 0.35, 0.60) * (1.0 - 0.45 * _smoothstep(phase, 0.80, 1.0)) * inten
                    hop = math.sin(math.pi * min(1.0, (phase - 0.35) / 0.35)) * inten if phase < 0.70 else 0.0
                    targets["pelvis"] = max(targets["pelvis"], 0.08 * hop)
                    targets["chest"] = (max(-0.10, cp - 0.08 * follow), cy)
                    targets["head"] = (max(-0.24, hp - 0.18 * follow), hy)
                    if not has_active_ik:
                        # High upward follow-through arm extension (natural jump-shot / overhead toss posture!)
                        for side, sgn in (("left", -1.0), ("right", 1.0)):
                            targets[f"upper_arm_{side}"] = (-2.05 * follow, 0.0, 0.10 * sgn * follow)
                            targets[f"forearm_{side}"] = -0.22 * follow
            elif name in ("handoff_give", "handoff_receive"):
                reach = math.sin(math.pi * min(1.0, phase)) * inten
                targets["chest"] = (min(0.16, cp + 0.09 * reach), cy)
                if tgt_ent:
                    gp, gy = self._target_gaze_angles(pid, tgt_ent, frame, tracks)
                    targets["head"] = (hp * (1.0 - w) + gp * w, hy * (1.0 - w) + gy * w)
                    targets["chest"] = (targets["chest"][0], targets["chest"][1] + 0.20 * gy * w)
            elif name == "look_at" and tgt_ent:
                gp, gy = self._target_gaze_angles(pid, tgt_ent, frame, tracks)
                micro_p = 0.025 * math.sin(1.3 * t_sec)
                micro_y = 0.045 * math.sin(0.85 * t_sec)
                targets["head"] = (hp * (1.0 - w) + (gp + micro_p) * w, hy * (1.0 - w) + (gy + micro_y) * w)
                targets["chest"] = (cp, cy + 0.15 * gy * w)

        return targets

    def _ik_events_for_shot(self, shot: dict) -> list[dict]:
        # Explicit MuJoCo `attached_props` (including LLM Director edits) take priority over stale auto `hand_contacts`!
        ik_events: list[dict] = []
        covered: set[str] = set()
        for prop_id, raw_att in self.attached_props.items():
            segs = raw_att if isinstance(raw_att, list) else [raw_att]
            added_any = False
            for att in segs:
                if not att.get("hands"):
                    continue
                ev = {"prop": prop_id, "receiver": att["person_id"], "taking_hands": list(att["hands"])}
                if att.get("frame_start", -1) >= 0:
                    ev["start_frame"] = att["frame_start"]
                if att.get("frame_end", -1) >= 0:
                    ev["end_frame"] = att["frame_end"]
                ik_events.append(ev)
                added_any = True
            if added_any or segs:
                covered.add(prop_id)
        tracks = {t["entity_id"]: t["keys"] for t in shot.get("tracks", ())}
        ent_map = self._entity_map()
        held_s = shot.get("held_poses") or {}
        for ev in shot.get("hand_contacts") or []:
            if ev.get("prop") not in covered:
                ev_copy = dict(ev)
                pr_e = ev_copy.get("prop")
                rec_e = ev_copy.get("receiver")
                # Auto-infer physical giver when a prop moves from another actor's reach toward `receiver` before `start_frame`!
                if (
                    pr_e
                    and rec_e
                    and not ev_copy.get("giver")
                    and pr_e in tracks
                    and len(tracks[pr_e]) >= 2
                ):
                    sf_e = int(ev_copy.get("start_frame", shot["start_frame"]) or shot["start_frame"])
                    p0_pr, _ = _sample_track(tracks[pr_e], shot["start_frame"])
                    psf_pr, _ = _sample_track(tracks[pr_e], sf_e)
                    # Find first frame where prop starts moving toward receiver
                    move_f0 = None
                    for fi_m in range(shot["start_frame"] + 1, min(shot["end_frame"], sf_e + 12)):
                        pm_cur, _ = _sample_track(tracks[pr_e], fi_m)
                        if math.dist(pm_cur, p0_pr) > 0.08:
                            move_f0 = fi_m
                            break
                    if move_f0 is not None and move_f0 <= sf_e + 4:
                        best_g, best_gd = None, 999.0
                        for cand_g in self.person_rigs:
                            if cand_g == rec_e:
                                continue
                            if cand_g in tracks:
                                cg_p, _ = _sample_track(tracks[cand_g], max(shot["start_frame"], move_f0 - 1))
                            else:
                                cg_p = (held_s.get(cand_g) or ent_map.get(cand_g) or {}).get("position", [999, 0, 999])
                            gd = math.hypot(float(cg_p[0]) - float(p0_pr[0]), float(cg_p[2]) - float(p0_pr[2]))
                            if gd < best_gd:
                                best_gd = gd
                                best_g = cand_g
                        if best_g and best_gd <= 0.78:
                            ev_copy["giver"] = best_g
                            ev_copy["giving_hand"] = "right"
                            ev_copy["contact_frame"] = sf_e
                ik_events.append(ev_copy)
                if pr_e:
                    covered.add(pr_e)
        # Keep hands firmly gripping a prop throughout a `place_on_surface` controlled lowering ramp until touchdown!
        for prop_id, lw in self.lowering_ik_windows.items():
            if lw.get("person_id") and lw.get("hands"):
                ik_events.append({
                    "prop": prop_id,
                    "receiver": lw["person_id"],
                    "taking_hands": list(lw["hands"]),
                    "start_frame": int(lw["start_frame"]),
                    "end_frame": int(lw["end_frame"]),
                })
        # Auto-grip cart handles with both hands when a walking person pushes a moving wheeled cart right in front of them!
        busy_persons = {ev.get("receiver") for ev in ik_events if ev.get("receiver")}
        for peid in self.dynamic_props:
            if peid in covered or peid in self.attached_props or peid not in tracks:
                continue
            if not self._is_wheeled_cart(ent_map.get(peid, {})):
                continue
            pks = tracks[peid]
            if len(pks) < 2:
                continue
            pa_c, _ = _sample_track(pks, pks[0]["frame"])
            pb_c, _ = _sample_track(pks, pks[-1]["frame"])
            cdx, cdz = pb_c[0] - pa_c[0], pb_c[2] - pa_c[2]
            clen = math.hypot(cdx, cdz)
            if clen < 0.30:
                continue
            for pid in self.person_rigs:
                if pid in busy_persons or pid not in tracks:
                    continue
                uks = tracks[pid]
                if len(uks) < 2:
                    continue
                pa_u, _ = _sample_track(uks, pks[0]["frame"])
                pb_u, _ = _sample_track(uks, pks[-1]["frame"])
                d0 = math.hypot(pa_c[0] - pa_u[0], pa_c[2] - pa_u[2])
                d1 = math.hypot(pb_c[0] - pb_u[0], pb_c[2] - pb_u[2])
                udx, udz = pb_u[0] - pa_u[0], pb_u[2] - pa_u[2]
                ulen = math.hypot(udx, udz)
                if 0.30 <= d0 <= 1.25 and ulen > 0.30 and (cdx * udx + cdz * udz) / (clen * ulen) > 0.55:
                    ik_events.append({
                        "prop": peid,
                        "receiver": pid,
                        "taking_hands": ["left", "right"],
                        "start_frame": int(pks[0]["frame"]),
                        "end_frame": int(pks[-1]["frame"]),
                    })
                    busy_persons.add(pid)
                    break
        return ik_events

    def _active_attachment_at(self, prop_id: str, frame: int) -> dict[str, Any] | None:
        """Return active attachment dict for `prop_id` at `frame` (supporting multi-window schedules)."""
        raw = self.attached_props.get(prop_id)
        if not raw:
            return None
        segs = raw if isinstance(raw, list) else [raw]
        for att in segs:
            f0 = int(att.get("frame_start", -1))
            f1 = int(att.get("frame_end", -1))
            if (f0 < 0 or frame >= f0) and (f1 < 0 or frame <= f1):
                return att
        return None

    def _attached_pose_world(self, prop_id: str, carrier_pos_w: list[float], carrier_yaw: float, frame: int = 0) -> tuple[list[float], float]:
        att = self._active_attachment_at(prop_id, frame)
        if not att:
            raw = self.attached_props[prop_id]
            att = raw[0] if isinstance(raw, list) else raw
        lat, fwd, rel_y = float(att["lat"]), float(att["fwd"]), float(att["rel_y"])
        c, s = math.cos(carrier_yaw), math.sin(carrier_yaw)
        qx = carrier_pos_w[0] + lat * c + fwd * s
        qz = carrier_pos_w[2] - lat * s + fwd * c
        qy = carrier_pos_w[1] + rel_y
        return [qx, qy, qz], carrier_yaw + float(att.get("yaw_offset", 0.0))

    def _has_support_below_world(self, prop_id: str, pos_w: list[float]) -> bool:
        """True if a static/furniture surface (not a person or prop itself) lies within 0.22m beneath `pos_w`."""
        key = (prop_id, int(round(pos_w[0] * 50)), int(round(pos_w[1] * 50)), int(round(pos_w[2] * 50)))
        cached = self._support_below_cache.get(key)
        if cached is not None:
            return cached
        ent_map = self._entity_map()
        prop_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"ent__{prop_id}")
        p_cur = w2m_pos([float(pos_w[0]), max(0.02, float(pos_w[1]) + 0.02), float(pos_w[2])])
        ray_d = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        rem = 0.24
        supported = False
        for _ in range(3):
            if rem <= 0.01:
                break
            gid_hit = np.array([-1], dtype=np.int32)
            hd = mujoco.mj_ray(self.model, self.data, p_cur, ray_d, None, 1, prop_bid, gid_hit)
            if hd <= 0.0 or hd > rem:
                break
            own = self.geom_to_owner.get(int(gid_hit[0]))
            if own and (own[0] == prop_id or ent_map.get(own[0], {}).get("kind") == "person"):
                p_cur = p_cur + (hd + 0.015) * ray_d
                rem -= hd + 0.015
                continue
            supported = True
            break
        self._support_below_cache[key] = supported
        return supported

    def _prop_mode_at(self, prop_id: str, frame: int, shot: dict, tracks: dict, visible_entities: set[str]) -> str:
        """Return 'hidden' | 'attached' | 'released' | 'tracked_moving' | 'free_gravity'."""
        if prop_id not in visible_entities:
            return "hidden"
        rel_f = self.released_props.get(prop_id)
        if rel_f is not None and frame >= rel_f:
            return "released"
        att = self._active_attachment_at(prop_id, frame)
        if att and att["person_id"] in visible_entities:
            return "attached"
        if prop_id in tracks:
            keys = tracks[prop_id]
            if self.prop_dynamics.get(prop_id) == "kinematic_guided":
                return "tracked_moving"
            # If the prop is actually moving in a small window around this frame, guide with compliant weld;
            # while resting stationary on a surface (before pickup / after set-down), let REAL gravity hold & settle it!
            # However, if an un-released tracked prop pauses IN MID-AIR with no surface underneath (e.g. an actor
            # pausing mid-shot while holding an umbrella or bag), keep the compliant weld active instead of dropping it!
            p_prev, y_prev = _sample_track(keys, max(shot["start_frame"], frame - 2))
            p_next, y_next = _sample_track(keys, min(shot["end_frame"] - 1, frame + 2))
            disp = math.dist(p_prev, p_next) + 0.3 * abs(_wrap_angle(y_next - y_prev))
            if disp > 0.015:
                return "tracked_moving"
            p_now, _ = _sample_track(keys, frame)
            placed_f = self.placed_props.get(prop_id)
            if (placed_f is None or frame < placed_f) and float(p_now[1]) > 0.25 and not self._has_support_below_world(prop_id, p_now):
                return "tracked_moving"
            return "free_gravity"
        return "free_gravity"

    def _set_kinematic_pose_at(self, frame: int) -> set[str]:
        """Initialize qpos & ctrl cleanly at a shot boundary (frame 0 or hard cut) before stepping mj_step."""
        frame = max(0, min(self.frame_count - 1, int(frame)))
        shot = self._shot_at(frame)
        tracks = {t["entity_id"]: t["keys"] for t in shot.get("tracks", ())}
        vis_scenes = set(shot.get("visible_scene_ids") or [shot["scene_id"]])
        hidden = set(shot.get("hidden_entity_ids") or ())
        held = shot.get("held_poses") or {}
        ent_map = self._entity_map()

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.model.qpos0[:]
        self.data.qvel[:] = 0.0
        self.data.eq_active[:] = 0

        visible_entities: set[str] = set()
        # 1. Place persons
        for idx_p, (pid, rig) in enumerate(self.person_rigs.items()):
            ent = ent_map[pid]
            t_keys = tracks.get(pid)
            resting = held.get(pid, ent)
            is_vis = (pid not in hidden) and (bool(t_keys) or resting.get("scene_id") in vis_scenes)
            rq, ra = rig["root_q"], rig["root_a"]
            if not is_vis:
                park = [float(idx_p) * 25.0 + 400.0, 400.0, 50.0]
                self.data.qpos[rq["px"]] = park[0]
                self.data.qpos[rq["py"]] = park[1]
                self.data.qpos[rq["pz"]] = park[2]
                self.data.qpos[rq["pyaw"]] = 0.0
                self.data.ctrl[ra["px"]] = park[0]
                self.data.ctrl[ra["py"]] = park[1]
                self.data.ctrl[ra["pz"]] = park[2]
                self.data.ctrl[ra["pyaw"]] = 0.0
                continue
            visible_entities.add(pid)
            if t_keys:
                pos_w, yaw = _sample_track(t_keys, frame)
            else:
                pos_w = list(resting["position"])
                yaw = float(resting.get("yaw", 0.0))
            pos_mj = w2m_pos(pos_w)
            self.data.qpos[rq["px"]] = pos_mj[0]
            self.data.qpos[rq["py"]] = pos_mj[1]
            self.data.qpos[rq["pz"]] = pos_mj[2]
            self.data.qpos[rq["pyaw"]] = yaw
            self.data.ctrl[ra["px"]] = pos_mj[0]
            self.data.ctrl[ra["py"]] = pos_mj[1]
            self.data.ctrl[ra["pz"]] = pos_mj[2]
            self.data.ctrl[ra["pyaw"]] = yaw

            limb_tgt = self._desired_limb_targets(pid, frame, shot, tracks)
            for part_k, val in limb_tgt.items():
                if part_k not in rig["qadrs"]:
                    continue
                qinfo, jtype = rig["qadrs"][part_k]
                ainfo = rig["act_ids"][part_k]
                if jtype in ("euler3", "hinge2"):
                    for a, aid, ang in zip(qinfo, ainfo, val):
                        self.data.qpos[a] = ang
                        self.data.ctrl[aid] = ang
                else:
                    self.data.qpos[qinfo] = val
                    self.data.ctrl[ainfo] = val
            # Gravity-compensated root Z setpoint at f0 so standing feet touch floor cleanly without knee compression
            self.data.ctrl[ra["pz"]] = pos_mj[2] + (rig["mass"] * 9.81) / _ROOT_Z_KP

        # 2. Place dynamic 6-DOF props
        for idx_d, (eid, dp) in enumerate(self.dynamic_props.items()):
            ent = ent_map[eid]
            t_keys = tracks.get(eid)
            resting = held.get(eid, ent)
            is_vis = (eid not in hidden) and (bool(t_keys) or resting.get("scene_id") in vis_scenes)
            qadr, mc_id, eq_id = dp["qadr"], dp["mc_id"], dp["eq_id"]
            if not is_vis:
                park = np.array([float(idx_d) * 25.0 + 400.0, -400.0, 50.0])
                self.data.qpos[qadr : qadr + 3] = park
                self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                self.data.mocap_pos[mc_id] = park
                self.data.mocap_quat[mc_id] = [1.0, 0.0, 0.0, 0.0]
                self.data.eq_active[eq_id] = 1
                continue
            visible_entities.add(eid)
            mode = self._prop_mode_at(eid, frame, shot, tracks, visible_entities)
            carry_map = dp.get("carry_eq_by_person") or {}
            active_ceq = -1
            if mode == "attached":
                att = self._active_attachment_at(eid, frame)
                carrier = att["person_id"]
                crq = self.person_rigs[carrier]["root_q"]
                c_pos_w = m2w_pos([self.data.qpos[crq["px"]], self.data.qpos[crq["py"]], self.data.qpos[crq["pz"]]])
                c_yaw = float(self.data.qpos[crq["pyaw"]])
                pos_w, yaw = self._attached_pose_world(eid, c_pos_w, c_yaw, frame=frame)
                active_ceq = carry_map.get(carrier, -1)
                if active_ceq >= 0:
                    self.model.eq_data[active_ceq, 3:6] = [float(att["lat"]), -float(att["fwd"]), float(att["rel_y"])]
                    self.model.eq_data[active_ceq, 6:10] = _yaw_to_quat_mj(float(att.get("yaw_offset", 0.0)))
            elif t_keys:
                pos_w, yaw = _sample_track(t_keys, frame)
            else:
                pos_w = list(resting["position"])
                yaw = float(resting.get("yaw", 0.0))
            pmj = w2m_pos(pos_w)
            qmj = _yaw_to_quat_mj(yaw)
            self.data.qpos[qadr : qadr + 3] = pmj
            self.data.qpos[qadr + 3 : qadr + 7] = qmj
            self.data.mocap_pos[mc_id] = pmj
            self.data.mocap_quat[mc_id] = qmj
            for ceq in carry_map.values():
                self.data.eq_active[ceq] = 0
            if mode == "attached" and active_ceq >= 0:
                self.data.eq_active[eq_id] = 0
                self.data.eq_active[active_ceq] = 1
            elif mode in ("attached", "tracked_moving"):
                self.data.eq_active[eq_id] = 1
            else:
                self.data.eq_active[eq_id] = 0

        mujoco.mj_forward(self.model, self.data)

        # 3. Apply initial arm IK into both qpos and ctrl so arms start smoothly on grip targets
        self._apply_ik_to_controls(frame, shot, visible_entities, set_qpos=True)
        mujoco.mj_forward(self.model, self.data)
        return visible_entities

    def _apply_ik_to_controls(self, frame: int, shot: dict, visible_entities: set[str], *, set_qpos: bool = False) -> None:
        for ev in self._ik_events_for_shot(shot):
            prop_id = ev.get("prop")
            receiver = ev.get("receiver")
            if prop_id not in visible_entities or receiver not in visible_entities:
                continue
            if prop_id in self.released_props and frame >= self.released_props[prop_id]:
                continue
            receiving = 1.0
            if ev.get("giver"):
                span = max(1, shot["end_frame"] - shot["start_frame"])
                overlap = max(1, min(4, span // 14))
                travel = max(2, min(18, span // 3))
                t = int(ev["contact_frame"])
                rel = _smoothstep(frame, t + overlap, t + overlap + travel)
                if ev["giver"] in visible_entities:
                    res = self._compute_arm_ik_targets(ev["giver"], ev["giving_hand"], prop_id, 1.0 - rel, False)
                    if res:
                        self._write_arm_targets(ev["giver"], ev["giving_hand"], res[0], res[1], set_qpos=set_qpos)
                receiving = _smoothstep(frame, t - travel, t - overlap)
            else:
                sf = ev.get("start_frame")
                ef = ev.get("end_frame")
                if sf is not None and sf > shot["start_frame"]:
                    if frame < sf - 10:
                        continue
                    receiving *= _smoothstep(frame, sf - 10, sf + 1)
                if ef is not None and ef < shot["end_frame"] - 1:
                    if frame > ef + 6:
                        continue
                    receiving *= 1.0 - _smoothstep(frame, ef - 1, ef + 5)
            if receiving > 1e-4:
                hands = ev.get("taking_hands") or ["right"]
                for side in hands:
                    res = self._compute_arm_ik_targets(receiver, side, prop_id, receiving, len(hands) > 1)
                    if res:
                        self._write_arm_targets(receiver, side, res[0], res[1], set_qpos=set_qpos)

    def _write_arm_targets(
        self, person_id: str, side: str, sh_euler: tuple[float, float, float], elbow_ang: float, *, set_qpos: bool = False
    ) -> None:
        rig = self.person_rigs[person_id]
        uk, fk = f"upper_arm_{side}", f"forearm_{side}"
        ua_adrs, _ = rig["qadrs"][uk]
        fa_adr, _ = rig["qadrs"][fk]
        ua_acts = rig["act_ids"][uk]
        fa_act = rig["act_ids"][fk]
        for a, aid, ang in zip(ua_adrs, ua_acts, sh_euler):
            self.data.ctrl[aid] = ang
            if set_qpos:
                self.data.qpos[a] = ang
        self.data.ctrl[fa_act] = elbow_ang
        if set_qpos:
            self.data.qpos[fa_adr] = elbow_ang

    def _unembed_free_props_before_settle(self, visible_entities: set[str]) -> None:
        """Gently lift any free-gravity prop that was authored overlapping a table/floor so gravity settle never pops."""
        ent_map = self._entity_map()
        for _ in range(3):
            mujoco.mj_forward(self.model, self.data)
            lifts: dict[str, float] = {}
            for ci in range(self.data.ncon):
                c = self.data.contact[ci]
                depth = -float(c.dist)
                if depth < 0.006:
                    continue
                o1 = self.geom_to_owner.get(int(c.geom1))
                o2 = self.geom_to_owner.get(int(c.geom2))
                if not o1 or not o2:
                    continue
                e1, e2 = o1[0], o2[0]
                if e1 == e2:
                    continue
                normal_mj = np.array(c.frame[:3], dtype=np.float64)
                # In MuJoCo, contact normal points from geom1 -> geom2.
                def _is_free_dyn(ename: str) -> bool:
                    if ename not in self.dynamic_props or ename not in visible_entities:
                        return False
                    dp_i = self.dynamic_props[ename]
                    c_active = any(self.data.eq_active[ceq] != 0 for ceq in (dp_i.get("carry_eq_by_person") or {}).values())
                    return self.data.eq_active[dp_i["eq_id"]] == 0 and not c_active

                if _is_free_dyn(e2):
                    if ent_map.get(e1, {}).get("kind") != "person" and normal_mj[2] > 0.35:
                        lifts[e2] = max(lifts.get(e2, 0.0), depth + 0.008)
                if _is_free_dyn(e1):
                    if ent_map.get(e2, {}).get("kind") != "person" and -normal_mj[2] > 0.35:
                        lifts[e1] = max(lifts.get(e1, 0.0), depth + 0.008)
            if not lifts:
                break
            for eid, dz in lifts.items():
                qadr = self.dynamic_props[eid]["qadr"]
                self.data.qpos[qadr + 2] += min(0.35, dz)
                self.data.qvel[:] = 0.0

    # ------------------------------------------------------------------
    # Full Real Causal mj_step Dynamics Rollout
    # ------------------------------------------------------------------

    def simulate(self) -> dict[str, Any]:
        """
        Execute true sequential MuJoCo rigid-body & articulated-actuator dynamics (`mj_step`)
        across every frame of the shot:
          1) Pre-shot real gravity settling (`SETTLE_STEPS` substeps at f=0),
          2) Frame-by-frame actuator + weld constraint stepping (`SUBSTEPS_PER_FRAME` `mj_step`s / frame),
          3) Records exact simulated `qpos` trajectory + real contact forces (`mj_contactForce`) + obstacle blocks.
        """
        ent_map = self._entity_map()
        self.traj_qpos = []
        total_steps = 0
        max_contact_force_n = 0.0
        settled_props: list[dict[str, Any]] = []
        blocked_actors: dict[str, dict[str, Any]] = {}
        blocked_props: dict[str, dict[str, Any]] = {}
        force6 = np.zeros(6, dtype=np.float64)

        # Initialize frame 0 and run pre-shot real gravity settling!
        vis0 = self._set_kinematic_pose_at(0)
        self._unembed_free_props_before_settle(vis0)
        pre_settle_person_root: dict[str, tuple[float, float, float, float]] = {}
        for pid, rig in self.person_rigs.items():
            if pid in vis0:
                rq = rig["root_q"]
                pre_settle_person_root[pid] = (
                    float(self.data.qpos[rq["px"]]),
                    float(self.data.qpos[rq["py"]]),
                    float(self.data.qpos[rq["pz"]]),
                    float(self.data.qpos[rq["pyaw"]]),
                )
        pre_settle_z: dict[str, float] = {}
        pre_settle_quat: dict[str, np.ndarray] = {}
        for eid, dp in self.dynamic_props.items():
            c_active = any(self.data.eq_active[ceq] != 0 for ceq in (dp.get("carry_eq_by_person") or {}).values())
            if eid in vis0 and self.data.eq_active[dp["eq_id"]] == 0 and not c_active:
                pre_settle_z[eid] = float(self.data.qpos[dp["qadr"] + 2])
                pre_settle_quat[eid] = self.data.qpos[dp["qadr"] + 3 : dp["qadr"] + 7].copy()

        for _ in range(SETTLE_STEPS):
            mujoco.mj_step(self.model, self.data)
            total_steps += 1
        # Prevent pre-shot prop settling from ejecting a person into mid-air or sideways at f=0!
        for pid, (x0, y0, z0, yaw0) in pre_settle_person_root.items():
            rig = self.person_rigs[pid]
            rq, rv = rig["root_q"], rig["root_v"]
            sx, sy, sz = float(self.data.qpos[rq["px"]]), float(self.data.qpos[rq["py"]]), float(self.data.qpos[rq["pz"]])
            if math.hypot(sx - x0, sy - y0) > 0.08 or abs(sz - z0) > 0.10:
                dx_s, dy_s = sx - x0, sy - y0
                d_xy = math.hypot(dx_s, dy_s)
                if d_xy > 0.08:
                    scale = 0.08 / d_xy
                    self.data.qpos[rq["px"]] = x0 + dx_s * scale
                    self.data.qpos[rq["py"]] = y0 + dy_s * scale
                self.data.qpos[rq["pz"]] = max(z0 - 0.04, min(z0 + 0.06, sz))
                self.data.qpos[rq["pyaw"]] = yaw0
                for k_v in ("px", "py", "pz", "pyaw"):
                    self.data.qvel[rv[k_v]] = 0.0
        # Prevent poorly balanced procedural-CAD resting props from falling sideways purely from off-center part CoM
        for eid, z0 in pre_settle_z.items():
            dp = self.dynamic_props[eid]
            qadr, vadr = dp["qadr"], dp["vadr"]
            z1 = float(self.data.qpos[qadr + 2])
            q_now = self.data.qpos[qadr + 3 : qadr + 7]
            up_z = float(_quat_to_mat(q_now)[2, 2])
            if up_z < 0.80:
                self.data.qpos[qadr + 3 : qadr + 7] = pre_settle_quat[eid]
                self.data.qvel[vadr + 3 : vadr + 6] = 0.0
            if abs(z1 - z0) >= 0.002:
                settled_props.append({"entity_id": eid, "dz_m": round(z1 - z0, 4)})
        # Zero tiny residual settle velocities so frame 0 begins calm and grounded
        self.data.qvel[:] *= 0.1
        mujoco.mj_forward(self.model, self.data)

        # Unwrapped yaw tracker per person for smooth continuous turning
        unwrapped_yaw: dict[str, float] = {
            pid: float(self.data.qpos[rig["root_q"]["pyaw"]]) for pid, rig in self.person_rigs.items()
        }
        # Track mid-shot attachment transitions so carry welds ramp smoothly from live prop pose
        # instead of slingshotting a floor prop above the actor's head in 1 frame!
        prev_carry_owner: dict[str, str] = {}
        carry_lift_ramp: dict[str, tuple[int, int, np.ndarray]] = {}
        prev_prop_mode: dict[str, str] = {}
        prop_f0_pos_mj: dict[str, np.ndarray] = {}
        impulsed_props_until: dict[str, int] = {}
        for imp_i in self.impulses:
            ie = imp_i.get("entity_id", "")
            if ie:
                impulsed_props_until[ie] = min(impulsed_props_until.get(ie, self.frame_count), int(imp_i.get("frame", 0)))
        flying_props_map: dict[str, dict[str, Any]] = {}
        for eid_init, dp_init in self.dynamic_props.items():
            if eid_init in vis0:
                prop_f0_pos_mj[eid_init] = self.data.qpos[dp_init["qadr"] : dp_init["qadr"] + 3].copy()
            att0 = self._active_attachment_at(eid_init, 0)
            if att0 and att0.get("person_id") in vis0:
                prev_carry_owner[eid_init] = att0["person_id"]
        # Detect coupled (wheeled_cart -> pushing_person) pairs so pushed carts stay at arm's length
        # right in front of the pusher's hands instead of rolling off autonomously like a ghost cart!
        cart_pushers: dict[str, tuple[str, float]] = {}
        shot0_tracks = {t["entity_id"]: t["keys"] for t in self.shots[0].get("tracks", ())}
        for peid_c in self.dynamic_props:
            if peid_c in self.attached_props or peid_c not in shot0_tracks:
                continue
            if not self._is_wheeled_cart(ent_map.get(peid_c, {})):
                continue
            pks_c = shot0_tracks[peid_c]
            if len(pks_c) < 2:
                continue
            pa_c, _ = _sample_track(pks_c, pks_c[0]["frame"])
            pb_c, _ = _sample_track(pks_c, pks_c[-1]["frame"])
            cdx, cdz = pb_c[0] - pa_c[0], pb_c[2] - pa_c[2]
            clen = math.hypot(cdx, cdz)
            if clen < 0.30:
                continue
            for pid_p in self.person_rigs:
                if pid_p not in shot0_tracks or len(shot0_tracks[pid_p]) < 2:
                    continue
                pa_u, _ = _sample_track(shot0_tracks[pid_p], pks_c[0]["frame"])
                pb_u, _ = _sample_track(shot0_tracks[pid_p], pks_c[-1]["frame"])
                d0_cp = math.hypot(pa_c[0] - pa_u[0], pa_c[2] - pa_u[2])
                udx, udz = pb_u[0] - pa_u[0], pb_u[2] - pa_u[2]
                ulen = math.hypot(udx, udz)
                if 0.30 <= d0_cp <= 1.25 and ulen > 0.30 and (cdx * udx + cdz * udz) / (clen * ulen) > 0.55:
                    cart_pushers[peid_c] = (pid_p, max(0.48, min(0.72, d0_cp)))
                    break

        for f in range(self.frame_count):
            shot = self._shot_at(f)
            tracks = {t["entity_id"]: t["keys"] for t in shot.get("tracks", ())}
            vis_scenes = set(shot.get("visible_scene_ids") or [shot["scene_id"]])
            hidden = set(shot.get("hidden_entity_ids") or ())
            held = shot.get("held_poses") or {}

            # Hard cut transition: re-initialize cleanly at new shot boundary
            if f > 0 and f == shot["start_frame"]:
                vis_cut = self._set_kinematic_pose_at(f)
                self._unembed_free_props_before_settle(vis_cut)
                for _ in range(HARD_CUT_SETTLE_STEPS):
                    mujoco.mj_step(self.model, self.data)
                    total_steps += 1
                self.data.qvel[:] *= 0.1
                for pid, rig in self.person_rigs.items():
                    unwrapped_yaw[pid] = float(self.data.qpos[rig["root_q"]["pyaw"]])

            # Determine visible entities for this frame
            visible_entities: set[str] = set()
            for pid, rig in self.person_rigs.items():
                t_keys = tracks.get(pid)
                resting = held.get(pid, ent_map[pid])
                if (pid not in hidden) and (bool(t_keys) or resting.get("scene_id") in vis_scenes):
                    visible_entities.add(pid)
            for eid, dp in self.dynamic_props.items():
                t_keys = tracks.get(eid)
                resting = held.get(eid, ent_map[eid])
                if (eid not in hidden) and (bool(t_keys) or resting.get("scene_id") in vis_scenes):
                    visible_entities.add(eid)

            # Record frame f=0 settled pose immediately before advancing to f+1, or advance then record for f>0
            if f == 0:
                self.traj_qpos.append(self.data.qpos.copy())
                continue

            # 1. Update person actuator targets (with feedforward velocity compensation on XY!)
            ref_person_xy: dict[str, tuple[float, float]] = {}
            for pid, rig in self.person_rigs.items():
                if pid not in visible_entities:
                    continue
                t_keys = tracks.get(pid)
                resting = held.get(pid, ent_map[pid])
                if t_keys:
                    pos_w, yaw_raw = _sample_track(t_keys, f)
                    vel_w = _sample_track_vel(t_keys, f)
                else:
                    pos_w = list(resting["position"])
                    yaw_raw = float(resting.get("yaw", 0.0))
                    vel_w = [0.0, 0.0, 0.0]

                pos_mj = w2m_pos(pos_w)
                vel_mj = w2m_pos(vel_w)
                prev_y = unwrapped_yaw.get(pid, yaw_raw)
                y_target = prev_y + _wrap_angle(yaw_raw - prev_y)
                unwrapped_yaw[pid] = y_target

                ra = rig["root_a"]
                ff = _ROOT_XY_KV / _ROOT_XY_KP
                # Exact gravity compensation + tiny 1.6cm dynamic swing clearance when walking so toes never stub/buckle knees!
                horiz_spd = math.hypot(vel_mj[0], vel_mj[1])
                is_seated_now = bool(
                    self.person_poses.get(pid, {}).get("pose") == "seated"
                    and (self.person_poses[pid].get("frame_start", -1) < 0 or f >= self.person_poses[pid]["frame_start"])
                    and (self.person_poses[pid].get("frame_end", -1) < 0 or f <= self.person_poses[pid]["frame_end"])
                )
                walk_clear = 0.020 * _smoothstep(horiz_spd, 0.04, 0.22) if not is_seated_now else 0.0
                grav_comp = (rig["mass"] * 9.81) / _ROOT_Z_KP
                self.data.ctrl[ra["px"]] = pos_mj[0] + ff * vel_mj[0]
                self.data.ctrl[ra["py"]] = pos_mj[1] + ff * vel_mj[1]
                self.data.ctrl[ra["pz"]] = pos_mj[2] + grav_comp + walk_clear
                self.data.ctrl[ra["pyaw"]] = y_target
                ref_person_xy[pid] = (float(pos_mj[0]), float(pos_mj[1]))

                limb_tgt = self._desired_limb_targets(pid, f, shot, tracks)
                for part_k, val in limb_tgt.items():
                    if part_k not in rig["act_ids"]:
                        continue
                    ainfo = rig["act_ids"][part_k]
                    if isinstance(ainfo, tuple):
                        for aid, ang in zip(ainfo, val):
                            self.data.ctrl[aid] = ang
                    else:
                        self.data.ctrl[ainfo] = val

            # 2. Update dynamic prop equality weld constraints:
            #    - Attached props use TRUE NEWTONIAN body-to-body `carry__<prop>` weld (person <-> prop)!
            #    - Tracked moving props use compliant `weld__<prop>` mocap tracking.
            #    - Free / released props turn ALL welds OFF -> pure -9.81 m/s^2 gravity & real rigid-body contacts!
            ref_prop_xy: dict[str, tuple[float, float]] = {}
            for eid, dp in self.dynamic_props.items():
                mc_id, eq_id = dp["mc_id"], dp["eq_id"]
                carry_map = dp.get("carry_eq_by_person") or {}
                mode = self._prop_mode_at(eid, f, shot, tracks, visible_entities)
                for ceq in carry_map.values():
                    self.data.eq_active[ceq] = 0
                if mode == "hidden":
                    self.data.eq_active[eq_id] = 1
                elif mode == "attached":
                    att = self._active_attachment_at(eid, f)
                    carrier = att["person_id"] if att else ""
                    carry_eq_id = carry_map.get(carrier, -1)
                    if att and carry_eq_id >= 0:
                        lat_eff = float(att["lat"])
                        fwd_eff = float(att["fwd"])
                        rely_eff = float(att["rel_y"])
                        q_eff = _yaw_to_quat_mj(float(att.get("yaw_offset", 0.0)))
                        t_sec = f / self.fps
                        # Live action-driven prop animation on Newtonian carry weld (hands follow automatically via IK!)
                        for act in self.person_actions.get(carrier, ()):
                            w_act = self._action_weight(f, int(act.get("frame_start", -1)), int(act.get("frame_end", -1)))
                            if w_act <= 1e-4:
                                continue
                            aname = act["action"]
                            af0 = 0 if int(act.get("frame_start", -1)) < 0 else int(act["frame_start"])
                            af1 = self.frame_count - 1 if int(act.get("frame_end", -1)) < 0 else int(act["frame_end"])
                            aphase = (f - af0) / max(1, af1 - af0)
                            if aname == "pour_water" and att.get("mode") != "shoulder_bag":
                                pour_env = (0.35 + 0.65 * math.sin(math.pi * min(1.0, aphase))) * w_act
                                sweep = math.sin(2.0 * math.pi * 0.45 * t_sec)
                                lat_eff += 0.09 * sweep * w_act
                                fwd_eff += 0.11 * pour_env
                                rely_eff += 0.10 * pour_env
                                q_tilt = _quat_axis_angle(np.array([1.0, 0.0, 0.0]), 0.42 * pour_env)
                                q_eff = _quat_mul(q_tilt, q_eff)
                            elif aname == "sit_read_sketch" and att.get("mode") != "shoulder_bag":
                                rely_eff += 0.015 * math.sin(1.6 * t_sec) * w_act
                                lat_eff += 0.012 * math.sin(0.9 * t_sec) * w_act
                                q_tilt = _quat_axis_angle(np.array([0.0, 1.0, 0.0]), 0.07 * math.sin(1.0 * t_sec) * w_act)
                                q_eff = _quat_mul(q_tilt, q_eff)
                            elif aname == "reach_operate" and att.get("mode") != "shoulder_bag":
                                lat_eff += 0.025 * math.sin(1.8 * t_sec) * w_act
                                rely_eff += 0.020 * math.sin(2.4 * t_sec) * w_act
                                q_tilt = _quat_axis_angle(np.array([1.0, 0.0, 0.0]), 0.08 * math.sin(1.8 * t_sec) * w_act)
                                q_eff = _quat_mul(q_tilt, q_eff)
                        # Subtle stride-synced carry bob when carrier is walking
                        c_keys = tracks.get(carrier)
                        if c_keys and len(c_keys) >= 2:
                            c_spd, _c_arc, c_cyc = self._motion_state(c_keys, f, self.person_rigs[carrier]["height"])
                            if c_spd > 0.06:
                                c_amp = _smoothstep(c_spd, 0.06, 0.25)
                                rely_eff += 0.012 * c_amp * math.cos(4.0 * math.pi * c_cyc)
                        # Smooth pickup lift ramp when mid-shot `attach_prop` engages on a resting prop (prevents weld slingshot!)
                        if prev_carry_owner.get(eid) != carrier:
                            crq_l = self.person_rigs[carrier]["root_q"]
                            c_mj = np.array([float(self.data.qpos[crq_l["px"]]), float(self.data.qpos[crq_l["py"]]), float(self.data.qpos[crq_l["pz"]])], dtype=np.float64)
                            c_yaw_l = float(self.data.qpos[crq_l["pyaw"]])
                            p_mj_live = self.data.qpos[dp["qadr"] : dp["qadr"] + 3].copy()
                            diff_l = p_mj_live - c_mj
                            cy_l, sy_l = math.cos(-c_yaw_l), math.sin(-c_yaw_l)
                            start_local = np.array([cy_l * diff_l[0] - sy_l * diff_l[1], sy_l * diff_l[0] + cy_l * diff_l[1], diff_l[2]], dtype=np.float64)
                            tgt_local = np.array([lat_eff, -fwd_eff, rely_eff], dtype=np.float64)
                            jump_d = float(np.linalg.norm(tgt_local - start_local))
                            if jump_d > 0.14:
                                ramp_len = max(12, min(22, int(round(6.0 + jump_d * 14.0))))
                                carry_lift_ramp[eid] = (f, ramp_len, start_local)
                            else:
                                carry_lift_ramp.pop(eid, None)
                            prev_carry_owner[eid] = carrier
                        if eid in carry_lift_ramp:
                            rf0, rlen, sloc = carry_lift_ramp[eid]
                            u_lift = _smoothstep(f, rf0, rf0 + rlen)
                            cur_rel = sloc + u_lift * (np.array([lat_eff, -fwd_eff, rely_eff], dtype=np.float64) - sloc)
                            self.model.eq_data[carry_eq_id, 3:6] = cur_rel
                            if u_lift >= 0.999:
                                carry_lift_ramp.pop(eid, None)
                        else:
                            self.model.eq_data[carry_eq_id, 3:6] = [lat_eff, -fwd_eff, rely_eff]
                        self.model.eq_data[carry_eq_id, 6:10] = q_eff
                        self.data.eq_active[eq_id] = 0
                        self.data.eq_active[carry_eq_id] = 1
                    elif att:
                        prev_carry_owner[eid] = carrier
                        crq = self.person_rigs[carrier]["root_q"]
                        c_keys = tracks.get(carrier)
                        c_ref_y = _sample_track(c_keys, f)[0][1] if c_keys else float(held.get(carrier, ent_map[carrier])["position"][1])
                        c_pos_w = m2w_pos([self.data.qpos[crq["px"]], self.data.qpos[crq["py"]], c_ref_y])
                        c_yaw = float(self.data.qpos[crq["pyaw"]])
                        pos_w, yaw = self._attached_pose_world(eid, c_pos_w, c_yaw, frame=f)
                        self.data.mocap_pos[mc_id] = w2m_pos(pos_w)
                        self.data.mocap_quat[mc_id] = _yaw_to_quat_mj(yaw)
                        self.data.eq_active[eq_id] = 1
                elif mode == "tracked_moving":
                    prev_carry_owner.pop(eid, None)
                    carry_lift_ramp.pop(eid, None)
                    pos_w, yaw = _sample_track(tracks[eid], f)
                    pmj_t = w2m_pos(pos_w)
                    ent_e = ent_map.get(eid, {})
                    sz_e = [float(v) for v in ent_e.get("size", (0.2, 0.2, 0.2))]
                    is_inanimate_small = (
                        not self._is_vehicle(ent_e)
                        and not self._is_wheeled_cart(ent_e)
                        and not self._is_bouncy_ball(ent_e)
                        and max(sz_e) <= 0.85
                        and self.prop_dynamics.get(eid) != "kinematic_guided"
                    )
                    allow_mocap_move = True
                    if is_inanimate_small:
                        # REAL-PHYSICS ANTI-TELEKINESIS GATE:
                        # An inanimate handheld prop CANNOT fly across empty space unless a physical hand is touching it!
                        p_live = self.data.qpos[dp["qadr"] : dp["qadr"] + 3].copy()
                        p_prev_tr, _ = _sample_track(tracks[eid], max(shot["start_frame"], f - 2))
                        p_next_tr, _ = _sample_track(tracks[eid], min(shot["end_frame"] - 1, f + 2))
                        want_move = math.dist(p_prev_tr, p_next_tr) > 0.02 or float(np.linalg.norm(pmj_t - p_live)) > 0.04
                        if want_move:
                            # Compute minimum distance from any visible actor's live hands to the prop's live 3D AABB
                            lo_p, hi_p = [], []
                            for gid_p, (own_e, _own_pt) in self.geom_to_owner.items():
                                if own_e != eid:
                                    continue
                                gp_p = self.data.geom_xpos[gid_p]
                                gm_p = self.data.geom_xmat[gid_p].reshape(3, 3)
                                gt_p = int(self.model.geom_type[gid_p])
                                gsz_p = self.model.geom_size[gid_p]
                                if gt_p in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                                    ext_p = np.abs(gm_p) @ gsz_p
                                elif gt_p == mujoco.mjtGeom.mjGEOM_CYLINDER:
                                    ext_p = np.abs(gm_p) @ np.array([gsz_p[0], gsz_p[0], gsz_p[1]])
                                elif gt_p == mujoco.mjtGeom.mjGEOM_CAPSULE:
                                    ext_p = np.abs(gm_p) @ np.array([gsz_p[0], gsz_p[0], gsz_p[0] + gsz_p[1]])
                                else:
                                    ext_p = np.array([gsz_p[0], gsz_p[0], gsz_p[0]])
                                lo_p.append(gp_p - ext_p)
                                hi_p.append(gp_p + ext_p)
                            if lo_p:
                                b_lo = np.min(np.vstack(lo_p), axis=0)
                                b_hi = np.max(np.vstack(hi_p), axis=0)
                            else:
                                b_lo = p_live - 0.10
                                b_hi = p_live + 0.10
                            min_hg, near_p = 999.0, ""
                            for cand_p, rig_p in self.person_rigs.items():
                                if cand_p not in visible_entities:
                                    continue
                                for hk in ("hand_left", "hand_right", "forearm_left", "forearm_right"):
                                    hbid = rig_p["bids"].get(hk)
                                    if hbid is None:
                                        continue
                                    hp = self.data.xpos[hbid]
                                    clamped = np.minimum(np.maximum(hp, b_lo), b_hi)
                                    d_hp = float(np.linalg.norm(hp - clamped))
                                    if d_hp < min_hg:
                                        min_hg = d_hp
                                        near_p = cand_p
                            if min_hg > 0.28:
                                # Refuse telekinetic force-pull! Let real gravity keep the prop grounded where it sits
                                # until a character's hand physically reaches within 0.28m of it!
                                allow_mocap_move = False
                                self.data.eq_active[eq_id] = 0
                                vadr_tk = dp["vadr"]
                                if prev_prop_mode.get(eid) == "tracked_moving":
                                    self.data.qvel[vadr_tk : vadr_tk + 6] = 0.0
                                w_disp = float(np.linalg.norm(pmj_t - p_live))
                                if w_disp >= 0.14:
                                    rec_tk = flying_props_map.get(eid)
                                    if rec_tk is None or w_disp > rec_tk.get("wanted_disp_m", 0.0):
                                        flying_props_map[eid] = {
                                            "entity_id": eid,
                                            "reason": "telekinetic_unheld_motion",
                                            "frame": f,
                                            "wanted_disp_m": round(w_disp, 2),
                                            "nearest_person": near_p,
                                            "hand_gap_m": round(min_hg, 2),
                                            "hint": (
                                                f"Prop '{eid}' track attempts to move {w_disp:.2f}m through mid-air with NO hand "
                                                f"touching it (nearest hand {near_p} is {min_hg:.2f}m away). Real MuJoCo physics "
                                                f"refused telekinesis so the prop stayed grounded — move the giver/receiver within "
                                                f"arm's reach (nudge_entity) and bind with attach_prop / handoff_give!"
                                            ),
                                        }
                    if allow_mocap_move:
                        # Coupled pushing: never let a pushed wheeled cart roll > push_dist ahead of the person pushing it!
                        if eid in cart_pushers:
                            pusher_id, push_dist = cart_pushers[eid]
                            if pusher_id in visible_entities:
                                prq = self.person_rigs[pusher_id]["root_q"]
                                p_xy = np.array([float(self.data.qpos[prq["px"]]), float(self.data.qpos[prq["py"]])], dtype=np.float64)
                                d_vec = pmj_t[:2] - p_xy
                                d_len = float(np.linalg.norm(d_vec))
                                if d_len > push_dist + 0.08:
                                    pmj_t = pmj_t.copy()
                                    pmj_t[:2] = p_xy + (d_vec / d_len) * (push_dist + 0.08)
                        self.data.mocap_pos[mc_id] = pmj_t
                        self.data.mocap_quat[mc_id] = _yaw_to_quat_mj(yaw)
                        self.data.eq_active[eq_id] = 1
                        ref_prop_xy[eid] = (float(pmj_t[0]), float(pmj_t[1]))
                else:
                    # Calm velocity on unscripted transition from attached/tracked -> free_gravity so props never fly away!
                    if (
                        prev_prop_mode.get(eid) in ("attached", "tracked_moving")
                        and mode == "free_gravity"
                        and not self._is_bouncy_ball(ent_map.get(eid, {}))
                        and eid not in self.released_props
                        and f < impulsed_props_until.get(eid, self.frame_count + 1)
                    ):
                        vadr_c = dp["vadr"]
                        self.data.qvel[vadr_c : vadr_c + 6] = 0.0
                    prev_carry_owner.pop(eid, None)
                    carry_lift_ramp.pop(eid, None)
                    self.data.eq_active[eq_id] = 0
                prev_prop_mode[eid] = mode

            # 3. Update arm IK actuator setpoints from live simulated body/prop positions
            self._apply_ik_to_controls(f, shot, visible_entities, set_qpos=False)

            # 3b. Natural human arm-tuck & foot-step-over reflex: if a walking/lagging person's hand/forearm
            # or foot/shin hooks onto a post, rail, or table leg, tuck the elbow or lift the foot cleanly over it!
            for pid, (rx_mj, ry_mj) in ref_person_xy.items():
                rig = self.person_rigs[pid]
                rq = rig["root_q"]
                lag_now = math.hypot(float(self.data.qpos[rq["px"]]) - rx_mj, float(self.data.qpos[rq["py"]]) - ry_mj)
                if lag_now < 0.08:
                    continue
                snagged_sides: set[str] = set()
                snagged_feet: set[str] = set()
                for ci in range(self.data.ncon):
                    c_i = self.data.contact[ci]
                    o1 = self.geom_to_owner.get(int(c_i.geom1))
                    o2 = self.geom_to_owner.get(int(c_i.geom2))
                    if not o1 or not o2:
                        continue
                    mine, other = (o1, o2) if o1[0] == pid else ((o2, o1) if o2[0] == pid else (None, None))
                    if not mine or other[0] == pid or other[0] in self.attached_props:
                        continue
                    if mine[1] in ("hand_left", "forearm_left"):
                        snagged_sides.add("left")
                    elif mine[1] in ("hand_right", "forearm_right"):
                        snagged_sides.add("right")
                    elif not _FLOOR_PART_RE.search(other[1]):
                        if mine[1] in ("foot_left", "shin_left"):
                            snagged_feet.add("left")
                        elif mine[1] in ("foot_right", "shin_right"):
                            snagged_feet.add("right")
                for side in snagged_sides:
                    sgn = -1.0 if side == "left" else 1.0
                    self._write_arm_targets(pid, side, (-0.12, 0.0, -0.18 * sgn), -1.45, set_qpos=False)
                for side in snagged_feet:
                    th_aid = rig["act_ids"].get(f"thigh_{side}")
                    sh_aid = rig["act_ids"].get(f"shin_{side}")
                    if isinstance(th_aid, int) and isinstance(sh_aid, int):
                        self.data.ctrl[th_aid] = -0.58
                        self.data.ctrl[sh_aid] = 0.85

            # 4. Apply any explicit LLM-authored physical velocity impulse on this frame
            for imp in self.impulses:
                if int(imp.get("frame", -1)) == f:
                    ieid = imp.get("entity_id", "")
                    if ieid in self.dynamic_props:
                        dp = self.dynamic_props[ieid]
                        self.data.eq_active[dp["eq_id"]] = 0
                        for ceq in (dp.get("carry_eq_by_person") or {}).values():
                            self.data.eq_active[ceq] = 0
                        v_mj = w2m_pos([imp.get("vx", 0.0), imp.get("vy", 0.0), imp.get("vz", 0.0)])
                        self.data.qvel[dp["vadr"] : dp["vadr"] + 3] += v_mj

            # 5. Step REAL MuJoCo dynamics (`SUBSTEPS_PER_FRAME` substeps of `mj_step`!)
            for _ in range(SUBSTEPS_PER_FRAME):
                mujoco.mj_step(self.model, self.data)
                total_steps += 1

            # 5a. Anti-flyaway velocity guard for non-ball, non-impulsed, non-released dynamic props:
            # prevents accidental contact-penetration impulses from launching handheld/tabletop props across the room!
            for peid, dp_f in self.dynamic_props.items():
                if peid not in visible_entities:
                    continue
                if self._is_bouncy_ball(ent_map.get(peid, {})) or peid in self.released_props:
                    continue
                if f >= impulsed_props_until.get(peid, self.frame_count + 1):
                    continue
                qadr_f, vadr_f = dp_f["qadr"], dp_f["vadr"]
                lin_v = self.data.qvel[vadr_f : vadr_f + 3]
                ang_v = self.data.qvel[vadr_f + 3 : vadr_f + 6]
                lin_spd = float(np.linalg.norm(lin_v))
                ang_spd = float(np.linalg.norm(ang_v))
                pmode_now = prev_prop_mode.get(peid, "free_gravity")
                max_lin = 1.4 if pmode_now == "free_gravity" else 2.4
                if lin_spd > max_lin:
                    self.data.qvel[vadr_f : vadr_f + 3] = lin_v * (max_lin / lin_spd)
                if ang_spd > 4.0:
                    self.data.qvel[vadr_f + 3 : vadr_f + 6] = ang_v * (4.0 / ang_spd)
                # Record telemetry if an untracked resting prop still gets dislodged or flies unexpectedly
                if pmode_now == "free_gravity" and peid in prop_f0_pos_mj and peid not in tracks:
                    cur_p = self.data.qpos[qadr_f : qadr_f + 3]
                    drift = float(np.linalg.norm(cur_p - prop_f0_pos_mj[peid]))
                    if drift > 0.42 or lin_spd > 1.8:
                        rec_f = flying_props_map.get(peid)
                        if rec_f is None or drift > rec_f["max_drift_m"]:
                            flying_props_map[peid] = {
                                "entity_id": peid,
                                "frame": f,
                                "max_drift_m": round(drift, 3),
                                "peak_speed_mps": round(max(lin_spd, rec_f["peak_speed_mps"] if rec_f else 0.0), 2),
                            }

            # 5b. Preserve upright resting stability for gently placed procedural-CAD vessels/props
            # (only after `place_on_surface`, never overriding explicit `release_prop` or `apply_impulse` drops!)
            # AND keep rolling wheeled carts upright on flat floors so 4-wheeled trolleys never do wheelies!
            for peid, dp_pl in self.dynamic_props.items():
                if peid in self.released_props:
                    continue
                is_placed_free = (
                    peid in self.placed_props
                    and f >= self.placed_props[peid]
                    and self.data.eq_active[dp_pl["eq_id"]] == 0
                    and not any(self.data.eq_active[ceq] != 0 for ceq in (dp_pl.get("carry_eq_by_person") or {}).values())
                )
                is_rolling_cart = self._is_wheeled_cart(ent_map.get(peid, {}))
                if not is_placed_free and not is_rolling_cart:
                    continue
                qadr, vadr = dp_pl["qadr"], dp_pl["vadr"]
                if is_rolling_cart:
                    self.data.qvel[vadr + 3 : vadr + 5] *= 0.15
                else:
                    self.data.qvel[vadr + 3 : vadr + 6] *= 0.25
                q_now = self.data.qpos[qadr + 3 : qadr + 7]
                rmat = _quat_to_mat(q_now)
                thresh_up = 0.96 if is_rolling_cart else 0.92
                if float(rmat[2, 2]) < thresh_up:
                    yaw_now = math.atan2(float(rmat[1, 0]), float(rmat[0, 0]))
                    self.data.qpos[qadr + 3 : qadr + 7] = _yaw_to_quat_mj(yaw_now)
                    self.data.qvel[vadr + 3 : vadr + 5] = 0.0
                    if not is_rolling_cart:
                        self.data.qvel[vadr + 5] = 0.0
                    mujoco.mj_forward(self.model, self.data)

            # 6. Collect real contact forces & detect if any actor was physically blocked by a solid obstacle
            for ci in range(self.data.ncon):
                mujoco.mj_contactForce(self.model, self.data, ci, force6)
                fn = float(np.linalg.norm(force6[:3]))
                if fn > max_contact_force_n:
                    max_contact_force_n = fn

            for pid, (rx_mj, ry_mj) in ref_person_xy.items():
                rq = self.person_rigs[pid]["root_q"]
                sx_mj = float(self.data.qpos[rq["px"]])
                sy_mj = float(self.data.qpos[rq["py"]])
                lag = math.hypot(sx_mj - rx_mj, sy_mj - ry_mj)
                if lag > 0.16:
                    # Identify obstacle & exact outward horizontal push normal (from blocker -> person!)
                    blocker = ""
                    stuck_part = ""
                    n_mj = np.zeros(3, dtype=np.float64)
                    for ci in range(self.data.ncon):
                        c_i = self.data.contact[ci]
                        o1 = self.geom_to_owner.get(int(c_i.geom1))
                        o2 = self.geom_to_owner.get(int(c_i.geom2))
                        if not o1 or not o2:
                            continue
                        if o1[0] == pid and o2[0] != pid and not _FLOOR_PART_RE.search(o2[1]):
                            blocker = f"{o2[0]}.{o2[1]}"
                            stuck_part = o1[1]
                            # c.frame[:3] points geom1 -> geom2 (person -> blocker), so outward is -c.frame[:3]
                            n_mj = -np.array(c_i.frame[:3], dtype=np.float64)
                            break
                        if o2[0] == pid and o1[0] != pid and not _FLOOR_PART_RE.search(o1[1]):
                            blocker = f"{o1[0]}.{o1[1]}"
                            stuck_part = o2[1]
                            n_mj = np.array(c_i.frame[:3], dtype=np.float64)
                            break
                    h_norm = math.hypot(float(n_mj[0]), float(n_mj[1]))
                    if h_norm > 0.15:
                        n_w = m2w_pos([float(n_mj[0]) / h_norm, float(n_mj[1]) / h_norm, 0.0])
                        push_w = [round(n_w[0], 3), 0.0, round(n_w[2], 3)]
                        sug_nudge = {"dx": round(n_w[0] * 0.35, 2), "dz": round(n_w[2] * 0.35, 2)}
                    else:
                        push_w = [0.0, 0.0, 0.0]
                        sug_nudge = None
                    prev_b = blocked_actors.get(pid)
                    if prev_b is None:
                        blocked_actors[pid] = {
                            "entity_id": pid,
                            "max_lag_m": round(lag, 3),
                            "frame": f,
                            "first_stuck_frame": f,
                            "last_stuck_frame": f,
                            "blocker": blocker,
                            "stuck_part": stuck_part,
                            "push_normal_world": push_w,
                            **({"suggested_clear_nudge": sug_nudge} if sug_nudge else {}),
                        }
                    else:
                        prev_b["last_stuck_frame"] = f
                        if not prev_b["blocker"] and blocker:
                            prev_b["blocker"] = blocker
                            prev_b["stuck_part"] = stuck_part
                            prev_b["push_normal_world"] = push_w
                            if sug_nudge:
                                prev_b["suggested_clear_nudge"] = sug_nudge
                        if lag > prev_b["max_lag_m"]:
                            prev_b["max_lag_m"] = round(lag, 3)
                            prev_b["frame"] = f
                            if blocker:
                                prev_b["blocker"] = blocker
                                prev_b["stuck_part"] = stuck_part
                                if h_norm > 0.15:
                                    prev_b["push_normal_world"] = push_w
                                    prev_b["suggested_clear_nudge"] = sug_nudge

            for peid, (rx_mj, ry_mj) in ref_prop_xy.items():
                dp_p = self.dynamic_props[peid]
                sx_mj = float(self.data.qpos[dp_p["qadr"]])
                sy_mj = float(self.data.qpos[dp_p["qadr"] + 1])
                lag = math.hypot(sx_mj - rx_mj, sy_mj - ry_mj)
                if lag > 0.20:
                    blocker = ""
                    n_mj = np.zeros(3, dtype=np.float64)
                    for ci in range(self.data.ncon):
                        c_i = self.data.contact[ci]
                        o1 = self.geom_to_owner.get(int(c_i.geom1))
                        o2 = self.geom_to_owner.get(int(c_i.geom2))
                        if not o1 or not o2:
                            continue
                        if o1[0] == peid and o2[0] != peid and ent_map.get(o2[0], {}).get("kind") != "person" and not _FLOOR_PART_RE.search(o2[1]):
                            blocker = f"{o2[0]}.{o2[1]}"
                            n_mj = -np.array(c_i.frame[:3], dtype=np.float64)
                            break
                        if o2[0] == peid and o1[0] != peid and ent_map.get(o1[0], {}).get("kind") != "person" and not _FLOOR_PART_RE.search(o1[1]):
                            blocker = f"{o1[0]}.{o1[1]}"
                            n_mj = np.array(c_i.frame[:3], dtype=np.float64)
                            break
                    h_norm = math.hypot(float(n_mj[0]), float(n_mj[1]))
                    push_w = [0.0, 0.0, 0.0]
                    if h_norm > 0.15:
                        nw = m2w_pos([float(n_mj[0]) / h_norm, float(n_mj[1]) / h_norm, 0.0])
                        push_w = [round(nw[0], 3), 0.0, round(nw[2], 3)]
                    prev_bp = blocked_props.get(peid)
                    if prev_bp is None:
                        blocked_props[peid] = {
                            "entity_id": peid,
                            "max_lag_m": round(lag, 3),
                            "frame": f,
                            "first_stuck_frame": f,
                            "last_stuck_frame": f,
                            "blocker": blocker,
                            "push_normal_world": push_w,
                        }
                    else:
                        prev_bp["last_stuck_frame"] = f
                        if lag > prev_bp["max_lag_m"]:
                            prev_bp["max_lag_m"] = round(lag, 3)
                            prev_bp["frame"] = f
                            if blocker:
                                prev_bp["blocker"] = blocker
                                if h_norm > 0.15:
                                    prev_bp["push_normal_world"] = push_w

            self.traj_qpos.append(self.data.qpos.copy())

        # Detect crab-walking / yaw-vs-travel misalignment across walking persons
        walk_issues: list[dict[str, Any]] = []
        if self.shots:
            shot0_w = self.shots[0]
            for tr in shot0_w.get("tracks", ()):
                pid_w = tr["entity_id"]
                if pid_w not in self.person_rigs:
                    continue
                ks = tr.get("keys") or []
                for ka, kb in zip(ks, ks[1:]):
                    dx = float(kb["position"][0]) - float(ka["position"][0])
                    dz = float(kb["position"][2]) - float(ka["position"][2])
                    dist = math.hypot(dx, dz)
                    dt = (kb["frame"] - ka["frame"]) / self.fps
                    if dist < 0.55 or dt <= 0 or (dist / dt) < 0.22:
                        continue
                    travel_yaw = math.atan2(dx, dz)
                    mid_yaw = float(ka.get("yaw", 0.0)) + 0.5 * _wrap_angle(float(kb.get("yaw", 0.0)) - float(ka.get("yaw", 0.0)))
                    err_rad = _wrap_angle(travel_yaw - mid_yaw)
                    if abs(math.degrees(err_rad)) > 55.0:
                        walk_issues.append({
                            "entity_id": pid_w,
                            "issue": "crab_walk_yaw_mismatch",
                            "frame_start": int(ka["frame"]),
                            "frame_end": int(kb["frame"]),
                            "travel_m": round(dist, 2),
                            "yaw_error_deg": round(math.degrees(err_rad), 1),
                            "suggested_dyaw_deg": round(math.degrees(err_rad), 1),
                        })
                        break

        self.sim_metrics = {
            "solver": "mujoco_mj_step_implicitfast",
            "substeps_per_frame": SUBSTEPS_PER_FRAME,
            "timestep_s": round(TIMESTEP, 6),
            "total_mj_steps": total_steps,
            "gravity_mps2": -9.81,
            "dynamic_persons": len(self.person_rigs),
            "dynamic_props": len(self.dynamic_props),
            "max_contact_force_n": round(max_contact_force_n, 2),
            "settled_props": settled_props[:20],
            "blocked_actors": sorted(blocked_actors.values(), key=lambda b: -b["max_lag_m"]),
            "blocked_props": sorted(blocked_props.values(), key=lambda b: -b["max_lag_m"]),
            "flying_props": sorted(flying_props_map.values(), key=lambda b: -float(b.get("max_drift_m", b.get("wanted_disp_m", 0.0)))),
            "walk_issues": walk_issues,
        }
        self._sim_dirty = False
        return self.sim_metrics

    def set_frame(self, frame: int) -> dict:
        """Load the exact `mj_step`-simulated MuJoCo state for `frame` and position the perspective camera."""
        if self._sim_dirty or len(self.traj_qpos) != self.frame_count:
            self.simulate()
        frame = max(0, min(self.frame_count - 1, int(frame)))
        shot = self._shot_at(frame)

        self.data.qpos[:] = self.traj_qpos[frame]
        self.data.qvel[:] = 0.0

        # Exact MuJoCo perspective camera matching Three.js (position, target, fov)
        cam_pos_w, cam_tgt_w, cam_fov = _sample_camera(shot["camera"], frame)
        P = w2m_pos(cam_pos_w)
        T = w2m_pos(cam_tgt_w)
        fwd = T - P
        flen = float(np.linalg.norm(fwd))
        fwd = fwd / flen if flen > 1e-6 else np.array([0.0, 1.0, 0.0])
        up = np.array([0.0, 0.0, 1.0])
        x_cam = np.cross(fwd, up)
        if np.linalg.norm(x_cam) < 1e-5:
            x_cam = np.array([1.0, 0.0, 0.0])
        x_cam = x_cam / np.linalg.norm(x_cam)
        z_cam = -fwd
        y_cam = np.cross(z_cam, x_cam)
        R_cam = np.column_stack([x_cam, y_cam, z_cam])
        q_cam = _mat_to_quat_wxyz(R_cam)

        self.model.cam_pos[self.cam_id] = P
        self.model.cam_quat[self.cam_id] = q_cam
        self.model.cam_fovy[self.cam_id] = cam_fov

        mujoco.mj_forward(self.model, self.data)

        # Automatic camera-side room-wall culling (matches Three.js backface-culled interior walls when camera is
        # placed outside or grazing an enclosing room shell wall looking inward!).
        if hasattr(self, "_orig_geom_alpha"):
            self.model.geom_rgba[:, 3] = self._orig_geom_alpha
            ent_map = self._entity_map()
            culled_walls: set[tuple[str, str]] = set()
            ray_dirs = [
                fwd,
                (fwd + 0.18 * x_cam) / max(1e-6, float(np.linalg.norm(fwd + 0.18 * x_cam))),
                (fwd - 0.18 * x_cam) / max(1e-6, float(np.linalg.norm(fwd - 0.18 * x_cam))),
                (fwd + 0.12 * y_cam) / max(1e-6, float(np.linalg.norm(fwd + 0.12 * y_cam))),
                (fwd - 0.12 * y_cam) / max(1e-6, float(np.linalg.norm(fwd - 0.12 * y_cam))),
            ]
            for rdir in ray_dirs:
                p_cur = P.copy()
                rem = flen * 0.88
                for _ in range(3):
                    if rem <= 0.05:
                        break
                    gid_hit = np.array([-1], dtype=np.int32)
                    hd = mujoco.mj_ray(self.model, self.data, p_cur, rdir, None, 1, -1, gid_hit)
                    if hd <= 0.0 or hd >= rem:
                        break
                    gid = int(gid_hit[0])
                    own = self.geom_to_owner.get(gid)
                    if not own:
                        break
                    eid_h, part_h = own
                    ent_h = ent_map.get(eid_h, {})
                    is_shell_wall = (
                        (eid_h.endswith("_shell") or ent_h.get("kind") == "architecture")
                        and bool(re.search(r"wall|ceiling|roof|facade|back|front|side", part_h, re.I))
                        and not re.search(r"floor|ground|window|glass|door|pillar|column|post", part_h, re.I)
                    )
                    if is_shell_wall:
                        self.model.geom_rgba[gid, 3] = 0.0
                        # Also cull sibling panels of the exact same wall segment (e.g. wall_1_0, wall_1_1)
                        m_wall = re.match(r"^(wall_\d+|front_wall|back_wall|left_wall|right_wall)", part_h, re.I)
                        if m_wall:
                            culled_walls.add((eid_h, m_wall.group(1).lower()))
                        p_cur = p_cur + (hd + 0.03) * rdir
                        rem -= hd + 0.03
                    else:
                        break
            if culled_walls:
                for gid, (eid_g, part_g) in self.geom_to_owner.items():
                    pl = part_g.lower()
                    if any(eid_g == ce and pl.startswith(cp) for ce, cp in culled_walls):
                        self.model.geom_rgba[gid, 3] = 0.0

        return {
            "frame": frame,
            "time": frame / self.fps,
            "scene_id": shot["scene_id"],
            "visible_scene_ids": list(shot.get("visible_scene_ids") or [shot["scene_id"]]),
            "hard_cut": frame != 0 and frame == shot["start_frame"],
            "position": cam_pos_w,
            "target": cam_tgt_w,
            "fov": cam_fov,
        }

    # ------------------------------------------------------------------
    # MuJoCo Physics Telemetry (Real Dynamics + Exact Contacts + Raycast)
    # ------------------------------------------------------------------

    def _attached_hand_pairs(self, frame: int) -> set[tuple[str, str]]:
        shot = self._shot_at(frame)
        pairs: set[tuple[str, str]] = set()
        for ev in shot.get("hand_contacts") or ():
            if ev.get("prop") and ev.get("receiver"):
                pairs.add((ev["receiver"], ev["prop"]))
                pairs.add((ev["prop"], ev["receiver"]))
            if ev.get("prop") and ev.get("giver"):
                pairs.add((ev["giver"], ev["prop"]))
                pairs.add((ev["prop"], ev["giver"]))
        for pid, raw_att in self.attached_props.items():
            segs = raw_att if isinstance(raw_att, list) else [raw_att]
            for att in segs:
                pairs.add((att["person_id"], pid))
                pairs.add((pid, att["person_id"]))
        return pairs

    def inspect_physics(self, *, sample_step: int = 12, min_depth: float = 0.018) -> dict[str, Any]:
        """Run full `mj_step` rollout (if dirty) and inspect exact contacts, contact forces, and blocked actors."""
        if self._sim_dirty or len(self.traj_qpos) != self.frame_count:
            self.simulate()

        frames = sorted(set(range(0, self.frame_count, max(1, sample_step))) | {self.frame_count - 1})
        grouped: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        ent_map = self._entity_map()

        for f in frames:
            self.set_frame(f)
            shot = self._shot_at(f)
            hidden_set = set(shot.get("hidden_entity_ids") or ())
            hand_pairs = self._attached_hand_pairs(f)
            for ci in range(self.data.ncon):
                c = self.data.contact[ci]
                depth = -float(c.dist)
                if depth < min_depth:
                    continue
                o1 = self.geom_to_owner.get(int(c.geom1))
                o2 = self.geom_to_owner.get(int(c.geom2))
                if not o1 or not o2:
                    continue
                e1, p1 = o1
                e2, p2 = o2
                if e1 == e2 or e1 in hidden_set or e2 in hidden_set:
                    continue
                k1 = ent_map.get(e1, {}).get("kind", "architecture")
                k2 = ent_map.get(e2, {}).get("kind", "architecture")
                if k1 != "person" and k2 != "person":
                    st1 = (ent_map.get(e1, {}).get("structure_type") or "").lower()
                    st2 = (ent_map.get(e2, {}).get("structure_type") or "").lower()
                    if "lamp" in st1 or "lamp" in st2 or "lamp" in e1.lower() or "lamp" in e2.lower():
                        continue
                if (_FLOOR_PART_RE.search(p1) and p2.startswith("foot_")) or (_FLOOR_PART_RE.search(p2) and p1.startswith("foot_")):
                    if depth < 0.06:
                        continue
                if (e1, e2) in hand_pairs:
                    if p1.startswith(("hand_", "forearm_")) or p2.startswith(("hand_", "forearm_")):
                        if depth < 0.08:
                            continue
                normal_mj = np.array(c.frame[:3], dtype=np.float64)
                if k1 == "architecture" and k2 != "architecture":
                    e1, p1, e2, p2 = e2, p2, e1, p1
                    normal_mj = -normal_mj
                key = (e1, p1, e2, p2)
                normal_w = [round(v, 3) for v in m2w_pos(normal_mj)]
                rec = grouped.get(key)
                if rec is None:
                    grouped[key] = {
                        "entity_a": e1,
                        "part_a": p1,
                        "entity_b": e2,
                        "part_b": p2,
                        "max_penetration_m": round(depth, 4),
                        "first_frame": f,
                        "last_frame": f,
                        "push_normal_world": normal_w,
                    }
                else:
                    rec["last_frame"] = f
                    if depth > rec["max_penetration_m"]:
                        rec["max_penetration_m"] = round(depth, 4)
                        rec["push_normal_world"] = normal_w

        penetrations = sorted(grouped.values(), key=lambda r: -r["max_penetration_m"])

        self.set_frame(0)
        cam_p_mj = self.model.cam_pos[self.cam_id]
        cam_t_mj = w2m_pos(self.shots[0]["camera"][0]["target"])
        ray_dir = cam_t_mj - cam_p_mj
        ray_len = float(np.linalg.norm(ray_dir))
        cam_blocked = None
        if ray_len > 0.2:
            geomid = np.array([-1], dtype=np.int32)
            hit_d = mujoco.mj_ray(self.model, self.data, cam_p_mj, ray_dir / ray_len, None, 1, -1, geomid)
            if 0.0 < hit_d < 0.40 and int(geomid[0]) in self.geom_to_owner:
                be, bp = self.geom_to_owner[int(geomid[0])]
                cam_blocked = {"blocker": f"{be}.{bp}", "distance_m": round(float(hit_d), 3)}

        # Measure any detached/missed hand-to-prop grasps (> 6cm surface gap at midpoint of hold)
        grasp_gaps: list[dict[str, Any]] = []
        if self.shots and self.traj_qpos:
            n_f = len(self.traj_qpos)
            for ev in self._ik_events_for_shot(self.shots[0]):
                prop_id = ev.get("prop")
                rec = ev.get("receiver")
                if not prop_id or rec not in self.person_rigs:
                    continue
                sf = int(ev.get("start_frame", 0) or 0)
                ef = int(ev.get("end_frame", n_f - 1) if ev.get("end_frame") is not None else n_f - 1)
                if ev.get("contact_frame") is not None:
                    sf = int(ev["contact_frame"])
                sf = max(0, min(n_f - 1, sf))
                ef = max(sf, min(n_f - 1, ef))
                rel_f = self.released_props.get(prop_id)
                if rel_f is not None:
                    ef = min(ef, max(sf, rel_f - 2))
                mid = (sf + ef) // 2
                self.data.qpos[:] = self.traj_qpos[mid]
                mujoco.mj_forward(self.model, self.data)
                lo_l, hi_l = [], []
                for gid, (eid_g, _pg) in self.geom_to_owner.items():
                    if eid_g != prop_id:
                        continue
                    gp = self.data.geom_xpos[gid]
                    gm = self.data.geom_xmat[gid].reshape(3, 3)
                    gt = int(self.model.geom_type[gid])
                    sz = self.model.geom_size[gid]
                    if gt in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                        ext = np.abs(gm) @ sz
                    elif gt == mujoco.mjtGeom.mjGEOM_CYLINDER:
                        ext = np.abs(gm) @ np.array([sz[0], sz[0], sz[1]])
                    elif gt == mujoco.mjtGeom.mjGEOM_CAPSULE:
                        ext = np.abs(gm) @ np.array([sz[0], sz[0], sz[0] + sz[1]])
                    else:
                        ext = np.array([sz[0], sz[0], sz[0]])
                    lo_l.append(gp - ext)
                    hi_l.append(gp + ext)
                if not lo_l:
                    continue
                lo_b, hi_b = np.min(np.vstack(lo_l), axis=0), np.max(np.vstack(hi_l), axis=0)
                for side in ev.get("taking_hands") or ["right"]:
                    h_bid = self.person_rigs[rec]["bids"].get(f"hand_{side}")
                    if h_bid is None:
                        continue
                    hp = self.data.xpos[h_bid]
                    g_cm = float(np.linalg.norm(hp - np.minimum(np.maximum(hp, lo_b), hi_b))) * 100.0
                    if g_cm > 6.0:
                        grasp_gaps.append({
                            "person_id": rec,
                            "side": side,
                            "prop_id": prop_id,
                            "gap_cm": round(g_cm, 1),
                            "frame": mid,
                        })

        # Detect small unheld props levitating/rising in mid-air without any actor attachment or hand contact
        flying_all = list(self.sim_metrics.get("flying_props") or ())
        already_flagged = {fp.get("entity_id") for fp in flying_all}
        if self.shots and self.traj_qpos:
            shot0 = self.shots[0]
            hidden0 = set(shot0.get("hidden_entity_ids") or ())
            hc_props = {
                ev.get("prop")
                for ev in (list(shot0.get("hand_contacts") or ()) + list(shot0.get("carry_bindings") or ()))
                if ev.get("prop")
            }
            impulsed_ids = {imp.get("entity_id") for imp in self.impulses}
            for tr in shot0.get("tracks") or ():
                pr_id = tr.get("entity_id")
                if (
                    not pr_id
                    or pr_id in hidden0
                    or pr_id in already_flagged
                    or pr_id in self.attached_props
                    or pr_id in hc_props
                    or pr_id in impulsed_ids
                    or pr_id in self.released_props
                ):
                    continue
                ent_pr = ent_map.get(pr_id)
                if not ent_pr or ent_pr.get("kind") != "prop" or self._is_bouncy_ball(ent_pr):
                    continue
                pr_sz = ent_pr.get("size") or [0.2, 0.2, 0.2]
                if max(float(v) for v in pr_sz) > 0.55:
                    continue
                keys_pr = tr.get("keys") or ()
                if len(keys_pr) < 2:
                    continue
                ys_pr = [float(k["position"][1]) for k in keys_pr if k.get("position")]
                if not ys_pr:
                    continue
                y_min, y_max = min(ys_pr), max(ys_pr)
                rise_m = y_max - y_min
                if rise_m >= 0.30 and y_max >= 1.05:
                    peak_k = max(keys_pr, key=lambda k: float(k["position"][1]) if k.get("position") else -999.0)
                    pf_lev = max(0, min(len(self.traj_qpos) - 1, int(peak_k.get("frame", len(self.traj_qpos) - 1))))
                    pk_pos = np.array(peak_k["position"], dtype=np.float64)
                    self.data.qpos[:] = self.traj_qpos[pf_lev]
                    mujoco.mj_forward(self.model, self.data)
                    best_p, best_d = "", 999.0
                    for cand_p, rig_p in self.person_rigs.items():
                        if cand_p in hidden0:
                            continue
                        for hk in ("hand_right", "hand_left", "chest"):
                            bid_h = rig_p["bids"].get(hk)
                            if bid_h is not None:
                                hw = m2w_pos(self.data.xpos[bid_h])
                                d_h = float(np.linalg.norm(hw - pk_pos))
                                if d_h < best_d:
                                    best_d = d_h
                                    best_p = cand_p
                    if best_d > 0.24:
                        flying_all.append({
                            "entity_id": pr_id,
                            "reason": "unheld_levitating",
                            "rise_m": round(rise_m, 2),
                            "peak_y_m": round(y_max, 2),
                            "nearest_person": best_p,
                            "hand_gap_m": round(best_d, 2),
                            "hint": (
                                f"Small prop rises {rise_m:.2f}m into mid-air with nobody holding it "
                                f"(nearest actor {best_p} hand is {best_d:.2f}m away) — call attach_prop("
                                f"entity_id='{pr_id}', target_entity='{best_p}', mode='right_hand'|'two_hand_front') or place_prop!"
                            ),
                        })

        return {
            **self.sim_metrics,
            "flying_props": flying_all,
            "penetration_count": len(penetrations),
            "max_penetration_m": penetrations[0]["max_penetration_m"] if penetrations else 0.0,
            "penetrations": penetrations[:25],
            "grasp_gaps": grasp_gaps,
            "camera_blocker": cam_blocked,
        }

    # ------------------------------------------------------------------
    # MuJoCo Interactive Tool Primitives (Callable by LLM!)
    # ------------------------------------------------------------------

    def _entity_surface_bounds_world(self, entity_id: str) -> tuple[float, float, float, float, float, float] | None:
        xs, ys, zs = [], [], []
        for gid, (eid, _pid) in self.geom_to_owner.items():
            if eid != entity_id:
                continue
            pos = self.data.geom_xpos[gid]
            mat = self.data.geom_xmat[gid].reshape(3, 3)
            gtype = int(self.model.geom_type[gid])
            sz = self.model.geom_size[gid]
            if gtype == mujoco.mjtGeom.mjGEOM_BOX or gtype == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                ext = np.abs(mat) @ sz
            elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
                ext = np.abs(mat) @ np.array([sz[0], sz[0], sz[1]])
            elif gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
                ext = np.abs(mat) @ np.array([sz[0], sz[0], sz[0] + sz[1]])
            else:
                ext = np.array([sz[0], sz[0], sz[0]])
            lo_w = m2w_pos(pos - ext)
            hi_w = m2w_pos(pos + ext)
            xs.extend([min(lo_w[0], hi_w[0]), max(lo_w[0], hi_w[0])])
            ys.extend([min(lo_w[1], hi_w[1]), max(lo_w[1], hi_w[1])])
            zs.extend([min(lo_w[2], hi_w[2]), max(lo_w[2], hi_w[2])])
        if not xs:
            return None
        return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))

    def _seat_top_world_y(self, support_id: str, px_w: float, pz_w: float) -> tuple[float, tuple[float, float, float, float]]:
        self._set_kinematic_pose_at(0)
        bounds = self._entity_surface_bounds_world(support_id)
        if not bounds:
            return 0.44, (px_w - 0.5, px_w + 0.5, pz_w - 0.3, pz_w + 0.3)
        x0, x1, y0, y1, z0, z1 = bounds
        best_y = None
        for dz in (0.0, 0.08, -0.08, 0.14):
            ray_p = w2m_pos([max(x0 + 0.05, min(x1 - 0.05, px_w)), min(y1 - 0.02, y0 + 0.62), max(z0 + 0.05, min(z1 - 0.05, pz_w + dz))])
            ray_d = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            geomid = np.array([-1], dtype=np.int32)
            dist = mujoco.mj_ray(self.model, self.data, ray_p, ray_d, None, 1, -1, geomid)
            if dist > 0 and int(geomid[0]) in self.geom_to_owner and self.geom_to_owner[int(geomid[0])][0] == support_id:
                hit_y = float((ray_p + dist * ray_d)[2])
                if 0.25 <= hit_y <= 0.62:
                    best_y = hit_y if best_y is None else min(best_y, hit_y)
        seat_y = best_y if best_y is not None else min(0.46, y0 + 0.52 * (y1 - y0))
        return seat_y, (x0, x1, z0, z1)

    def _ensure_track_window_keys(self, keys: list[dict], frame_start: int, frame_end: int) -> None:
        if frame_start < 0 and frame_end < 0:
            return
        lo = max(0, frame_start) if frame_start >= 0 else 0
        hi = min(self.frame_count - 1, frame_end) if frame_end >= 0 else self.frame_count - 1
        if lo > hi:
            lo, hi = hi, lo
        existing = {int(k["frame"]) for k in keys}
        to_insert: list[int] = []
        if lo > 0 and (lo - 1) not in existing and lo not in existing:
            to_insert.append(max(0, lo - 4))
        if lo not in existing:
            to_insert.append(lo)
        if hi not in existing:
            to_insert.append(hi)
        if hi < self.frame_count - 1 and (hi + 1) not in existing and hi not in existing:
            to_insert.append(min(self.frame_count - 1, hi + 4))
        new_pts = []
        for f in sorted(set(to_insert)):
            if f in existing:
                continue
            pos, yaw = _sample_track(keys, f)
            new_pts.append({"frame": f, "position": [round(float(v), 4) for v in pos], "yaw": round(float(yaw), 4)})
            existing.add(f)
        if new_pts:
            keys.extend(new_pts)
            keys.sort(key=lambda k: int(k["frame"]))

    def tool_set_person_pose(
        self,
        entity_id: str,
        pose: str,
        *,
        support_entity: str = "",
        frame_start: int = -1,
        frame_end: int = -1,
    ) -> dict[str, Any]:
        rig = self.person_rigs.get(entity_id)
        if not rig:
            return {"ok": False, "error": f"Unknown person {entity_id!r}"}
        ent = rig["entity"]
        if pose == "seated":
            tracks = {t["entity_id"]: t["keys"] for t in self.shots[0].get("tracks", ())}
            if entity_id in tracks and frame_start > 0:
                sp_w, yaw = _sample_track(tracks[entity_id], frame_start)
                px, py, pz = (float(v) for v in sp_w)
            else:
                px, py, pz = (float(v) for v in ent["position"])
                yaw = float(ent.get("yaw", 0.0))
            seat_y = py + 0.44
            if support_entity:
                seat_y, (bx0, bx1, bz0, bz1) = self._seat_top_world_y(support_entity, px, pz)
                fwd_x, fwd_z = math.sin(yaw), math.cos(yaw)
                thigh_len = float(rig["parts"].get("thigh_left", {}).get("size", [0.15, 0.34, 0.15])[1])
                # Clamp seated coordinates cleanly onto the support bench/chair front edge without snapping across the room!
                bsx, bsz = max(0.05, bx1 - bx0), max(0.05, bz1 - bz0)
                cx_seat = max(bx0 + min(0.18, 0.30 * bsx), min(bx1 - min(0.18, 0.30 * bsx), px))
                cz_seat = max(bz0 + min(0.18, 0.30 * bsz), min(bz1 - min(0.18, 0.30 * bsz), pz))
                # For elongated benches, always sit facing perpendicular to the bench's LONG axis (never snapping to an end armrest!)
                if bsx > 1.35 * bsz:
                    use_z_edge = True
                    z_sgn = 1.0 if abs(pz - bz1) <= abs(pz - bz0) else -1.0
                elif bsz > 1.35 * bsx:
                    use_z_edge = False
                    x_sgn = 1.0 if abs(px - bx1) <= abs(px - bx0) else -1.0
                else:
                    use_z_edge = abs(fwd_z) >= abs(fwd_x)
                    z_sgn = 1.0 if fwd_z >= 0 else -1.0
                    x_sgn = 1.0 if fwd_x >= 0 else -1.0
                if use_z_edge:
                    front_edge = bz1 if z_sgn >= 0 else bz0
                    target_z = front_edge - math.copysign(min(0.18, 0.55 * thigh_len), z_sgn)
                    seat_pos = [round(cx_seat, 4), round(py, 4), round(target_z, 4)]
                else:
                    front_edge = bx1 if x_sgn >= 0 else bx0
                    target_x = front_edge - math.copysign(min(0.18, 0.55 * thigh_len), x_sgn)
                    seat_pos = [round(target_x, 4), round(py, 4), round(cz_seat, 4)]
                if frame_start <= 0:
                    ent["position"] = list(seat_pos)
                if entity_id in tracks:
                    self._ensure_track_window_keys(tracks[entity_id], frame_start, frame_end)
                    for k in tracks[entity_id]:
                        kf = k["frame"]
                        if (frame_start < 0 or kf >= frame_start) and (frame_end < 0 or kf <= frame_end):
                            k["position"] = list(seat_pos)
            pelvis_rest_y = float(rig["parts"].get("pelvis", {}).get("position", [0, 0.51 * rig["height"], 0])[1])
            thigh_r = 0.5 * float(rig["parts"].get("thigh_left", {}).get("size", [0.15, 0.34, 0.16])[2])
            desired_pelvis_y = (seat_y - py) + max(0.09, thigh_r + 0.025)
            pelvis_drop = max(-0.42, min(0.05, desired_pelvis_y - pelvis_rest_y))
            self.person_poses[entity_id] = {
                "pose": "seated",
                "support_entity": support_entity,
                "pelvis_drop": round(pelvis_drop, 4),
                "hip_angle": -1.48,
                "knee_angle": 1.48,
                "frame_start": frame_start,
                "frame_end": frame_end,
            }
            self._sim_dirty = True
            return {"ok": True, "entity_id": entity_id, "pose": "seated", "seat_y": round(seat_y, 3), "pelvis_drop": round(pelvis_drop, 3)}
        if pose in ("standing", "relaxed_arms"):
            if pose == "standing":
                cur = self.person_poses.get(entity_id)
                if cur and cur.get("pose") == "seated" and frame_start > 0:
                    cur["frame_end"] = max(0, int(frame_start) - 1)
                else:
                    self.person_poses.pop(entity_id, None)
            else:
                self.person_poses[entity_id] = {"pose": "relaxed_arms", "frame_start": frame_start, "frame_end": frame_end}
            self._sim_dirty = True
            return {"ok": True, "entity_id": entity_id, "pose": pose}
        return {"ok": False, "error": f"Unsupported pose {pose!r}"}

    def tool_attach_prop(
        self,
        prop_id: str,
        person_id: str,
        mode: str = "two_hand_front",
        *,
        frame_start: int = -1,
        frame_end: int = -1,
    ) -> dict[str, Any]:
        ent_map = self._entity_map()
        prop_ent = ent_map.get(prop_id)
        rig = self.person_rigs.get(person_id)
        if not prop_ent or not rig:
            return {"ok": False, "error": f"Unknown prop {prop_id!r} or person {person_id!r}"}

        # Ensure this prop is compiled as a dynamic weldable body if it wasn't previously
        need_rebuild = prop_id not in self.dynamic_props
        p_ent = rig["entity"]
        pw, ph, pd = (float(v) for v in p_ent["size"])
        qw, qh, qd = (float(v) for v in prop_ent["size"])
        p_d = min(0.22 * ph, max(0.24, pd))
        p_w = min(0.56, max(0.38, pw))

        # Slender single-hand writing/drawing tools (brush, pen, pencil, stylus, chopstick) look much more natural
        # held in one hand than grasped two-handed across the chest/desk.
        if (
            mode == "two_hand_front"
            and max(qw, qd) <= 0.13
            and bool(re.search(r"brush|pen|pencil|stylus|chalk|chopstick|wand|spoon|fork|knife", prop_id, re.I))
        ):
            mode = "right_hand"

        is_seated = self.person_poses.get(person_id, {}).get("pose") == "seated"
        pelvis_drop = float(self.person_poses.get(person_id, {}).get("pelvis_drop", 0.0)) if is_seated else 0.0
        # Account for actual prop local part height & elevated/upper-body person roots (prevents 60cm vertical offset!)
        prop_parts = prop_ent.get("parts") or []
        prop_local_cy = (
            sum(float(pt["position"][1]) for pt in prop_parts) / len(prop_parts)
            if prop_parts
            else 0.5 * qh
        )
        # Measure actual local height of person's chest/waist relative to person's root body origin
        p_parts = rig.get("parts") or {}
        if "chest" in p_parts and "pelvis" in p_parts:
            rig_chest_y = float(p_parts["pelvis"]["position"][1]) + float(p_parts["chest"]["position"][1])
            rig_waist_y = float(p_parts["pelvis"]["position"][1])
        else:
            rig_chest_y = 0.66 * ph
            rig_waist_y = 0.50 * ph
        # Target vertical center of prop in person-root local frame (minus prop_local_cy so prop geometry lands on hands!)
        hand_front_y = max(0.20, rig_chest_y - 0.06 + pelvis_drop - prop_local_cy)
        hand_side_y = max(0.16, rig_waist_y - 0.06 + pelvis_drop - prop_local_cy)
        lap_y = max(0.14, rig_waist_y + 0.02 + pelvis_drop - prop_local_cy)

        if mode == "lap":
            lat = 0.0
            fwd = max(0.26, 0.5 * p_d + 0.5 * qd + 0.10)
            rel_y = lap_y
            hands = ["left", "right"]
        elif mode == "two_hand_front":
            lat = 0.0
            fwd = max(0.30, 0.5 * p_d + 0.5 * min(qw, qd) + 0.10)
            rel_y = hand_front_y
            hands = ["left", "right"]
        elif mode in ("right_hand", "left_hand"):
            sgn = 1.0 if mode == "right_hand" else -1.0
            lat = sgn * max(0.24, 0.5 * p_w + 0.5 * min(qw, qd) + 0.04)
            fwd = 0.22
            rel_y = hand_side_y
            hands = ["right" if sgn > 0 else "left"]
        elif mode == "shoulder_bag":
            # Hang tote/shoulder bag cleanly at hip/thigh height on the actor's FREE side (never jamming a busy reaching arm!)
            shot0_a = self.shots[0] if self.shots else {}
            tr_a = {t["entity_id"]: t["keys"] for t in shot0_a.get("tracks", ())}
            p_pos0, p_yaw = _sample_track(tr_a[person_id], 0) if person_id in tr_a else (list(p_ent["position"]), float(p_ent.get("yaw", 0.0)))
            q_pos0, _ = _sample_track(tr_a[prop_id], 0) if prop_id in tr_a else (list(prop_ent["position"]), 0.0)
            dx = float(q_pos0[0]) - float(p_pos0[0])
            dz = float(q_pos0[2]) - float(p_pos0[2])
            rel_lat = dx * math.cos(p_yaw) - dz * math.sin(p_yaw)
            # Check if one hand is explicitly scripted to grasp/receive another prop -> place shoulder bag on the opposite free side!
            busy_h: set[str] = set()
            for ev_b in list(shot0_a.get("hand_contacts") or ()) + list(shot0_a.get("carry_bindings") or ()):
                if ev_b.get("prop") == prop_id:
                    continue
                if ev_b.get("receiver") == person_id:
                    busy_h.update(ev_b.get("taking_hands") or ())
                if ev_b.get("giver") == person_id and ev_b.get("giving_hand"):
                    busy_h.add(ev_b["giving_hand"])
            if "right" in busy_h and "left" not in busy_h:
                sgn = -1.0
            elif "left" in busy_h and "right" not in busy_h:
                sgn = 1.0
            else:
                sgn = -1.0 if rel_lat <= 0.0 else 1.0
            lat = sgn * max(0.28, min(0.36, 0.5 * p_w + 0.5 * min(qw, qd) + 0.03))
            fwd = -0.02
            # Anchor bag center cleanly at hip/mid-thigh in the rig's ACTUAL local frame (rig_waist_y - 0.14 - prop_local_cy)
            # so elevated-root rigs never hoist shoulder bags up behind the actor's head!
            rel_y = rig_waist_y - 0.14 + pelvis_drop - prop_local_cy
            hands = []
        elif mode == "overhead":
            lat, fwd, rel_y = 0.0, 0.04, ph + 0.12
            hands = []
        else:
            return {"ok": False, "error": f"Unknown attach mode {mode!r}"}

        new_att = {
            "person_id": person_id,
            "mode": mode,
            "lat": round(lat, 4),
            "fwd": round(fwd, 4),
            "rel_y": round(rel_y, 4),
            "hands": hands,
            "frame_start": frame_start,
            "frame_end": frame_end,
        }
        # Preserve prior non-overlapping attachment windows (e.g. `lap` f0..f84 + `two_hand_front` f85..f143)!
        prev_raw = self.attached_props.get(prop_id)
        if prev_raw and frame_start > 0:
            prev_list = list(prev_raw) if isinstance(prev_raw, list) else [prev_raw]
            kept = []
            for p_att in prev_list:
                pf0 = int(p_att.get("frame_start", -1))
                pf1 = int(p_att.get("frame_end", -1))
                if pf0 < frame_start:
                    clipped = copy.deepcopy(p_att)
                    clipped["frame_start"] = max(0, pf0)
                    clipped["frame_end"] = min(pf1 if pf1 >= 0 else self.frame_count - 1, frame_start - 1)
                    if clipped["frame_end"] >= clipped["frame_start"]:
                        kept.append(clipped)
            kept.append(new_att)
            self.attached_props[prop_id] = kept
        else:
            self.attached_props[prop_id] = new_att
        if frame_start < 0 and frame_end < 0:
            self.released_props.pop(prop_id, None)
            self.placed_props.pop(prop_id, None)
        if need_rebuild:
            self.rebuild()

        # Verify directly in MuJoCo and push gently outward until zero penetration against torso/pelvis/thighs
        # AND lift cleanly above any desk/tabletop in front of a seated person so props never embed inside furniture!
        check_f = max(0, frame_start) if frame_start >= 0 else 0
        for _ in range(8):
            self._set_kinematic_pose_at(check_f)
            worst_self = 0.0
            worst_env = 0.0
            for ci in range(self.data.ncon):
                c = self.data.contact[ci]
                o1 = self.geom_to_owner.get(int(c.geom1))
                o2 = self.geom_to_owner.get(int(c.geom2))
                if not o1 or not o2:
                    continue
                if o1[0] != prop_id and o2[0] != prop_id:
                    continue
                other_eid, other_part = (o2[0], o2[1]) if o1[0] == prop_id else (o1[0], o1[1])
                if other_eid == prop_id:
                    continue
                depth = -float(c.dist)
                if other_eid == person_id:
                    if other_part.startswith(("hand_", "forearm_")):
                        continue
                    if mode == "shoulder_bag" and other_part in ("upper_arm_left", "upper_arm_right", "chest"):
                        continue
                    worst_self = max(worst_self, depth)
                elif is_seated and ent_map.get(other_eid, {}).get("kind") != "person" and not _FLOOR_PART_RE.search(other_part):
                    # Only lift over horizontal tabletop/desk surfaces below the prop (normal pointing upward into prop)
                    n_mj = np.array(c.frame[:3], dtype=np.float64)
                    up_into_prop = float(n_mj[2]) if o2[0] == prop_id else -float(n_mj[2])
                    if up_into_prop > 0.45:
                        worst_env = max(worst_env, depth)
            if worst_self < 0.008 and worst_env < 0.008:
                break
            if worst_env >= 0.008:
                # Raise attached prop cleanly above blocking desk/tabletop (e.g. seated person holding brush/book at desk!)
                new_att["rel_y"] = round(min(ph * 0.76, new_att["rel_y"] + worst_env + 0.032), 4)
            if worst_self >= 0.008:
                step = worst_self + 0.020
                if mode in ("two_hand_front", "lap"):
                    new_att["fwd"] = round(new_att["fwd"] + step, 4)
                    if mode == "lap":
                        new_att["rel_y"] = round(new_att["rel_y"] + 0.5 * step, 4)
                elif mode == "shoulder_bag":
                    sgn = 1.0 if new_att["lat"] >= 0 else -1.0
                    new_att["lat"] = round(sgn * min(0.34, abs(new_att["lat"]) + step), 4)
                elif mode in ("right_hand", "left_hand"):
                    sgn = 1.0 if new_att["lat"] >= 0 else -1.0
                    new_att["lat"] = round(new_att["lat"] + sgn * step, 4)
                else:
                    new_att["rel_y"] = round(new_att["rel_y"] + step, 4)

        # Rebuild MJCF so the Newtonian body-to-body `carry__<prop>` weld has the exact cleared relpose!
        self.rebuild()
        self._sim_dirty = True
        return {"ok": True, "prop_id": prop_id, "person_id": person_id, "attachment": new_att}

    def tool_release_prop(self, prop_id: str, frame_start: int = 0) -> dict[str, Any]:
        """Disable weld constraint at frame_start so prop drops & settles under real -9.81 m/s^2 MuJoCo gravity!"""
        ent = self._entity_map().get(prop_id)
        if not ent or ent.get("kind") != "prop":
            return {"ok": False, "error": f"Unknown prop {prop_id!r}"}
        self.released_props[prop_id] = max(0, int(frame_start))
        self.placed_props.pop(prop_id, None)
        if prop_id not in self.dynamic_props:
            self.rebuild()
        self._sim_dirty = True
        return {"ok": True, "prop_id": prop_id, "released_at_frame": max(0, int(frame_start))}

    def tool_apply_impulse(
        self, entity_id: str, vx: float, vy: float, vz: float, frame_start: int = 0
    ) -> dict[str, Any]:
        """Apply a real velocity impulse (m/s in World Y-up) to a dynamic prop inside `mj_step`."""
        ent = self._entity_map().get(entity_id)
        if not ent or ent.get("kind") != "prop":
            return {"ok": False, "error": f"Cannot apply impulse to {entity_id!r}"}
        vx = max(-14.0, min(14.0, float(vx)))
        vy = max(-10.0, min(14.0, float(vy)))
        vz = max(-14.0, min(14.0, float(vz)))
        f = max(0, min(self.frame_count - 1, int(frame_start)))
        self.prop_dynamics[entity_id] = "dynamic"
        self.released_props[entity_id] = min(self.released_props.get(entity_id, f), f)
        self.placed_props.pop(entity_id, None)
        self.impulses.append({"entity_id": entity_id, "vx": vx, "vy": vy, "vz": vz, "frame": f})
        if entity_id not in self.dynamic_props:
            self.rebuild()
        self._sim_dirty = True
        return {"ok": True, "entity_id": entity_id, "impulse_mps": [vx, vy, vz], "frame": f}

    def tool_perform_action(
        self,
        entity_id: str,
        action: str,
        *,
        target_entity: str = "",
        frame_start: int = -1,
        frame_end: int = -1,
        intensity: float = 1.0,
    ) -> dict[str, Any]:
        """Schedule a composable action primitive from ACTION_LIBRARY on a person's MuJoCo actuator timeline."""
        if entity_id not in self.person_rigs:
            return {"ok": False, "error": f"Unknown person {entity_id!r}"}
        if action not in ACTION_LIBRARY:
            return {"ok": False, "error": f"Unknown action {action!r}; choose from {list(ACTION_LIBRARY)}"}
        inten = max(0.25, min(1.5, float(intensity)))
        rec = {
            "action": action,
            "target_entity": target_entity,
            "frame_start": int(frame_start),
            "frame_end": int(frame_end),
            "intensity": round(inten, 3),
        }
        lst = self.person_actions.setdefault(entity_id, [])
        # Replace identical overlapping action if already present, keep composable modifiers like `look_at`
        if action != "look_at":
            lst[:] = [
                a for a in lst
                if a["action"] == "look_at"
                or (a["frame_end"] >= 0 and frame_start >= 0 and a["frame_end"] < frame_start)
                or (frame_end >= 0 and a["frame_start"] >= 0 and a["frame_start"] > frame_end)
            ]
        lst.append(rec)
        lst.sort(key=lambda a: (int(a["frame_start"]), 1 if a["action"] == "look_at" else 0))

        # Coordinate physical pose/surface support automatically for seated actions
        if action in ("sit_relaxed", "sit_read_sketch") and target_entity:
            if self.person_poses.get(entity_id, {}).get("pose") != "seated":
                self.tool_set_person_pose(entity_id, "seated", support_entity=target_entity, frame_start=frame_start, frame_end=frame_end)
        self._sim_dirty = True
        return {"ok": True, "entity_id": entity_id, "scheduled_action": rec}

    def tool_place_on_surface(
        self,
        prop_id: str,
        support_entity: str,
        *,
        dx: float = 0.0,
        dz: float = 0.0,
        frame_start: int = -1,
        frame_end: int = -1,
    ) -> dict[str, Any]:
        ent_map = self._entity_map()
        prop_ent = ent_map.get(prop_id)
        if not prop_ent:
            return {"ok": False, "error": f"Unknown prop {prop_id!r}"}
        if frame_start < 0 and frame_end < 0:
            self.attached_props.pop(prop_id, None)
        self._set_kinematic_pose_at(max(0, frame_start))
        s_bounds = self._entity_surface_bounds_world(support_entity)
        if not s_bounds:
            return {"ok": False, "error": f"Unknown support {support_entity!r}"}
        x0, x1, _y0, y1, z0, z1 = s_bounds
        tracks = {t["entity_id"]: t["keys"] for t in self.shots[0].get("tracks", ())}
        if prop_id in tracks:
            cur_pos, cur_yaw = _sample_track(tracks[prop_id], max(0, frame_start))
        else:
            cur_pos = list(prop_ent["position"])
            cur_yaw = float(prop_ent.get("yaw", 0.0))
        # When setting a currently held prop down onto a large floor (no explicit dx/dz offset),
        # place it cleanly right in front/beside the carrier's LIVE position instead of stale pre-nudge coordinates!
        sx, sz = max(0.05, x1 - x0), max(0.05, z1 - z0)
        att_pre = None
        if frame_start > 0:
            for probe_f in (max(0, frame_start - 1), max(0, frame_start - 2), max(0, frame_start - 6), max(0, frame_start - 14)):
                att_pre = self._active_attachment_at(prop_id, probe_f)
                if att_pre:
                    break
        if att_pre and sx > 2.0 and sz > 2.0 and abs(float(dx)) < 1e-4 and abs(float(dz)) < 1e-4:
            c_id_pre = att_pre["person_id"]
            c_keys_pre = tracks.get(c_id_pre)
            c_pos_pre, c_yaw_pre = (
                _sample_track(c_keys_pre, max(0, frame_start - 1))
                if c_keys_pre
                else (list(ent_map[c_id_pre]["position"]), float(ent_map[c_id_pre].get("yaw", 0.0)))
            )
            cur_pos = [
                c_pos_pre[0] + 0.44 * math.sin(c_yaw_pre),
                cur_pos[1],
                c_pos_pre[2] + 0.44 * math.cos(c_yaw_pre),
            ]
            cur_yaw = c_yaw_pre
        # Keep the prop's full base footprint solidly inside the support surface so tall vessels never teeter off a rim,
        # and avoid overlapping another prop already resting on the same surface!
        cx_s, cz_s = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
        px_half = 0.5 * float(prop_ent["size"][0])
        pz_half = 0.5 * float(prop_ent["size"][2])
        mx = min(0.45 * sx, max(min(0.14, 0.30 * sx), px_half + 0.02))
        mz = min(0.45 * sz, max(min(0.14, 0.30 * sz), pz_half + 0.02))
        if sx < 0.70 and abs(float(dx)) < 1e-4:
            px = cx_s
        else:
            px = max(x0 + mx, min(x1 - mx, float(cur_pos[0]) + float(dx)))
        if sz < 0.70 and abs(float(dz)) < 1e-4:
            pz = cz_s
        else:
            pz = max(z0 + mz, min(z1 - mz, float(cur_pos[2]) + float(dz)))

        def _ray_support_top(tx: float, tz: float) -> tuple[bool, float]:
            rp = w2m_pos([tx, y1 + 0.14, tz])
            rd = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            gid_r = np.array([-1], dtype=np.int32)
            d_r = mujoco.mj_ray(self.model, self.data, rp, rd, None, 1, -1, gid_r)
            ho = self.geom_to_owner.get(int(gid_r[0])) if d_r > 0 else None
            if ho and ho[0] == support_entity:
                return True, float((rp + d_r * rd)[2])
            return False, y1

        def _footprint_clear(tx: float, tz: float) -> tuple[bool, float]:
            ok0, ty0 = _ray_support_top(tx, tz)
            if not ok0:
                return False, ty0
            rx_f, rz_f = 0.85 * px_half, 0.85 * pz_half
            for ex, ez in ((rx_f, 0.0), (-rx_f, 0.0), (0.0, rz_f), (0.0, -rz_f)):
                ok_e, ty_e = _ray_support_top(tx + ex, tz + ez)
                if not ok_e or abs(ty_e - ty0) > 0.06:
                    return False, ty0
            return True, ty0

        # Verify entire base footprint sits flat and unobstructed on support_entity (never overlapping adjacent clutter!)
        ok_top, top_y = _footprint_clear(px, pz)
        if not ok_top:
            found_spot = False
            for rad in (0.10, 0.18, 0.28, 0.38):
                for ox, oz in (
                    (rad, 0.0), (-rad, 0.0), (0.0, rad), (0.0, -rad),
                    (rad, rad), (-rad, rad), (rad, -rad), (-rad, -rad),
                ):
                    tx = max(x0 + mx, min(x1 - mx, px + ox))
                    tz = max(z0 + mz, min(z1 - mz, pz + oz))
                    ok_c, ty_c = _footprint_clear(tx, tz)
                    if ok_c:
                        px, pz, top_y = tx, tz, ty_c
                        found_spot = True
                        break
                if found_spot:
                    break
            if not found_spot:
                _, top_y = _ray_support_top(px, pz)

        new_pos = [round(px, 4), round(top_y + 0.008, 4), round(pz, 4)]
        self.placed_props[prop_id] = max(0, int(frame_start))
        self.released_props.pop(prop_id, None)

        # If placing down mid-shot (frame_start > 0), build a smooth height-scaled human lowering ramp (14-28 frames)
        # AND keep both hands firmly gripping the prop via IK all the way down until touchdown (never dropping it from chest height!).
        if frame_start > 0:
            att_probe = self._active_attachment_at(prop_id, max(0, frame_start - 1))
            est_start_y = float(cur_pos[1])
            if att_probe:
                c_id0 = att_probe["person_id"]
                c_y0 = float(ent_map[c_id0]["position"][1])
                est_start_y = c_y0 + float(att_probe.get("rel_y", 0.9))
            drop_h = max(0.0, est_start_y - new_pos[1])
            ramp_frames = max(14, min(28, int(round(12.0 + drop_h * 16.0))))
            ramp_start = max(0, frame_start - ramp_frames)
            att = self._active_attachment_at(prop_id, ramp_start) or att_probe
            start_pos = list(cur_pos)
            if att and (att.get("frame_end", -1) < 0 or att["frame_end"] >= ramp_start):
                carrier = att["person_id"]
                c_keys = tracks.get(carrier)
                c_pos_w, c_yaw = _sample_track(c_keys, ramp_start) if c_keys else (list(ent_map[carrier]["position"]), float(ent_map[carrier].get("yaw", 0.0)))
                start_pos, cur_yaw = self._attached_pose_world(prop_id, c_pos_w, c_yaw, frame=ramp_start)
                att["frame_end"] = max(0, ramp_start - 1)
                self.released_props.pop(prop_id, None)
                if att.get("hands"):
                    self.lowering_ik_windows[prop_id] = {
                        "person_id": carrier,
                        "hands": list(att["hands"]),
                        "start_frame": ramp_start,
                        "end_frame": frame_start,
                    }
            if prop_id not in tracks:
                new_track = {"entity_id": prop_id, "keys": [{"frame": 0, "position": list(start_pos), "yaw": round(cur_yaw, 4)}]}
                self.shots[0].setdefault("tracks", []).append(new_track)
                tracks[prop_id] = new_track["keys"]
            keys = tracks[prop_id]
            hi = self.frame_count - 1 if frame_end < 0 else min(self.frame_count - 1, frame_end)
            # Remove stale keys inside [ramp_start, hi] and insert smooth ease-out lowering ramp + resting plateau
            keys[:] = [k for k in keys if int(k["frame"]) < ramp_start or int(k["frame"]) > hi]
            n_steps = max(4, ramp_frames // 4)
            step_frames = sorted({ramp_start + int(round(i * (frame_start - ramp_start) / n_steps)) for i in range(n_steps + 1)})
            for f_step in step_frames:
                if f_step > frame_start:
                    continue
                u = _smoothstep(f_step, ramp_start, frame_start)
                lp = [round(start_pos[i] + u * (new_pos[i] - start_pos[i]), 4) for i in range(3)]
                keys.append({"frame": int(f_step), "position": lp, "yaw": round(cur_yaw, 4)})
            if hi > frame_start:
                keys.append({"frame": int(hi), "position": list(new_pos), "yaw": round(cur_yaw, 4)})
            keys.sort(key=lambda k: int(k["frame"]))
            # Deduplicate same-frame keys keeping the latest
            dedup: dict[int, dict] = {}
            for k in keys:
                dedup[int(k["frame"])] = k
            keys[:] = [dedup[kf] for kf in sorted(dedup)]
        elif prop_id in tracks:
            self._ensure_track_window_keys(tracks[prop_id], frame_start, frame_end)
            for k in tracks[prop_id]:
                kf = k["frame"]
                if (frame_start < 0 or kf >= frame_start) and (frame_end < 0 or kf <= frame_end):
                    k["position"] = list(new_pos)
        else:
            prop_ent["position"] = list(new_pos)
            if prop_id not in self.dynamic_props:
                self.rebuild()
        self._sim_dirty = True
        return {"ok": True, "prop_id": prop_id, "support_entity": support_entity, "position": new_pos, "gentle_ramp": frame_start > 0}

    def tool_nudge_entity(
        self,
        entity_id: str,
        dx: float,
        dy: float,
        dz: float,
        dyaw_deg: float = 0.0,
        *,
        frame_start: int = -1,
        frame_end: int = -1,
    ) -> dict[str, Any]:
        ent_map = self._entity_map()
        ent = ent_map.get(entity_id)
        if not ent or ent.get("kind") == "architecture":
            return {"ok": False, "error": f"Cannot nudge {entity_id!r}"}
        dx = max(-1.5, min(1.5, float(dx)))
        dy = max(-0.6, min(0.6, float(dy)))
        dz = max(-1.5, min(1.5, float(dz)))
        dyaw = math.radians(max(-180.0, min(180.0, float(dyaw_deg))))
        tracks = {t["entity_id"]: t["keys"] for t in self.shots[0].get("tracks", ())}
        if entity_id in tracks:
            keys = tracks[entity_id]
            if frame_start < 0 and frame_end < 0:
                for k in keys:
                    k["position"] = [round(k["position"][0] + dx, 4), round(k["position"][1] + dy, 4), round(k["position"][2] + dz, 4)]
                    k["yaw"] = round(float(k.get("yaw", 0.0)) + dyaw, 4)
            else:
                # Smooth distance-scaled ramp across window boundaries so nudges NEVER create 1-frame teleports!
                lo = max(0, frame_start) if frame_start >= 0 else 0
                hi = min(self.frame_count - 1, frame_end) if frame_end >= 0 else self.frame_count - 1
                if lo > hi:
                    lo, hi = hi, lo
                horiz_d = math.hypot(dx, dz)
                ramp = max(10, min(28, int(math.ceil(horiz_d / max(1e-4, 1.35 / self.fps)))))
                ramp_lo = max(0, lo - ramp) if frame_start > 0 else 0
                ramp_hi = min(self.frame_count - 1, hi + ramp) if (frame_end >= 0 and frame_end < self.frame_count - 1) else self.frame_count - 1
                existing = {int(k["frame"]) for k in keys}
                anchors = [ramp_lo, lo, hi, ramp_hi]
                if ramp_lo < lo:
                    anchors.append((ramp_lo + lo) // 2)
                if hi < ramp_hi:
                    anchors.append((hi + ramp_hi) // 2)
                new_anchors = []
                for f_a in sorted(set(anchors)):
                    if f_a not in existing:
                        pos_a, yaw_a = _sample_track(keys, f_a)
                        new_anchors.append({"frame": int(f_a), "position": [round(float(v), 4) for v in pos_a], "yaw": round(float(yaw_a), 4)})
                        existing.add(f_a)
                if new_anchors:
                    keys.extend(new_anchors)
                    keys.sort(key=lambda k: int(k["frame"]))
                for k in keys:
                    kf = int(k["frame"])
                    w_lo = 1.0 if frame_start <= 0 else _smoothstep(kf, ramp_lo, lo)
                    w_hi = 1.0 if (frame_end < 0 or frame_end >= self.frame_count - 1) else (1.0 - _smoothstep(kf, hi, ramp_hi))
                    w = w_lo * w_hi
                    if w > 1e-4:
                        k["position"] = [
                            round(k["position"][0] + w * dx, 4),
                            round(k["position"][1] + w * dy, 4),
                            round(k["position"][2] + w * dz, 4),
                        ]
                        k["yaw"] = round(float(k.get("yaw", 0.0)) + w * dyaw, 4)
        elif frame_start > 0:
            # Windowed nudge on a previously-static entity: keep it at its resting pose during [0, frame_start - 1]
            # and smoothly transition to the nudged pose over [frame_start, frame_end] instead of teleporting f0!
            base_pos = [round(float(v), 4) for v in ent["position"]]
            base_yaw = round(float(ent.get("yaw", 0.0)), 4)
            end_pos = [round(base_pos[0] + dx, 4), round(base_pos[1] + dy, 4), round(base_pos[2] + dz, 4)]
            end_yaw = round(base_yaw + dyaw, 4)
            hi = self.frame_count - 1 if frame_end < 0 else min(self.frame_count - 1, frame_end)
            lo = min(frame_start, hi)
            keys = [{"frame": 0, "position": list(base_pos), "yaw": base_yaw}]
            if lo > 0:
                keys.append({"frame": int(lo), "position": list(base_pos), "yaw": base_yaw})
            move_end = max(lo + 1, hi) if hi > lo else min(self.frame_count - 1, lo + 24)
            keys.append({"frame": int(move_end), "position": list(end_pos), "yaw": end_yaw})
            if move_end < self.frame_count - 1:
                keys.append({"frame": self.frame_count - 1, "position": list(end_pos), "yaw": end_yaw})
            self.shots[0].setdefault("tracks", []).append({"entity_id": entity_id, "keys": keys})
        else:
            ent["position"] = [round(ent["position"][0] + dx, 4), round(ent["position"][1] + dy, 4), round(ent["position"][2] + dz, 4)]
            ent["yaw"] = round(float(ent.get("yaw", 0.0)) + dyaw, 4)
            if entity_id not in self.person_rigs and entity_id not in self.dynamic_props:
                self.rebuild()
        self._sim_dirty = True
        return {"ok": True, "entity_id": entity_id, "delta": [dx, dy, dz, dyaw_deg]}

    def tool_hide_entity(self, entity_id: str) -> dict[str, Any]:
        ent = self._entity_map().get(entity_id)
        if not ent or ent.get("kind") == "architecture":
            return {"ok": False, "error": f"Cannot hide {entity_id!r}"}
        for shot in self.shots:
            hid = set(shot.get("hidden_entity_ids") or ())
            hid.add(entity_id)
            shot["hidden_entity_ids"] = sorted(hid)
        # Static non-dynamic props need XML rebuild to remove their body cleanly
        if entity_id not in self.person_rigs and entity_id not in self.dynamic_props:
            self.world["entities"] = [e for e in self.world["entities"] if e["id"] != entity_id]
            self.rebuild()
        self._sim_dirty = True
        return {"ok": True, "hidden": entity_id}

    def tool_open_door(self, entity_id: str) -> dict[str, Any]:
        ent = self._entity_map().get(entity_id)
        if not ent:
            return {"ok": False, "error": f"Unknown entity {entity_id!r}"}
        leaf_ids = [
            p["id"] for p in ent.get("parts", ())
            if re.search(r"(?:^|_)(?:leaf|door_leaf|door_panel|door_stile|door_rail|shutter|shed_door)(?:_|\d|$)", p["id"], re.I)
        ]
        if not leaf_ids:
            return {"ok": False, "error": f"No door leaf parts on {entity_id!r}"}
        self.shots[0].setdefault("crossed_doors", []).extend({"entity_id": entity_id, "part_id": pid} for pid in leaf_ids)
        opened = apply_door_openings(self.world, self.plan)
        self.rebuild()
        self._sim_dirty = True
        return {"ok": True, "opened": opened}

    def tool_set_camera(
        self,
        dx: float,
        dy: float,
        dz: float,
        target_dx: float = 0.0,
        target_dy: float = 0.0,
        target_dz: float = 0.0,
        dfov: float = 0.0,
    ) -> dict[str, Any]:
        dx, dy, dz = (max(-1.8, min(1.8, float(v))) for v in (dx, dy, dz))
        tdx, tdy, tdz = (max(-2.0, min(2.0, float(v))) for v in (target_dx, target_dy, target_dz))
        dfov = max(-14.0, min(14.0, float(dfov)))
        for ck in self.shots[0].get("camera", ()):
            ck["position"] = [round(ck["position"][0] + dx, 4), round(ck["position"][1] + dy, 4), round(ck["position"][2] + dz, 4)]
            ck["target"] = [round(ck["target"][0] + tdx, 4), round(ck["target"][1] + tdy, 4), round(ck["target"][2] + tdz, 4)]
            ck["fov"] = round(max(26.0, min(84.0, float(ck["fov"]) + dfov)), 3)
        return {"ok": True, "camera_nudge": [dx, dy, dz, tdx, tdy, tdz, dfov]}

    def execute_tool_calls(self, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        results = []
        for call in calls:
            name = call.get("tool", "")
            eid = call.get("entity_id", "")
            f0 = int(call.get("frame_start", -1))
            f1 = int(call.get("frame_end", -1))
            if name == "set_person_pose":
                res = self.tool_set_person_pose(
                    eid, call.get("pose", "standing"), support_entity=call.get("target_entity", ""), frame_start=f0, frame_end=f1
                )
            elif name == "perform_action":
                res = self.tool_perform_action(
                    eid,
                    call.get("pose", "") or call.get("mode", "") or "stand_idle",
                    target_entity=call.get("target_entity", ""),
                    frame_start=f0,
                    frame_end=f1,
                    intensity=float(call.get("dfov", 1.0)) if float(call.get("dfov", 0.0)) > 0.1 else 1.0,
                )
            elif name == "attach_prop":
                res = self.tool_attach_prop(
                    eid, call.get("target_entity", ""), call.get("mode", "two_hand_front"), frame_start=f0, frame_end=f1
                )
            elif name == "release_prop":
                res = self.tool_release_prop(eid, frame_start=max(0, f0))
            elif name == "apply_impulse":
                res = self.tool_apply_impulse(
                    eid, float(call.get("dx", 0.0)), float(call.get("dy", 0.0)), float(call.get("dz", 0.0)), frame_start=max(0, f0)
                )
            elif name == "place_on_surface":
                res = self.tool_place_on_surface(
                    eid, call.get("target_entity", ""), dx=float(call.get("dx", 0.0)), dz=float(call.get("dz", 0.0)),
                    frame_start=f0, frame_end=f1,
                )
            elif name == "nudge_entity":
                res = self.tool_nudge_entity(
                    eid, float(call.get("dx", 0.0)), float(call.get("dy", 0.0)), float(call.get("dz", 0.0)),
                    float(call.get("dyaw_deg", 0.0)), frame_start=f0, frame_end=f1,
                )
            elif name == "hide_entity":
                res = self.tool_hide_entity(eid)
            elif name == "open_door":
                res = self.tool_open_door(eid)
            elif name == "set_camera":
                res = self.tool_set_camera(
                    float(call.get("dx", 0.0)), float(call.get("dy", 0.0)), float(call.get("dz", 0.0)),
                    float(call.get("target_dx", 0.0)), float(call.get("target_dy", 0.0)), float(call.get("target_dz", 0.0)),
                    float(call.get("dfov", 0.0)),
                )
            else:
                res = {"ok": False, "error": f"Unknown MuJoCo tool {name!r}"}
            record = {"call": call, "result": res}
            self.tool_history.append(record)
            results.append(record)
        if self._sim_dirty:
            self.simulate()
        return results

    def _inspect_kinematic_overlaps(self, *, sample_step: int = 12, min_depth: float = 0.018) -> list[dict[str, Any]]:
        """Inspect initial authored kinematic poses (before gravity drop) to detect seated benches & handheld props."""
        frames = sorted(set(range(0, self.frame_count, max(1, sample_step))) | {self.frame_count - 1})
        grouped: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        ent_map = self._entity_map()
        for f in frames:
            self._set_kinematic_pose_at(f)
            shot = self._shot_at(f)
            hidden_set = set(shot.get("hidden_entity_ids") or ())
            for ci in range(self.data.ncon):
                c = self.data.contact[ci]
                depth = -float(c.dist)
                if depth < min_depth:
                    continue
                o1 = self.geom_to_owner.get(int(c.geom1))
                o2 = self.geom_to_owner.get(int(c.geom2))
                if not o1 or not o2:
                    continue
                e1, p1 = o1
                e2, p2 = o2
                if e1 == e2 or e1 in hidden_set or e2 in hidden_set:
                    continue
                k1 = ent_map.get(e1, {}).get("kind", "architecture")
                k2 = ent_map.get(e2, {}).get("kind", "architecture")
                if k1 == "architecture" and k2 != "architecture":
                    e1, p1, e2, p2 = e2, p2, e1, p1
                key = (e1, p1, e2, p2)
                rec = grouped.get(key)
                if rec is None:
                    grouped[key] = {
                        "entity_a": e1, "part_a": p1, "entity_b": e2, "part_b": p2,
                        "max_penetration_m": round(depth, 4), "first_frame": f, "last_frame": f,
                    }
                else:
                    rec["last_frame"] = f
                    rec["max_penetration_m"] = max(rec["max_penetration_m"], round(depth, 4))
        return sorted(grouped.values(), key=lambda r: -r["max_penetration_m"])

    def _auto_resolve_static_physics(self) -> None:
        """0-token MuJoCo contact- & ray-driven auto-solver BEFORE gravity rollout:
        1) Auto-seat any person penetrating a bench/chair/stool;
        2) Auto-weld any handheld prop authored overlapping a person OR floating mid-air in arm's reach with no surface beneath it.
        """
        ent_map = self._entity_map()
        shot0 = self.shots[0]
        tracks = {t["entity_id"]: t["keys"] for t in shot0.get("tracks", ())}
        hidden0 = set(shot0.get("hidden_entity_ids") or ())
        vis_scenes0 = set(shot0.get("visible_scene_ids") or [shot0["scene_id"]])

        # 1. Auto-seat any person whose thighs/pelvis penetrate a bench/chair/stool in authored pose
        kin_pens = self._inspect_kinematic_overlaps(sample_step=12, min_depth=0.025)
        seated_done: set[str] = set()
        for pen in kin_pens:
            ea, pa, eb, _pb = pen["entity_a"], pen["part_a"], pen["entity_b"], pen["part_b"]
            ent_a, ent_b = ent_map.get(ea), ent_map.get(eb)
            if not ent_a or not ent_b:
                continue
            if ent_a.get("kind") == "person" and ent_b.get("kind") != "person" and ea not in seated_done:
                is_seat = ent_b.get("structure_type") in ("bench", "chair", "seat") or bool(
                    re.search(r"(?:^|_)(?:bench|chair|stool|sofa|couch)(?:_|\d|$)", eb, re.I)
                )
                if is_seat and pa in ("pelvis", "thigh_left", "thigh_right", "shin_left", "shin_right"):
                    if ea not in tracks or len(tracks[ea]) <= 1:
                        res = self.tool_set_person_pose(ea, "seated", support_entity=eb)
                        self.auto_fixes.append({"tool": "set_person_pose", "entity_id": ea, "target_entity": eb, "pose": "seated", "result": res})
                        seated_done.add(ea)
                    else:
                        pks = tracks[ea]
                        last_p = pks[-1]["position"]
                        first_seat_f = pks[-1]["frame"]
                        for k in reversed(pks):
                            if math.hypot(k["position"][0] - last_p[0], k["position"][2] - last_p[2]) < 0.20:
                                first_seat_f = k["frame"]
                            else:
                                break
                        if pen["first_frame"] >= first_seat_f - 6:
                            res = self.tool_set_person_pose(ea, "seated", support_entity=eb, frame_start=first_seat_f, frame_end=self.frame_count - 1)
                            self.auto_fixes.append({"tool": "set_person_pose", "entity_id": ea, "target_entity": eb, "pose": "seated", "frame_start": first_seat_f, "result": res})
                            seated_done.add(ea)

        # 2. Re-check kinematic overlaps after seating AND detect floating-in-hand props (no surface below within 0.18m!)
        kin_pens2 = self._inspect_kinematic_overlaps(sample_step=12, min_depth=0.018)
        resolved_props: set[str] = set()

        def _pick_attach_mode(prop_id: str, person_id: str) -> str:
            prop_ent = ent_map[prop_id]
            p_ent = ent_map[person_id]
            p_yaw = float(p_ent.get("yaw", 0.0))
            dx = float(prop_ent["position"][0]) - float(p_ent["position"][0])
            dz = float(prop_ent["position"][2]) - float(p_ent["position"][2])
            lat = dx * math.cos(p_yaw) - dz * math.sin(p_yaw)
            prop_l = prop_id.lower()
            if self.person_poses.get(person_id, {}).get("pose") == "seated":
                return "lap"
            if any(tok in prop_l for tok in ("tote", "satchel", "shoulder_bag", "canvas_bag", "backpack", "purse")):
                return "shoulder_bag"
            if any(tok in prop_l for tok in ("can", "bag", "fan", "cup", "mug", "bottle", "lantern", "brush", "pen", "pencil", "umbrella", "ruler", "knife", "spoon", "spatula")) and max(prop_ent["size"][0], prop_ent["size"][2]) < 0.55:
                return "right_hand" if lat >= -0.02 else "left_hand"
            return "two_hand_front"

        # Collect explicit authored prop owners from hand_contacts / carry_bindings so a passerby NEVER steals a prop!
        authored_owners: dict[str, set[str]] = {}
        for ev_o in list(shot0.get("hand_contacts") or ()) + list(shot0.get("carry_bindings") or ()):
            pr_o = ev_o.get("prop")
            if not pr_o:
                continue
            for role_k in ("receiver", "giver"):
                if ev_o.get(role_k):
                    authored_owners.setdefault(pr_o, set()).add(ev_o[role_k])

        for pen in kin_pens2:
            ea, pa, eb, pb = pen["entity_a"], pen["part_a"], pen["entity_b"], pen["part_b"]
            ent_a, ent_b = ent_map.get(ea), ent_map.get(eb)
            if not ent_a or not ent_b:
                continue
            person_id, person_part, prop_id = None, None, None
            if ent_a.get("kind") == "person" and ent_b.get("kind") == "prop":
                person_id, person_part, prop_id = ea, pa, eb
            elif ent_b.get("kind") == "person" and ent_a.get("kind") == "prop":
                person_id, person_part, prop_id = eb, pb, ea
            if not person_id or not prop_id or prop_id in resolved_props:
                continue
            prop_ent = ent_map[prop_id]
            if max(float(v) for v in prop_ent["size"]) >= 0.90:
                continue
            if not person_part.startswith(("pelvis", "chest", "thigh_", "upper_arm_")):
                continue
            # Never steal a prop whose authored hand_contacts/carry_bindings belong to a different person!
            if prop_id in authored_owners and person_id not in authored_owners[prop_id]:
                continue
            # For tracked props, verify this person actually co-moves with the prop (not an incidental bystander brush!)
            if prop_id in tracks and len(tracks[prop_id]) >= 2:
                f_chk0 = max(0, int(pen["first_frame"]))
                f_chk1 = min(self.frame_count - 1, int(pen["last_frame"]))
                qp0, _ = _sample_track(tracks[prop_id], f_chk0)
                qp1, _ = _sample_track(tracks[prop_id], f_chk1)
                q_disp = math.hypot(qp1[0] - qp0[0], qp1[2] - qp0[2])
                if person_id in tracks:
                    pp0, _ = _sample_track(tracks[person_id], f_chk0)
                    pp1, _ = _sample_track(tracks[person_id], f_chk1)
                else:
                    pp0 = pp1 = ent_map[person_id]["position"]
                p_disp = math.hypot(pp1[0] - pp0[0], pp1[2] - pp0[2])
                d0_pp = math.hypot(qp0[0] - pp0[0], qp0[2] - pp0[2])
                d1_pp = math.hypot(qp1[0] - pp1[0], qp1[2] - pp1[2])
                if d0_pp > 0.72 and d1_pp > 0.72:
                    continue
                if q_disp > 0.30 and p_disp < 0.08:
                    # Moving prop brushed past a stationary bystander -> do NOT weld onto bystander!
                    continue
            mode = _pick_attach_mode(prop_id, person_id)
            if prop_id in tracks and len(tracks[prop_id]) >= 2:
                f_s = max(0, pen["first_frame"] - 4)
                f_e = self.frame_count - 1 if pen["last_frame"] >= self.frame_count - 14 else min(self.frame_count - 1, pen["last_frame"] + 4)
            else:
                f_s, f_e = -1, -1
            res = self.tool_attach_prop(prop_id, person_id, mode, frame_start=f_s, frame_end=f_e)
            self.auto_fixes.append({"tool": "attach_prop", "entity_id": prop_id, "target_entity": person_id, "mode": mode, "frame_start": f_s, "frame_end": f_e, "result": res})
            resolved_props.add(prop_id)

        # 2b. Check untracked visible dynamic props floating in mid-air near a person (no support surface within 0.18m below!)
        self._set_kinematic_pose_at(0)
        visible_persons = [
            pid for pid in self.person_rigs
            if pid not in hidden0 and (pid in tracks or ent_map[pid].get("scene_id") in vis_scenes0)
        ]
        for prop_id in list(self.dynamic_props):
            if prop_id in resolved_props or prop_id in tracks or prop_id in hidden0 or prop_id in self.attached_props:
                continue
            prop_ent = ent_map[prop_id]
            if prop_ent.get("scene_id") not in vis_scenes0:
                continue
            if max(float(v) for v in prop_ent["size"]) >= 0.85:
                continue
            bounds = self._entity_surface_bounds_world(prop_id)
            if not bounds:
                continue
            x0, x1, y0, y1, z0, z1 = bounds
            if y0 < 0.22:
                continue  # Already resting on floor
            cx, cz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
            # Cast downward ray from just beneath prop bottom to check if resting on a table/bench/counter
            ray_p = w2m_pos([cx, max(0.02, y0 - 0.015), cz])
            ray_d = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            geomid = np.array([-1], dtype=np.int32)
            hit_d = mujoco.mj_ray(self.model, self.data, ray_p, ray_d, None, 1, -1, geomid)
            if 0.0 <= hit_d <= 0.16:
                continue  # Supported by a real table/counter/bench below -> keep in free_gravity mode!
            # Mid-air prop with no surface underneath -> check if within arm's reach of a visible person
            best_p, best_d = None, 0.80
            for pid in visible_persons:
                pe = ent_map[pid]
                p_pos = tracks[pid][0]["position"] if pid in tracks else pe["position"]
                d_xz = math.hypot(cx - float(p_pos[0]), cz - float(p_pos[2]))
                if d_xz < best_d:
                    best_d = d_xz
                    best_p = pid
            if best_p is not None:
                mode = _pick_attach_mode(prop_id, best_p)
                res = self.tool_attach_prop(prop_id, best_p, mode, frame_start=-1, frame_end=-1)
                self.auto_fixes.append({"tool": "attach_prop", "entity_id": prop_id, "target_entity": best_p, "mode": mode, "reason": "midair_handheld", "result": res})
                resolved_props.add(prop_id)

        # 3. Assign natural baseline actions from ACTION_LIBRARY (which LLM can refine or sequence further)
        self._auto_assign_default_actions(visible_persons, tracks)

    def _auto_assign_default_actions(self, visible_persons: list[str], tracks: dict) -> None:
        for pid in visible_persons:
            if self.person_actions.get(pid):
                continue
            attached_for_p = []
            for pr, raw_att in self.attached_props.items():
                segs = raw_att if isinstance(raw_att, list) else [raw_att]
                for att in segs:
                    if att.get("person_id") == pid:
                        attached_for_p.append((pr, att))
            if self.person_poses.get(pid, {}).get("pose") == "seated":
                book_prop = next((pr for pr, _ in attached_for_p if re.search(r"book|sketch|note|pad|paper|journal|letter", pr, re.I)), "")
                if book_prop:
                    self.tool_perform_action(pid, "sit_read_sketch", target_entity=book_prop)
                    self.tool_perform_action(pid, "look_at", target_entity=book_prop)
                else:
                    self.tool_perform_action(pid, "sit_relaxed")
            elif pid in tracks and len(tracks[pid]) >= 2:
                # Assign walk actions ONLY on actual moving intervals (spd >= 0.11 m/s) and stand_idle when stopped!
                two_hand = [pr for pr, att in attached_for_p if att.get("mode") in ("two_hand_front", "lap")]
                one_hand = [pr for pr, att in attached_for_p if att.get("mode") in ("left_hand", "right_hand")]
                walk_act = "walk_carry_two_hand" if two_hand else ("walk_carry_one_hand" if one_hand else "walk_natural")
                walk_tgt = two_hand[0] if two_hand else (one_hand[0] if one_hand else "")
                p_h = self.person_rigs[pid]["height"]
                n_f = self.frame_count
                is_mov = [self._motion_state(tracks[pid], fi, p_h)[0] >= 0.11 for fi in range(n_f)]
                if not any(is_mov):
                    front_props = [pr for pr, att in attached_for_p if att.get("mode") != "shoulder_bag"]
                    if front_props:
                        self.tool_perform_action(pid, "look_at", target_entity=front_props[0])
                    else:
                        self.tool_perform_action(pid, "stand_idle")
                elif all(is_mov):
                    self.tool_perform_action(pid, walk_act, target_entity=walk_tgt)
                else:
                    # Emit clean contiguous walk / stand_idle segments matching exact locomotion timing
                    seg_start = 0
                    for fi in range(1, n_f + 1):
                        if fi == n_f or is_mov[fi] != is_mov[seg_start]:
                            seg_end = fi - 1
                            if is_mov[seg_start]:
                                self.tool_perform_action(pid, walk_act, target_entity=walk_tgt, frame_start=seg_start, frame_end=seg_end)
                            else:
                                self.tool_perform_action(pid, "stand_idle", frame_start=seg_start, frame_end=seg_end)
                            seg_start = fi
            else:
                front_props = [pr for pr, att in attached_for_p if att.get("mode") != "shoulder_bag"]
                if front_props:
                    self.tool_perform_action(pid, "look_at", target_entity=front_props[0])
                else:
                    self.tool_perform_action(pid, "stand_idle")

    def auto_unstick_blocked(self, max_iters: int = 3) -> list[dict[str, Any]]:
        """
        General physics-verified detour solver inside `mj_step`:
        When any walking actor (`blocked_actors`) or pushed/tracked prop (`blocked_props`) physically snags on a
        table, cart post, chair, or doorway (`max_lag_m >= 0.19m`), automatically test smooth ramped detours
        along MuJoCo's exact contact push normal (and path-perpendicular / cardinal escape candidates) and keep
        the detour ONLY if re-running `simulate()` strictly reduces physical snag lag without worsening penetrations!
        """
        fixes: list[dict[str, Any]] = []
        if self._sim_dirty or len(self.traj_qpos) != self.frame_count:
            self.simulate()

        def _lag_total(metrics: dict[str, Any]) -> tuple[float, float]:
            a_max = max((float(b["max_lag_m"]) for b in metrics.get("blocked_actors") or ()), default=0.0)
            p_max = max((float(b["max_lag_m"]) for b in metrics.get("blocked_props") or ()), default=0.0)
            tot = sum(float(b["max_lag_m"]) for b in metrics.get("blocked_actors") or ()) + sum(
                float(b["max_lag_m"]) for b in metrics.get("blocked_props") or ()
            )
            return max(a_max, p_max), tot

        def _quick_pen_count() -> int:
            if not self.traj_qpos:
                return 0
            n_f = len(self.traj_qpos)
            step = max(1, n_f // 8)
            pens = 0
            for fi in range(0, n_f, step):
                self.data.qpos[:] = self.traj_qpos[fi]
                mujoco.mj_forward(self.model, self.data)
                for ci in range(self.data.ncon):
                    c_i = self.data.contact[ci]
                    if -float(c_i.dist) < 0.024:
                        continue
                    o1 = self.geom_to_owner.get(int(c_i.geom1))
                    o2 = self.geom_to_owner.get(int(c_i.geom2))
                    if not o1 or not o2 or o1[0] == o2[0]:
                        continue
                    if _FLOOR_PART_RE.search(o1[1]) or _FLOOR_PART_RE.search(o2[1]):
                        continue
                    pens += 1
            return pens

        for _ in range(max_iters):
            blks = [b for b in (self.sim_metrics.get("blocked_actors") or ()) if float(b["max_lag_m"]) >= 0.19]
            pblks = [b for b in (self.sim_metrics.get("blocked_props") or ()) if float(b["max_lag_m"]) >= 0.20]
            if not blks and not pblks:
                break

            # If a blocked actor is stuck behind a blocked pushed prop (e.g. librarian pushing book_cart),
            # detour BOTH the prop and the actor together along the prop's clearance direction!
            target_eids: list[str] = []
            primary: dict[str, Any]
            paired_prop = None
            for pb in pblks:
                peid = pb["entity_id"]
                followers = [b["entity_id"] for b in blks if str(b.get("blocker", "")).startswith(peid + ".")]
                if followers:
                    paired_prop = (pb, followers)
                    break
            if paired_prop is not None:
                primary, followers = paired_prop
                target_eids = [primary["entity_id"]] + followers
            elif blks:
                primary = blks[0]
                target_eids = [primary["entity_id"]]
            else:
                primary = pblks[0]
                target_eids = [primary["entity_id"]]

            eid0 = primary["entity_id"]
            # If an actor or prop is blocked by a closed/ajar door leaf, open that door directly before trying detours!
            blk_str = str(primary.get("blocker") or "")
            if "." in blk_str:
                blk_eid, blk_part = blk_str.split(".", 1)
                if re.search(r"(?:^|_)(?:leaf|door_leaf|door_panel|door_stile|door_rail|shutter|shed_door)(?:_|\d|$)", blk_part, re.I):
                    ores = self.tool_open_door(blk_eid)
                    if ores.get("ok"):
                        self.simulate()
                        fix_rec = {"tool": "auto_open_door", "entity_id": blk_eid, "blocker": blk_str}
                        fixes.append(fix_rec)
                        self.auto_fixes.append(fix_rec)
                        continue

            base_lag = float(primary["max_lag_m"])
            base_worst, base_tot = _lag_total(self.sim_metrics)
            # Start detour 24 frames BEFORE the first stuck frame so the actor clears corners/posts early;
            # for tight S-curve corridors (e.g. passing a table then turning around a bookshelf), also test
            # a tighter 8-frame lead window if the wider window bumps an earlier obstacle!
            first_st = int(primary.get("first_stuck_frame", primary.get("frame", 0)))
            f0_wide = max(0, first_st - 24)
            f0_tight = max(0, first_st - 8)
            pose_e = self.person_poses.get(eid0)
            if pose_e and pose_e.get("pose") == "seated" and int(pose_e.get("frame_end", -1)) >= 0:
                f0_wide = max(f0_wide, int(pose_e["frame_end"]) - 4)
                f0_tight = max(f0_tight, int(pose_e["frame_end"]) - 4)
            f0 = f0_wide
            f1 = min(self.frame_count - 1, int(primary.get("last_stuck_frame", primary.get("frame", self.frame_count - 1))) + 14)

            # Compute net walking direction over [f0, f1] so we route walking actors LATERALLY around obstacles
            # instead of pushing them backward against their journey (which erases walking or shoves into queues!)
            tracks = {t["entity_id"]: t["keys"] for t in self.shots[0].get("tracks", ())}
            walk_u: tuple[float, float] | None = None
            ent_map_u = self._entity_map()
            if eid0 in tracks and len(tracks[eid0]) >= 2:
                p_a, _ = _sample_track(tracks[eid0], max(0, f0))
                p_b, _ = _sample_track(tracks[eid0], min(self.frame_count - 1, f1))
                tx, tz = p_b[0] - p_a[0], p_b[2] - p_a[2]
                tlen = math.hypot(tx, tz)
                if tlen > 0.35:
                    walk_u = (tx / tlen, tz / tlen)
                    # Bidirectional pairing: keep walking actors and their accompanying carried props OR pushed
                    # wheeled carts strictly together so detouring one NEVER rips them apart!
                    if eid0 in self.person_rigs:
                        for peid_c in self.dynamic_props:
                            if peid_c in target_eids or peid_c in self.attached_props or peid_c not in tracks:
                                continue
                            pa_p, _ = _sample_track(tracks[peid_c], max(0, f0))
                            pb_p, _ = _sample_track(tracks[peid_c], min(self.frame_count - 1, f1))
                            d0_p = math.hypot(pa_p[0] - p_a[0], pa_p[2] - p_a[2])
                            d1_p = math.hypot(pb_p[0] - p_b[0], pb_p[2] - p_b[2])
                            ptx, ptz = pb_p[0] - pa_p[0], pb_p[2] - pa_p[2]
                            ptlen = math.hypot(ptx, ptz)
                            max_d = 1.25 if self._is_wheeled_cart(ent_map_u.get(peid_c, {})) else 0.90
                            if d0_p < max_d and d1_p < max_d + 0.15 and ptlen > 0.30 and (ptx * walk_u[0] + ptz * walk_u[1]) / ptlen > 0.45:
                                target_eids.append(peid_c)
                    elif self._is_wheeled_cart(ent_map_u.get(eid0, {})):
                        for pid_c in self.person_rigs:
                            if pid_c in target_eids or pid_c not in tracks:
                                continue
                            pa_p, _ = _sample_track(tracks[pid_c], max(0, f0))
                            pb_p, _ = _sample_track(tracks[pid_c], min(self.frame_count - 1, f1))
                            d0_p = math.hypot(pa_p[0] - p_a[0], pa_p[2] - p_a[2])
                            d1_p = math.hypot(pb_p[0] - p_b[0], pb_p[2] - p_b[2])
                            ptx, ptz = pb_p[0] - pa_p[0], pb_p[2] - pa_p[2]
                            ptlen = math.hypot(ptx, ptz)
                            if d0_p < 1.25 and d1_p < 1.35 and ptlen > 0.30 and (ptx * walk_u[0] + ptz * walk_u[1]) / ptlen > 0.45:
                                target_eids.append(pid_c)

            # Build candidate horizontal escape vectors (World Y-up: dx, dz)
            cand_dirs: list[tuple[float, float]] = []
            pw = primary.get("push_normal_world") or [0.0, 0.0, 0.0]
            has_pw = math.hypot(float(pw[0]), float(pw[2])) > 0.2
            if walk_u is not None:
                # For walking actors, prioritize pure lateral detours (+/- perp to path), preferring the side
                # aligned with the contact normal, and NEVER push strongly backward opposing the walk!
                wx, wz = walk_u
                p1, p2 = (-wz, wx), (wz, -wx)
                if has_pw:
                    nx, nz = float(pw[0]), float(pw[2])
                    if (p2[0] * nx + p2[1] * nz) > (p1[0] * nx + p1[1] * nz):
                        p1, p2 = p2, p1
                    cand_dirs.extend([p1, p2, (nx, nz), (0.7071 * (p1[0] + wx), 0.7071 * (p1[1] + wz)), (0.7071 * (p2[0] + wx), 0.7071 * (p2[1] + wz))])
                else:
                    cand_dirs.extend([p1, p2])
            elif has_pw:
                nx, nz = float(pw[0]), float(pw[2])
                cand_dirs.append((nx, nz))
                c45 = 0.7071
                cand_dirs.append((c45 * (nx - nz), c45 * (nx + nz)))
                cand_dirs.append((c45 * (nx + nz), c45 * (-nx + nz)))
            cand_dirs.extend([(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)])

            # Deduplicate nearly identical directions and keep true lateral detours for walkers
            # (neither backward-cancelling nor purely forward-teleporting through obstacles!)
            uniq_dirs: list[tuple[float, float]] = []
            for vx, vz in cand_dirs:
                vl = math.hypot(vx, vz)
                if vl < 1e-4:
                    continue
                ux, uz = vx / vl, vz / vl
                if walk_u is not None:
                    along = ux * walk_u[0] + uz * walk_u[1]
                    lateral = abs(ux * walk_u[1] - uz * walk_u[0])
                    if along < -0.25 or lateral < 0.45:
                        continue
                if not any(ux * ox + uz * oz > 0.92 for ox, oz in uniq_dirs):
                    uniq_dirs.append((ux, uz))

            # Snapshot mutable world/plan/tracks before probing candidates
            snap_tracks = copy.deepcopy(self.shots[0].get("tracks", []))
            snap_ents = copy.deepcopy(self.world.get("entities", []))
            snap_traj = list(self.traj_qpos)
            snap_metrics = copy.deepcopy(self.sim_metrics)

            base_pen = _quick_pen_count()
            best_choice = None
            best_score = (base_lag, base_tot)
            lead_windows = [f0_wide] + ([f0_tight] if f0_tight > f0_wide + 4 else [])
            # Try modest clearance first (0.30m), then wider detours (0.55m, 0.85m);
            # strictly reject any candidate that pushes an entity > 0.95m cumulatively off its authored path
            # OR introduces new wall/furniture penetrations!
            for f0_cand in lead_windows:
                found_clean = False
                for step_m in (0.30, 0.55, 0.85):
                    for ux, uz in uniq_dirs[:6]:
                        dx_w, dz_w = round(ux * step_m, 3), round(uz * step_m, 3)
                        exceeds_budget = False
                        for teid in target_eids:
                            cx_cum, cz_cum = self._cum_detour_xy.get(teid, [0.0, 0.0])
                            if math.hypot(cx_cum + dx_w, cz_cum + dz_w) > 0.95:
                                exceeds_budget = True
                                break
                        if exceeds_budget:
                            continue
                        self.shots[0]["tracks"] = copy.deepcopy(snap_tracks)
                        self.world["entities"] = copy.deepcopy(snap_ents)
                        for teid in target_eids:
                            self.tool_nudge_entity(teid, dx_w, 0.0, dz_w, frame_start=f0_cand, frame_end=f1)
                        self.simulate()
                        new_pen = _quick_pen_count()
                        if new_pen > base_pen + 1:
                            continue
                        new_worst, new_tot = _lag_total(self.sim_metrics)
                        new_self_lag = 0.0
                        for row in (self.sim_metrics.get("blocked_actors") or []) + (self.sim_metrics.get("blocked_props") or []):
                            if row["entity_id"] == eid0:
                                new_self_lag = max(new_self_lag, float(row["max_lag_m"]))
                        # Must strictly reduce target lag AND not blow up total lag across the scene
                        if new_self_lag < base_lag - 0.08 and new_tot <= base_tot + 0.10:
                            cand_score = (new_self_lag, new_tot)
                            if cand_score < best_score:
                                best_score = cand_score
                                best_choice = (dx_w, dz_w, new_self_lag, new_worst, f0_cand)
                            if new_self_lag < 0.16 and new_worst <= base_worst:
                                found_clean = True
                                break
                    if found_clean:
                        break
                if found_clean or best_choice is not None:
                    break

            # Restore baseline and commit best verified detour (if any!)
            self.shots[0]["tracks"] = snap_tracks
            self.world["entities"] = snap_ents
            if best_choice is not None:
                dx_w, dz_w, new_self_lag, _, f0_best = best_choice
                for teid in target_eids:
                    self.tool_nudge_entity(teid, dx_w, 0.0, dz_w, frame_start=f0_best, frame_end=f1)
                    prev_cum = self._cum_detour_xy.get(teid, [0.0, 0.0])
                    self._cum_detour_xy[teid] = [round(prev_cum[0] + dx_w, 4), round(prev_cum[1] + dz_w, 4)]
                self.simulate()
                fix_rec = {
                    "tool": "auto_unstick_detour",
                    "entity_ids": target_eids,
                    "blocker": primary.get("blocker", ""),
                    "dx": dx_w,
                    "dz": dz_w,
                    "frame_start": f0_best,
                    "frame_end": f1,
                    "lag_before_m": round(base_lag, 3),
                    "lag_after_m": round(new_self_lag, 3),
                }
                fixes.append(fix_rec)
                self.auto_fixes.append(fix_rec)
            else:
                self.traj_qpos = snap_traj
                self.sim_metrics = snap_metrics
                self._sim_dirty = False
                break

        return fixes

    # ------------------------------------------------------------------
    # Native MuJoCo Rendering (Preview Strip + Full MP4 Export)
    # ------------------------------------------------------------------

    def render_preview_strip(self, out_jpg: Path, title: str = "MuJoCo 8-Frame Preview") -> list[int]:
        if self._sim_dirty or len(self.traj_qpos) != self.frame_count:
            self.simulate()
        n_tiles = min(8, self.frame_count)
        indices = [0] if n_tiles == 1 else sorted({round(i * (self.frame_count - 1) / (n_tiles - 1)) for i in range(n_tiles)})
        tw, th, hdr, top_bar = 320, 180, 22, 26
        sheet = Image.new("RGB", (tw * 4, top_bar + (th + hdr) * 2), (16, 20, 28))
        draw = ImageDraw.Draw(sheet)
        draw.rectangle([(0, 0), (tw * 4, top_bar)], fill=(24, 32, 46))
        draw.text((10, 6), title, fill=(240, 246, 255))

        renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        try:
            for idx, fn in enumerate(indices[:8]):
                self.set_frame(fn)
                renderer.update_scene(self.data, camera="shot_cam")
                rgb = renderer.render()
                im = Image.fromarray(rgb).resize((tw, th), Image.Resampling.LANCZOS)
                col, row = idx % 4, idx // 4
                x0, y0 = col * tw, top_bar + row * (th + hdr)
                draw.text((x0 + 8, y0 + 4), f"#{idx + 1} f{fn:03d} ({fn / self.fps:.1f}s)", fill=(224, 234, 248))
                sheet.paste(im, (x0, y0 + hdr))
        finally:
            renderer.close()

        out_jpg.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out_jpg, quality=90)
        return indices

    def render_preview_video(self, out_mp4: Path, *, width: int = 640, height: int = 360) -> Path:
        """Render a fast, crisp full-24-FPS MP4 video from the live `mj_step` trajectory for VLM video auditing."""
        if self._sim_dirty or len(self.traj_qpos) != self.frame_count:
            self.simulate()
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            local_ff = Path.home() / ".local" / "bin" / "ffmpeg"
            ffmpeg = str(local_ff) if local_ff.is_file() else None
        if not ffmpeg:
            raise RuntimeError("MuJoCo preview video export requires FFmpeg.")

        w = min(int(width), self.width)
        h = min(int(height), self.height)
        out_mp4 = Path(out_mp4)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        tmp_mp4 = out_mp4.with_suffix(".partial.mp4")

        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", str(self.fps),
            "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-threads", "2",
            str(tmp_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        renderer = mujoco.Renderer(self.model, height=h, width=w)
        try:
            for f in range(self.frame_count):
                self.set_frame(f)
                renderer.update_scene(self.data, camera="shot_cam")
                rgb = renderer.render()
                assert proc.stdin is not None
                proc.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
            if proc.stdin:
                proc.stdin.close()
            stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            rc = proc.wait(timeout=90)
            if rc != 0:
                raise RuntimeError(f"FFmpeg preview encode failed ({rc}): {stderr.strip()}")
            tmp_mp4.replace(out_mp4)
            return out_mp4
        finally:
            renderer.close()
            if proc.poll() is None:
                proc.kill()
            tmp_mp4.unlink(missing_ok=True)

    def render_video(self, video_path: Path, camera_path: Path) -> None:
        if self._sim_dirty or len(self.traj_qpos) != self.frame_count:
            self.simulate()
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            local_ff = Path.home() / ".local" / "bin" / "ffmpeg"
            ffmpeg = str(local_ff) if local_ff.is_file() else None
        if not ffmpeg:
            raise RuntimeError("MuJoCo video export requires FFmpeg.")

        video_path = Path(video_path)
        camera_path = Path(camera_path)
        video_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_video = video_path.with_suffix(".partial.mp4")

        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{self.width}x{self.height}", "-r", str(self.fps),
            "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-threads", "2",
            str(tmp_video),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        trajectory: list[dict[str, Any]] = []
        try:
            for f in range(self.frame_count):
                cam_state = self.set_frame(f)
                renderer.update_scene(self.data, camera="shot_cam")
                rgb = renderer.render()
                assert proc.stdin is not None
                proc.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
                trajectory.append(cam_state)
            if proc.stdin:
                proc.stdin.close()
            stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            rc = proc.wait(timeout=120)
            if rc != 0:
                raise RuntimeError(f"FFmpeg encode failed ({rc}): {stderr.strip()}")
            tmp_video.replace(video_path)
            camera_path.write_text(
                json.dumps(
                    {
                        "width": self.width,
                        "height": self.height,
                        "fps": self.fps,
                        "frames": self.frame_count,
                        "renderer": "mujoco_full_dynamics",
                        "physics": self.sim_metrics,
                        "trajectory": trajectory,
                    },
                    indent=2,
                    ensure_ascii=False,
                ) + "\n",
                encoding="utf-8",
            )
        finally:
            renderer.close()
            if proc.poll() is None:
                proc.kill()
            tmp_video.unlink(missing_ok=True)

    def export_simulation_metadata(self) -> dict[str, Any]:
        return {
            "renderer": "mujoco_full_dynamics",
            "person_poses": copy.deepcopy(self.person_poses),
            "person_actions": copy.deepcopy(self.person_actions),
            "attached_props": copy.deepcopy(self.attached_props),
            "released_props": copy.deepcopy(self.released_props),
            "placed_props": copy.deepcopy(self.placed_props),
            "lowering_ik_windows": copy.deepcopy(self.lowering_ik_windows),
            "prop_dynamics": copy.deepcopy(self.prop_dynamics),
            "impulses": copy.deepcopy(self.impulses),
            "tool_history": copy.deepcopy(self.tool_history),
            "physics_summary": copy.deepcopy(self.sim_metrics),
        }


def render_simulation_mujoco(simulation: dict, video_path: Path, camera_path: Path) -> None:
    """Drop-in replacement for Three.js export.cjs: runs full MuJoCo `mj_step` dynamics + renders MP4."""
    world = simulation["world"]
    plan = {
        "duration": max(1, round(simulation["frames"] / simulation.get("fps", FPS))),
        "frame_count": simulation["frames"],
        "look": simulation.get("look", ""),
        "shots": simulation["shots"],
    }
    mj_state = simulation.get("mujoco_state")
    session = MuJoCoSceneSession(
        world,
        plan,
        run_initial_physics=False,
        identity_colors=simulation.get("identity_colors") or {},
        prop_colors=simulation.get("prop_colors") or {},
        mujoco_state=mj_state or {},
    )
    if not mj_state:
        session._auto_resolve_static_physics()
    session.simulate()
    session.render_video(Path(video_path), Path(camera_path))
