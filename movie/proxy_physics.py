"""Zero-token deterministic 2D A* navigation, coupled hand-carry, door traversal, and camera clearance."""

from __future__ import annotations

import collections
import copy
import heapq
import math
import re

from .extend_agent import _floor
from .geometry import _passage_components


def _rot_y_mat(yaw: float) -> tuple[tuple[float, float, float], ...]:
    c, s = math.cos(yaw), math.sin(yaw)
    return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))


def _euler_xyz_mat(rx: float, ry: float, rz: float) -> tuple[tuple[float, float, float], ...]:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return (
        (cy * cz, -cy * sz, sy),
        (cx * sz + cz * sx * sy, cx * cz - sx * sy * sz, -cy * sx),
        (sx * sz - cx * cz * sy, cz * sx + cx * sy * sz, cx * cy),
    )


def _mat_mul(a: tuple[tuple[float, float, float], ...], b: tuple[tuple[float, float, float], ...]):
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def _mat_vec(m: tuple[tuple[float, float, float], ...], v: list[float] | tuple[float, ...]) -> list[float]:
    return [m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2] for i in range(3)]


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _blend_yaw(a: float, b: float, w: float) -> float:
    return _wrap_angle(a + w * _wrap_angle(b - a))


# OBB tuple: (id, cx, cy, cz, yaw, hx, hy, hz)
OBB = tuple[str, float, float, float, float, float, float, float]

_NON_SOLID_PART_RE = re.compile(
    r"(?:^|_)(?:foliage|canopy|crown|frond|fronds|fern|netting|safety_net|mesh_bay|glass|pane|glazing|"
    r"carpet|scatter|drift|litter|fallen|leaf_bed|snow_sheet|snow_drift|rug|mat|curtain|veil|"
    r"wire|cable|cord|rope|chain|bulb|lightbulb|lamp_glow|flame|steam|smoke)(?:_|\d|$)"
)
_FLOOR_PART_RE = re.compile(
    r"(?:^|_)(?:floor|ground|road|rut|verge|paving|pavement|roadbed|grass|flag|threshold|sill|slab|deck|courtyard_ground)(?:_|\d|$)"
)
_CEILING_PART_RE = re.compile(
    r"(?:^|_)(?:ceiling|soffit|roof|eave|eaves|gable|hip|ridge|rafter|lintel|header|tie_beam|wall_plate|beam|canopy)(?:_|\d|$)"
)
_TREE_SOLID_PART_RE = re.compile(r"(?:^|_)(?:trunk|stem|base|pit|curb|planter|pot|box)(?:_|\d|$)")
_DOOR_LEAF_PART_RE = re.compile(
    r"(?:^|_)(?:leaf|door_leaf|door_panel|door_stile|door_rail|shutter|gate_leaf|shed_door)(?:_|\d|$)"
)
_TERRAIN_FILLER_PART_RE = re.compile(r"^terrain_(?:bank|bollard|stone)_\d+$")


def _norm_person_size(ent: dict) -> tuple[float, float, float]:
    w, h, d = (float(v) for v in ent["size"])
    h = max(0.8, h)
    w = min(0.58, max(0.36, w))
    d = min(0.22 * h, max(0.24, d))
    return w, h, d


def normalize_person_proportions(world: dict) -> list[str]:
    """Clamp anatomically stretched person Z-depth (e.g., 0.92m UFO heads/torsos) in place."""
    fixed: list[str] = []
    for ent in world.get("entities", ()):
        if ent.get("kind") != "person":
            continue
        size = ent.get("size")
        if not size or len(size) < 3:
            continue
        w, h, d = (float(v) for v in size)
        max_d = max(0.36, 0.24 * h)
        if d <= max_d:
            continue
        target_d = round(min(0.34, 0.19 * h), 4)
        scale_z = target_d / d
        ent["size"] = [round(w, 4), round(h, 4), target_d]
        for part in ent.get("parts", ()):
            pos = part.get("position")
            psize = part.get("size")
            if pos and len(pos) >= 3:
                part["position"] = [pos[0], pos[1], round(float(pos[2]) * scale_z, 4)]
            if psize and len(psize) >= 3:
                part["size"] = [psize[0], psize[1], round(float(psize[2]) * scale_z, 4)]
        fixed.append(ent["id"])
    return fixed


def apply_door_openings(world: dict, plan: dict) -> list[str]:
    """Swing crossed door leaves open 85 degrees around their jamb hinge on a simulation world copy."""
    crossed: dict[str, set[str]] = {}
    for shot in plan.get("shots", ()):
        for item in shot.get("crossed_doors", ()):
            eid = item.get("entity_id")
            pid = item.get("part_id")
            if eid and pid:
                crossed.setdefault(eid, set()).add(pid)
    if not crossed:
        return []

    entities = {e["id"]: e for e in world.get("entities", ())}
    opened: list[str] = []
    for eid, part_ids in crossed.items():
        ent = entities.get(eid)
        if not ent:
            continue
        parts = ent.get("parts") or []
        by_id = {p["id"]: p for p in parts}
        # If there is a single clean leaf part, swing it open around its hinge edge (-X local).
        single_leaf = next((by_id[pid] for pid in part_ids if pid in by_id and pid.lower() in ("leaf", "door_leaf", "door_panel")), None)
        if single_leaf is not None and len(part_ids) == 1:
            lw, _lh, ld = (float(v) for v in single_leaf["size"])
            lpos = [float(v) for v in single_leaf["position"]]
            lrot = [float(v) for v in single_leaf.get("rotation", (0.0, 0.0, 0.0))]
            # Swing 85 degrees around the -X hinge edge so the leaf tucks flat against the jamb.
            angle = 1.48
            half = 0.5 * lw
            hinge_x = lpos[0] - half
            hinge_z = lpos[2]
            c, s = math.cos(angle), math.sin(angle)
            # In Three.js rotation.y = angle, local +X maps to (cos(a), 0, -sin(a)).
            single_leaf["position"] = [
                round(hinge_x + half * c, 4),
                round(lpos[1], 4),
                round(hinge_z - half * s, 4),
            ]
            single_leaf["rotation"] = [round(lrot[0], 4), round(lrot[1] + angle, 4), round(lrot[2], 4)]
            opened.append(f"{eid}.{single_leaf['id']}(swung)")
        else:
            # Multi-part door panel (stiles/rails/panel) -> remove leaf subparts cleanly.
            removed = [p["id"] for p in parts if p["id"] in part_ids or p.get("parent_id") in part_ids]
            if removed:
                rem_set = set(removed)
                ent["parts"] = [p for p in parts if p["id"] not in rem_set]
                opened.append(f"{eid}({len(rem_set)} parts opened)")
    return opened


def apply_terrain_clearances(world: dict, plan: dict) -> list[str]:
    """Remove procedural *_shell/*_ground corner terrain fillers that blocked a scripted walkway against a curb."""
    cleared: dict[str, set[str]] = {}
    for shot in plan.get("shots", ()):
        for item in shot.get("cleared_terrain_parts", ()):
            eid = item.get("entity_id")
            pid = item.get("part_id")
            if eid and pid:
                cleared.setdefault(eid, set()).add(pid)
    if not cleared:
        return []
    entities = {e["id"]: e for e in world.get("entities", ())}
    removed: list[str] = []
    for eid, pids in cleared.items():
        ent = entities.get(eid)
        if not ent or not ent.get("parts"):
            continue
        before = len(ent["parts"])
        ent["parts"] = [p for p in ent["parts"] if p["id"] not in pids and p.get("parent_id") not in pids]
        if len(ent["parts"]) < before:
            removed.append(f"{eid}({before - len(ent['parts'])} fillers cleared)")
    return removed


def _entity_obb(entity: dict, pos: list[float] | None = None, yaw_override: float | None = None,
                *, min_rx: float = 0.0, min_rz: float = 0.0) -> OBB:
    p = pos if pos is not None else entity["position"]
    if entity.get("kind") == "person":
        w, h, d = _norm_person_size(entity)
    else:
        w, h, d = (float(v) for v in entity["size"])
    yaw = float(entity.get("yaw", 0.0) if yaw_override is None else yaw_override)
    hx = max(min_rx, 0.5 * w)
    hy = 0.5 * h
    hz = max(min_rz, 0.5 * d)
    return (entity["id"], float(p[0]), float(p[1]) + hy, float(p[2]), yaw, hx, hy, hz)


def _is_door_entity(ent: dict) -> bool:
    st = (ent.get("structure_type") or "").lower()
    eid_l = ent["id"].lower()
    return st == "door" or any(tok in eid_l for tok in ("door", "doorway", "gate", "boundary"))


def _is_tree_entity(ent: dict) -> bool:
    st = (ent.get("structure_type") or "").lower()
    eid_l = ent["id"].lower()
    return st == "tree" or bool(re.search(r"(?:^|_)(?:tree|fern|ferns|foliage|canopy|hedge|shrub|bush)(?:_|\d|$)", eid_l))


def _part_world_obbs(
    entity: dict,
    *,
    floor_y: float = 0.0,
    is_shell: bool = False,
) -> tuple[list[OBB], list[tuple[str, str, OBB]], list[tuple[str, str, OBB]]]:
    parts = entity.get("parts") or ()
    by_id = {p["id"]: p for p in parts}
    cache: dict[str, tuple[list[float], tuple[tuple[float, float, float], ...]]] = {}
    root_pos = [float(v) for v in entity["position"]]
    root_mat = _rot_y_mat(float(entity.get("yaw", 0.0)))

    def resolve(pid: str | None):
        if pid is None:
            return root_pos, root_mat
        if pid in cache:
            return cache[pid]
        part = by_id[pid]
        p_pos, p_mat = resolve(part.get("parent_id"))
        off = _mat_vec(p_mat, part["position"])
        w_pos = [p_pos[i] + off[i] for i in range(3)]
        rx, ry, rz = (float(v) for v in part.get("rotation", (0.0, 0.0, 0.0)))
        w_mat = _mat_mul(p_mat, _euler_xyz_mat(rx, ry, rz))
        cache[pid] = (w_pos, w_mat)
        return cache[pid]

    is_door = _is_door_entity(entity)
    is_tree = _is_tree_entity(entity)
    is_ground_or_shell = is_shell or entity["id"].lower().endswith(("_shell", "_ground"))
    obbs: list[OBB] = []
    doors: list[tuple[str, str, OBB]] = []
    fillers: list[tuple[str, str, OBB]] = []
    for part in parts:
        pid = part["id"]
        pid_l = pid.lower()
        w, h, d = (float(v) for v in part["size"])
        if max(w, h, d) < 0.03:
            continue
        if _NON_SOLID_PART_RE.search(pid_l):
            continue
        if is_tree and not _TREE_SOLID_PART_RE.search(pid_l):
            continue

        w_pos, w_mat = resolve(pid)
        if abs(w_mat[1][1]) >= 0.90:
            part_yaw = math.atan2(w_mat[0][2], w_mat[0][0])
            hx, hy, hz = 0.5 * w, 0.5 * h, 0.5 * d
        else:
            part_yaw = 0.0
            hx = 0.5 * sum(abs(w_mat[0][j]) * (w, h, d)[j] for j in range(3))
            hy = 0.5 * sum(abs(w_mat[1][j]) * (w, h, d)[j] for j in range(3))
            hz = 0.5 * sum(abs(w_mat[2][j]) * (w, h, d)[j] for j in range(3))

        bot_y = w_pos[1] - hy
        top_y = w_pos[1] + hy

        # Overhead beams, lintels, roofs, hanging ferns, range hoods do not block floor walking.
        if bot_y >= floor_y + 1.48:
            continue
        if _CEILING_PART_RE.search(pid_l) and bot_y >= floor_y + 1.20:
            continue
        # Flat floors, carpets, thresholds, road slabs do not block floor walking.
        # Keep terrain_curb_* ALWAYS SOLID (height ~0.22m) so actors never step into/through curbs!
        is_curb = pid_l.startswith("terrain_curb_")
        if not is_curb and top_y <= floor_y + 0.18:
            continue
        if _FLOOR_PART_RE.search(pid_l) and top_y <= floor_y + 0.25:
            continue
        if is_shell and not is_curb:
            if min(hx, hz) > 2.0 and top_y <= floor_y + 0.30:
                continue

        obb: OBB = (f"{entity['id']}.{pid}", w_pos[0], w_pos[1], w_pos[2], part_yaw, hx, hy, hz)
        if is_door and _DOOR_LEAF_PART_RE.search(pid_l):
            doors.append((entity["id"], pid, obb))
        elif is_ground_or_shell and _TERRAIN_FILLER_PART_RE.match(pid_l):
            fillers.append((entity["id"], pid, obb))
        else:
            obbs.append(obb)
    return obbs, doors, fillers


def _collect_obstacles(
    world: dict,
    visible_scenes: set[str],
    hidden: set[str],
    tracked: set[str],
    *,
    floor_y: float = 0.0,
) -> tuple[list[OBB], list[tuple[str, str, OBB]], list[tuple[str, str, OBB]]]:
    obbs: list[OBB] = []
    door_leaves: list[tuple[str, str, OBB]] = []
    terrain_fillers: list[tuple[str, str, OBB]] = []
    for ent in world.get("entities", ()):
        eid = ent["id"]
        if eid in hidden or eid in tracked:
            continue
        if ent.get("scene_id") not in visible_scenes:
            continue
        if ent.get("kind") == "person":
            continue

        is_shell = eid.endswith("_shell") or ent.get("structure_type") in ("room", "terrain", "floor")
        if is_shell:
            if ent.get("parts"):
                p_obbs, p_doors, p_fillers = _part_world_obbs(ent, floor_y=floor_y, is_shell=True)
                obbs.extend(p_obbs)
                door_leaves.extend(p_doors)
                terrain_fillers.extend(p_fillers)
            continue

        ey = float(ent["position"][1])
        eh = float(ent["size"][1])
        if ey >= floor_y + 1.48:
            continue
        if ey + eh <= floor_y + 0.18:
            continue

        parts = ent.get("parts") or ()
        if parts and (ent.get("kind") == "architecture" or max(float(v) for v in ent["size"]) > 1.15 or _is_tree_entity(ent)):
            p_obbs, p_doors, p_fillers = _part_world_obbs(ent, floor_y=floor_y, is_shell=False)
            obbs.extend(p_obbs)
            door_leaves.extend(p_doors)
            terrain_fillers.extend(p_fillers)
        elif not _is_tree_entity(ent):
            obbs.append(_entity_obb(ent))
    return obbs, door_leaves, terrain_fillers


def _union_floor_bounds(world: dict, visible_scenes: set[str]) -> tuple | None:
    boxes = []
    for s in visible_scenes:
        res = _floor(world, s)
        if res:
            fx, fy, fz, fw, _fh, fd = res[2]
            boxes.append((fx - 0.5 * fw, fx + 0.5 * fw, fy, fz - 0.5 * fd, fz + 0.5 * fd))
    if not boxes:
        return None
    x0 = min(b[0] for b in boxes)
    x1 = max(b[1] for b in boxes)
    fy = min(b[2] for b in boxes)
    z0 = min(b[3] for b in boxes)
    z1 = max(b[4] for b in boxes)
    return (0.5 * (x0 + x1), fy, 0.5 * (z0 + z1), x1 - x0, 3.0, z1 - z0)


def _interp_key(keys: list[dict], frame: int) -> dict:
    if frame <= keys[0]["frame"]:
        return {
            "frame": frame,
            "position": list(keys[0]["position"]),
            "yaw": float(keys[0].get("yaw", 0.0)),
        }
    if frame >= keys[-1]["frame"]:
        return {
            "frame": frame,
            "position": list(keys[-1]["position"]),
            "yaw": float(keys[-1].get("yaw", 0.0)),
        }
    for a, b in zip(keys, keys[1:]):
        if a["frame"] <= frame <= b["frame"]:
            if a["frame"] == b["frame"]:
                return {
                    "frame": frame,
                    "position": list(a["position"]),
                    "yaw": float(a.get("yaw", 0.0)),
                }
            w = (frame - a["frame"]) / (b["frame"] - a["frame"])
            return {
                "frame": frame,
                "position": [a["position"][i] + w * (b["position"][i] - a["position"][i]) for i in range(3)],
                "yaw": _blend_yaw(float(a.get("yaw", 0.0)), float(b.get("yaw", 0.0)), w),
            }
    return {
        "frame": frame,
        "position": list(keys[-1]["position"]),
        "yaw": float(keys[-1].get("yaw", 0.0)),
    }


def _dist_to_obb(pt: list[float], obb: OBB) -> float:
    _oid, cx, cy, cz, yaw, hx, hy, hz = obb
    c, s = math.cos(yaw), math.sin(yaw)
    sx, sy, sz = pt[0] - cx, pt[1] - cy, pt[2] - cz
    lx = c * sx - s * sz
    lz = s * sx + c * sz
    dx = max(0.0, abs(lx) - hx)
    dy = max(0.0, abs(sy) - hy)
    dz = max(0.0, abs(lz) - hz)
    return math.hypot(dx, dy, dz)


def _dist_xz_to_obb(x: float, z: float, obb: OBB) -> float:
    _oid, cx, _cy, cz, yaw, hx, _hy, hz = obb
    c, s = math.cos(yaw), math.sin(yaw)
    sx, sz = x - cx, z - cz
    lx = c * sx - s * sz
    lz = s * sx + c * sz
    dx = max(0.0, abs(lx) - hx)
    dz = max(0.0, abs(lz) - hz)
    return math.hypot(dx, dz)


def _detect_carried_props(
    entities: dict[str, dict],
    tracks: dict[str, list[dict]],
    visible_people: list[str],
    held_poses: dict[str, dict],
) -> dict[str, dict]:
    """Detect props carried by a moving person over contiguous keyframe spans BEFORE pathfinding."""
    carried: dict[str, dict] = {}
    if not visible_people:
        return carried

    def person_pose(pid: str, frame: int) -> tuple[list[float], float]:
        if pid in tracks:
            s = _interp_key(tracks[pid], frame)
            return s["position"], float(s["yaw"])
        src = held_poses.get(pid, entities[pid])
        return list(src["position"]), float(src.get("yaw", 0.0))

    for qid, q_keys in tracks.items():
        q_ent = entities.get(qid)
        if not q_ent or q_ent.get("kind") != "prop":
            continue
        qw, qh, qd = (float(v) for v in q_ent["size"])
        if max(qw, qh, qd) >= 0.85 or len(q_keys) < 2:
            continue

        # Evaluate each candidate person independently so adjacent bystanders never break a carrier span.
        best_span = None
        for pid in visible_people:
            eligible = []
            for k in q_keys:
                f = k["frame"]
                qx, qy, qz = (float(v) for v in k["position"])
                p_pos, _ = person_pose(pid, f)
                rel_y = qy - p_pos[1]
                d_xz = math.hypot(qx - p_pos[0], qz - p_pos[2])
                eligible.append(0.28 <= rel_y <= 1.48 and d_xz <= 0.48)

            i = 0
            while i < len(q_keys):
                if not eligible[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < len(q_keys) and eligible[j + 1]:
                    if abs(float(q_keys[j + 1]["position"][1]) - float(q_keys[j]["position"][1])) > 0.32:
                        break
                    j += 1
                if j > i:
                    f0, f1 = q_keys[i]["frame"], q_keys[j]["frame"]
                    p0, _ = person_pose(pid, f0)
                    p1, _ = person_pose(pid, f1)
                    q0 = q_keys[i]["position"]
                    q1 = q_keys[j]["position"]
                    q_disp = sum(
                        math.hypot(
                            float(q_keys[m + 1]["position"][0]) - float(q_keys[m]["position"][0]),
                            float(q_keys[m + 1]["position"][2]) - float(q_keys[m]["position"][2]),
                        )
                        for m in range(i, j)
                    )
                    p_span_pts = [p0] + (
                        [k["position"] for k in tracks[pid] if f0 < k["frame"] < f1] if pid in tracks else []
                    ) + [p1]
                    p_disp = sum(
                        math.hypot(float(b[0]) - float(a[0]), float(b[2]) - float(a[2]))
                        for a, b in zip(p_span_pts, p_span_pts[1:])
                    )
                    # Require BOTH person and prop to move together without drifting apart at intermediate frames.
                    if p_disp >= 0.25 and q_disp >= 0.25:
                        check_frames = sorted(
                            {q_keys[m]["frame"] for m in range(i, j + 1)}
                            | ({k["frame"] for k in tracks[pid] if f0 < k["frame"] < f1} if pid in tracks else set())
                            | {(f0 + f1) // 2}
                        )
                        dists = []
                        for cf in check_frames:
                            qp = _interp_key(q_keys, cf)["position"]
                            pp, _ = person_pose(pid, cf)
                            dists.append(math.hypot(qp[0] - pp[0], qp[2] - pp[2]))
                        max_d = max(dists)
                        mean_d = sum(dists) / len(dists)
                        vec_err = math.hypot(
                            (float(q1[0]) - float(q0[0])) - (p1[0] - p0[0]),
                            (float(q1[2]) - float(q0[2])) - (p1[2] - p0[2]),
                        )
                        if max_d <= 0.55 and vec_err <= 0.50 * max(p_disp, q_disp) + 0.30:
                            score = (f1 - f0, -round(mean_d, 3))
                            if best_span is None or score > best_span[0]:
                                best_span = (score, pid, i, j)
                i = j + 1

        if best_span is None:
            continue

        _, pid, i0, i1 = best_span
        p_ent = entities[pid]
        p_w, p_h, p_d = _norm_person_size(p_ent)

        # Compute mean authored local carry offset (lat > 0 = right/+X, fwd > 0 = front/+Z).
        lats, fwds, rel_ys = [], [], []
        for idx in range(i0, i1 + 1):
            k = q_keys[idx]
            p_pos, p_yaw = person_pose(pid, k["frame"])
            dx = float(k["position"][0]) - p_pos[0]
            dz = float(k["position"][2]) - p_pos[2]
            c, s = math.cos(p_yaw), math.sin(p_yaw)
            lats.append(dx * c - dz * s)
            fwds.append(dx * s + dz * c)
            rel_ys.append(float(k["position"][1]) - p_pos[1])
        auth_lat = sum(lats) / len(lats)
        auth_fwd = sum(fwds) / len(fwds)
        auth_rel_y = sum(rel_ys) / len(rel_ys)

        two_hand = (
            (max(qw, qd) >= 0.24 and abs(auth_lat) <= 0.14)
            or (abs(auth_lat) <= 0.08 and auth_fwd >= 0.18 and auth_rel_y >= 0.90 and max(qw, qd) >= 0.22)
        )
        if two_hand:
            lat = 0.0
            fwd = max(0.32, min(0.42, 0.5 * p_d + 0.5 * min(qw, qd) + 0.10))
            carry_rel_y = max(0.50 * p_h, min(0.62 * p_h, auth_rel_y))
            hands = ["left", "right"]
        else:
            side = "right" if auth_lat >= -0.04 else "left"
            sign = 1.0 if side == "right" else -1.0
            lat = sign * max(0.22, min(0.29, 0.5 * p_w + 0.04))
            fwd = max(0.20, min(0.30, auth_fwd if auth_fwd > 0.16 else 0.24))
            carry_rel_y = max(0.42 * p_h, min(0.52 * p_h, auth_rel_y))
            hands = [side]

        carried[qid] = {
            "carrier": pid,
            "start_frame": q_keys[i0]["frame"],
            "end_frame": q_keys[i1]["frame"],
            "lat": round(lat, 4),
            "fwd": round(fwd, 4),
            "carry_rel_y": round(carry_rel_y, 4),
            "hands": hands,
        }
    return carried


class _NavGrid:
    """2D XZ occupancy grid built from exact local-frame OBBs for fast BFS snap and 8-connected A*."""

    def __init__(
        self,
        obstacles: list[OBB],
        bounds: tuple[float, float, float, float],
        *,
        primary_r: float = 0.24,
        tight_r: float = 0.15,
        soft_r: float = 0.40,
        floor_box: tuple[float, float, float, float] | None = None,
    ):
        x0, x1, z0, z1 = bounds
        span = max(x1 - x0, z1 - z0, 1.0)
        self.cell = max(0.08, span / 240.0)
        self.x0 = x0
        self.z0 = z0
        self.nx = max(4, int(math.ceil((x1 - x0) / self.cell)) + 1)
        self.nz = max(4, int(math.ceil((z1 - z0) / self.cell)) + 1)
        self.floor_box = floor_box
        n = self.nx * self.nz
        self.blocked = bytearray(n)
        self.tight = bytearray(n)
        self.near = bytearray(n)

        for obb in obstacles:
            self._rasterize(obb, primary_r, tight_r, soft_r)

    def _rasterize(self, obb: OBB, primary_r: float, tight_r: float, soft_r: float) -> None:
        _oid, cx, _cy, cz, yaw, hx, _hy, hz = obb
        c, s = math.cos(yaw), math.sin(yaw)
        # Conservative world AABB for iteration range using soft_r.
        wx_ext = abs(c) * (hx + soft_r) + abs(s) * (hz + soft_r)
        wz_ext = abs(s) * (hx + soft_r) + abs(c) * (hz + soft_r)
        ix0 = max(0, int(math.floor((cx - wx_ext - self.x0) / self.cell)))
        ix1 = min(self.nx - 1, int(math.ceil((cx + wx_ext - self.x0) / self.cell)))
        iz0 = max(0, int(math.floor((cz - wz_ext - self.z0) / self.cell)))
        iz1 = min(self.nz - 1, int(math.ceil((cz + wz_ext - self.z0) / self.cell)))
        if ix0 > ix1 or iz0 > iz1:
            return

        hx_s, hz_s = hx + soft_r, hz + soft_r
        hx_p, hz_p = hx + primary_r, hz + primary_r
        hx_t, hz_t = hx + tight_r, hz + tight_r
        nx = self.nx
        for iz in range(iz0, iz1 + 1):
            wz = self.z0 + (iz + 0.5) * self.cell
            sz = wz - cz
            row = iz * nx
            for ix in range(ix0, ix1 + 1):
                wx = self.x0 + (ix + 0.5) * self.cell
                sx = wx - cx
                lx = abs(c * sx - s * sz)
                lz = abs(s * sx + c * sz)
                if lx <= hx_s and lz <= hz_s:
                    idx = row + ix
                    self.near[idx] = 1
                    if lx <= hx_p and lz <= hz_p:
                        self.blocked[idx] = 1
                        if lx <= hx_t and lz <= hz_t:
                            self.tight[idx] = 1

    def world_to_grid(self, x: float, z: float) -> tuple[int, int]:
        ix = max(0, min(self.nx - 1, int(math.floor((x - self.x0) / self.cell))))
        iz = max(0, min(self.nz - 1, int(math.floor((z - self.z0) / self.cell))))
        return ix, iz

    def grid_to_world(self, ix: int, iz: int) -> tuple[float, float]:
        return self.x0 + (ix + 0.5) * self.cell, self.z0 + (iz + 0.5) * self.cell

    def is_blocked(self, x: float, z: float, *, tight: bool = False) -> bool:
        ix, iz = self.world_to_grid(x, z)
        arr = self.tight if tight else self.blocked
        return bool(arr[iz * self.nx + ix])

    def _in_floor(self, wx: float, wz: float) -> bool:
        if not self.floor_box:
            return True
        fx0, fx1, fz0, fz1 = self.floor_box
        return fx0 <= wx <= fx1 and fz0 <= wz <= fz1

    def snap_free(
        self,
        x: float,
        z: float,
        *,
        max_radius: float = 3.5,
        anchor: tuple[float, float] | None = None,
    ) -> tuple[float, float, bool]:
        if not self.is_blocked(x, z, tight=False):
            return x, z, False
        orig_in_floor = self._in_floor(x, z)
        orig_anchor_d = math.hypot(x - anchor[0], z - anchor[1]) if anchor else None
        max_steps = max(4, int(math.ceil(max_radius / self.cell)))
        sx, sz = self.world_to_grid(x, z)

        for use_tight in (False, True):
            arr = self.tight if use_tight else self.blocked
            visited = bytearray(self.nx * self.nz)
            q = collections.deque([(sx, sz)])
            visited[sz * self.nx + sx] = 1
            best = None
            best_score = float("inf")
            found_dist = None

            while q:
                cx, cz = q.popleft()
                wx, wz = self.grid_to_world(cx, cz)
                d = math.hypot(wx - x, wz - z)
                if found_dist is not None and d > max(found_dist + 1.4, 2.0):
                    continue
                if d > max_radius:
                    continue
                idx = cz * self.nx + cx
                if not arr[idx]:
                    pen = 0.0
                    if orig_in_floor and not self._in_floor(wx, wz):
                        pen += 2.2
                    if self.near[idx]:
                        pen += 0.08
                    if anchor is not None and d > 0.35:
                        ad = math.hypot(wx - anchor[0], wz - anchor[1])
                        if orig_anchor_d is not None and ad > orig_anchor_d + 0.05:
                            pen += 2.4
                        else:
                            pen += 0.15 * ad
                    score = d + pen
                    if score < best_score:
                        best_score = score
                        best = (wx, wz)
                        if found_dist is None:
                            found_dist = d
                    continue
                if abs(cx - sx) >= max_steps and abs(cz - sz) >= max_steps:
                    continue
                for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                    nx_, nz_ = cx + dx, cz + dz
                    if 0 <= nx_ < self.nx and 0 <= nz_ < self.nz:
                        nidx = nz_ * self.nx + nx_
                        if not visited[nidx]:
                            visited[nidx] = 1
                            q.append((nx_, nz_))
            if best is not None:
                return best[0], best[1], True
        return x, z, False

    def line_clear(self, ax: float, az: float, bx: float, bz: float, *, tight: bool = False) -> bool:
        dist = math.hypot(bx - ax, bz - az)
        if dist < 1e-4:
            return not self.is_blocked(ax, az, tight=tight)
        steps = max(2, int(math.ceil(dist / (0.5 * self.cell))))
        arr = self.tight if tight else self.blocked
        nx = self.nx
        for i in range(steps + 1):
            t = i / steps
            wx = ax + t * (bx - ax)
            wz = az + t * (bz - az)
            ix = max(0, min(nx - 1, int(math.floor((wx - self.x0) / self.cell))))
            iz = max(0, min(self.nz - 1, int(math.floor((wz - self.z0) / self.cell))))
            if arr[iz * nx + ix]:
                return False
        return True

    def find_path(self, ax: float, az: float, bx: float, bz: float) -> list[tuple[float, float]] | None:
        if self.line_clear(ax, az, bx, bz, tight=False):
            return [(ax, az), (bx, bz)]
        sx, sz = self.world_to_grid(ax, az)
        gx, gz = self.world_to_grid(bx, bz)
        if (sx, sz) == (gx, gz):
            return [(ax, az), (bx, bz)]

        dirs = (
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.41421356), (1, -1, 1.41421356), (-1, 1, 1.41421356), (-1, -1, 1.41421356),
        )
        nx, nz = self.nx, self.nz

        for use_tight in (False, True):
            arr = self.tight if use_tight else self.blocked
            start_idx = sz * nx + sx
            goal_idx = gz * nx + gx
            if arr[start_idx] or arr[goal_idx]:
                continue
            g_score = {start_idx: 0.0}
            came_from: dict[int, int] = {}
            heap: list[tuple[float, int, int, int]] = [(math.hypot(gx - sx, gz - sz), 0.0, sx, sz)]
            closed = bytearray(nx * nz)
            found = False
            expansions = 0

            while heap and expansions < 45000:
                _f, g, cx, cz = heapq.heappop(heap)
                cidx = cz * nx + cx
                if closed[cidx]:
                    continue
                if cidx == goal_idx:
                    found = True
                    break
                closed[cidx] = 1
                expansions += 1

                for dx, dz, step_cost in dirs:
                    nx_, nz_ = cx + dx, cz + dz
                    if not (0 <= nx_ < nx and 0 <= nz_ < nz):
                        continue
                    nidx = nz_ * nx + nx_
                    if closed[nidx] or arr[nidx]:
                        continue
                    # Disallow diagonal corner-cutting across two blocked orthogonal neighbors.
                    if dx != 0 and dz != 0 and (arr[cz * nx + nx_] or arr[nz_ * nx + cx]):
                        continue
                    extra = 0.22 * step_cost if self.near[nidx] else 0.0
                    ng = g + step_cost + extra
                    if ng < g_score.get(nidx, float("inf")):
                        g_score[nidx] = ng
                        came_from[nidx] = cidx
                        h = math.hypot(gx - nx_, gz - nz_)
                        heapq.heappush(heap, (ng + h, ng, nx_, nz_))

            if not found:
                continue

            # Reconstruct grid path and string-pull with exact line-of-sight checks.
            raw_pts: list[tuple[float, float]] = [(bx, bz)]
            cur = goal_idx
            while cur != start_idx:
                cur = came_from[cur]
                if cur == start_idx:
                    break
                raw_pts.append(self.grid_to_world(cur % nx, cur // nx))
            raw_pts.append((ax, az))
            raw_pts.reverse()

            smoothed: list[tuple[float, float]] = [raw_pts[0]]
            idx = 0
            while idx < len(raw_pts) - 1:
                chosen = idx + 1
                for probe in range(len(raw_pts) - 1, idx, -1):
                    if self.line_clear(raw_pts[idx][0], raw_pts[idx][1], raw_pts[probe][0], raw_pts[probe][1], tight=use_tight):
                        chosen = probe
                        break
                smoothed.append(raw_pts[chosen])
                idx = chosen
            return smoothed
        return None


def _align_walking_yaw(keys: list[dict], detour_frames: set[int]) -> int:
    """Align actor yaw along walking direction on transit edges while preserving stationary holds."""
    if len(keys) < 2:
        return 0
    changes = 0
    edge_info = []
    for a, b in zip(keys, keys[1:]):
        dx = float(b["position"][0]) - float(a["position"][0])
        dz = float(b["position"][2]) - float(a["position"][2])
        dist = math.hypot(dx, dz)
        df = b["frame"] - a["frame"]
        dt = max(1, df) / 24.0
        speed = dist / dt
        is_walk = dist >= 0.55 and df >= 10 and speed >= 0.22
        edge_info.append((is_walk, dist, math.atan2(dx, dz) if dist > 1e-4 else float(a.get("yaw", 0.0))))

    # 1. Align intermediate waypoints (and detour corners) along the walking tangent.
    for i in range(1, len(keys) - 1):
        prev_walk, _, prev_yaw = edge_info[i - 1]
        next_walk, _, next_yaw = edge_info[i]
        if i in detour_frames or keys[i]["frame"] in detour_frames:
            if prev_walk and next_walk:
                keys[i]["yaw"] = round(_blend_yaw(prev_yaw, next_yaw, 0.55), 4)
                changes += 1
            elif next_walk:
                keys[i]["yaw"] = round(next_yaw, 4)
                changes += 1
            elif prev_walk:
                keys[i]["yaw"] = round(prev_yaw, 4)
                changes += 1
        elif prev_walk and next_walk:
            # Smoothly orient mid-walk waypoints toward the walking direction if they were sliding sideways.
            target_yaw = _blend_yaw(prev_yaw, next_yaw, 0.55)
            cur_yaw = float(keys[i].get("yaw", 0.0))
            if abs(_wrap_angle(target_yaw - cur_yaw)) > 0.38:
                keys[i]["yaw"] = round(target_yaw, 4)
                changes += 1

    # 2. Insert quick turn-to-walk keys right after a stationary hold transitions into a walk.
    extra_turns: list[dict] = []
    existing_frames = {k["frame"] for k in keys}
    for i, (is_walk, dist, move_yaw) in enumerate(edge_info):
        if not is_walk:
            continue
        a, b = keys[i], keys[i + 1]
        df = b["frame"] - a["frame"]
        a_yaw = float(a.get("yaw", 0.0))
        if df >= 10 and abs(_wrap_angle(move_yaw - a_yaw)) > 0.42:
            if i == 0 and dist >= 0.60:
                # Actor begins walking immediately at shot start: face walk direction right away.
                a["yaw"] = round(move_yaw, 4)
                changes += 1
            else:
                turn_df = max(3, min(8, df // 5))
                tf = a["frame"] + turn_df
                if tf not in existing_frames and tf < b["frame"]:
                    w = turn_df / df
                    pos = [round(a["position"][j] + w * (b["position"][j] - a["position"][j]), 4) for j in range(3)]
                    extra_turns.append({"frame": tf, "position": pos, "yaw": round(move_yaw, 4)})
                    existing_frames.add(tf)
                    changes += 1
        # Also if the walk ends on a long transit where b has a very different authored yaw (e.g. turning
        # back to a workbench at arrival), insert an approach key 8 frames before b still facing walk direction.
        b_yaw = float(b.get("yaw", 0.0))
        if i == len(edge_info) - 1 and df >= 16 and abs(_wrap_angle(move_yaw - b_yaw)) > 0.65:
            app_df = max(4, min(10, df // 4))
            af = b["frame"] - app_df
            if af not in existing_frames and af > a["frame"]:
                w = (af - a["frame"]) / df
                pos = [round(a["position"][j] + w * (b["position"][j] - a["position"][j]), 4) for j in range(3)]
                extra_turns.append({"frame": af, "position": pos, "yaw": round(move_yaw, 4)})
                existing_frames.add(af)
                changes += 1

    if extra_turns:
        keys.extend(extra_turns)
        keys.sort(key=lambda k: k["frame"])
    return changes


def resolve_proxy_collisions(world: dict, plan: dict) -> tuple[dict, dict]:
    """Deterministically resolve actor-obstacle, actor-actor, carried-prop, door, and camera issues."""
    cleaned = copy.deepcopy(plan)
    entities = {e["id"]: e for e in world.get("entities", ())}
    scene_ids = {s["id"] for s in world.get("scenes", ())}
    visible_map = _passage_components(scene_ids, world.get("connections", ())) if "connections" in world else {
        s: [s] for s in scene_ids
    }
    person_ids = {eid for eid, e in entities.items() if e.get("kind") == "person"}

    stats = {
        "hidden_people": [],
        "person_obstacle_fixes": 0,
        "detour_waypoints_added": 0,
        "yaw_alignments": 0,
        "doors_opened": 0,
        "terrain_fillers_cleared": 0,
        "person_person_fixes": 0,
        "carried_props_coupled": 0,
        "prop_obstacle_fixes": 0,
        "camera_clearance_fixes": 0,
        "details": [],
    }

    held_poses: dict[str, dict] = {}
    for shot_idx, shot in enumerate(cleaned.get("shots", ())):
        sid = shot["scene_id"]
        visible_scenes = set(shot.get("visible_scene_ids") or visible_map.get(sid, [sid]))
        tracks = {t["entity_id"]: t["keys"] for t in shot.get("tracks", ())}
        tracked_ids = set(tracks)

        hidden = set(shot.get("hidden_entity_ids") or ())
        if "identity_ids" in shot:
            active = set(shot.get("identity_ids") or ()) | tracked_ids
            newly_hidden = sorted(pid for pid in person_ids if pid not in active and pid not in hidden)
            hidden.update(newly_hidden)
            if newly_hidden:
                stats["hidden_people"].append({"shot": shot_idx, "entities": newly_hidden})
        hidden &= set(entities)
        shot["hidden_entity_ids"] = sorted(hidden)

        floor_bounds = _union_floor_bounds(world, visible_scenes)
        visible_people = [
            eid for eid in sorted(person_ids)
            if eid not in hidden and (
                eid in tracks or (held_poses.get(eid, entities[eid]).get("scene_id") in visible_scenes)
            )
        ]
        # Derive true walking floor_y from visible people's feet (never trust _floor which can pick a ceiling deck!).
        foot_ys = [
            float(k["position"][1])
            for pid in visible_people
            for k in (tracks[pid] if pid in tracks else [held_poses.get(pid, entities[pid])])
        ]
        if foot_ys:
            floor_y = min(foot_ys)
        elif floor_bounds and float(floor_bounds[1]) < 0.8:
            floor_y = float(floor_bounds[1])
        else:
            floor_y = 0.0
        obstacles, door_leaves, terrain_fillers = _collect_obstacles(
            world, visible_scenes, hidden, tracked_ids, floor_y=floor_y
        )

        # Step 0: Detect carried props and overhead umbrellas/parasols BEFORE moving any person tracks.
        carried = _detect_carried_props(entities, tracks, visible_people, held_poses)
        overhead_props: dict[str, tuple[str, list[dict]]] = {}
        for qid, q_keys in tracks.items():
            if qid in carried:
                continue
            q_ent = entities.get(qid)
            if not q_ent or q_ent.get("kind") != "prop" or len(q_keys) < 2:
                continue
            for pid in visible_people:
                if pid not in tracks:
                    continue
                if all(
                    1.45 <= float(k["position"][1]) - float(_interp_key(tracks[pid], k["frame"])["position"][1]) <= 2.35
                    and math.hypot(
                        float(k["position"][0]) - float(_interp_key(tracks[pid], k["frame"])["position"][0]),
                        float(k["position"][2]) - float(_interp_key(tracks[pid], k["frame"])["position"][2]),
                    ) <= 0.45
                    for k in q_keys
                ):
                    overhead_props[qid] = (pid, copy.deepcopy(tracks[pid]))
                    break

        # Step 1: Detect which door leaves are traversed by person tracks; non-traversed leaves act as walls.
        crossed_doors: list[dict] = []
        for d_eid, d_pid, d_obb in door_leaves:
            crossed = False
            for pid in visible_people:
                if pid not in tracks:
                    continue
                pkeys = tracks[pid]
                pts = [k["position"] for k in pkeys]
                for a, b in zip(pts, pts[1:]):
                    steps = max(2, int(math.ceil(math.hypot(b[0] - a[0], b[2] - a[2]) / 0.15)))
                    for s_i in range(steps + 1):
                        t = s_i / steps
                        wx = a[0] + t * (b[0] - a[0])
                        wz = a[2] + t * (b[2] - a[2])
                        if _dist_xz_to_obb(wx, wz, d_obb) <= 0.45:
                            crossed = True
                            break
                    if crossed:
                        break
                if not crossed and pts and _dist_xz_to_obb(pts[0][0], pts[0][2], d_obb) <= 0.55:
                    crossed = True
                if crossed:
                    break
            if crossed:
                crossed_doors.append({"entity_id": d_eid, "part_id": d_pid})
                stats["doors_opened"] += 1
                stats["details"].append(f"shot{shot_idx}:door {d_eid}.{d_pid} opened for traversal")
            else:
                obstacles.append(d_obb)
        if crossed_doors:
            shot["crossed_doors"] = crossed_doors

        # Step 1b: Clear procedural *_shell/*_ground corner terrain fillers (bank/bollard/stone) ONLY when
        # they sit directly on top of a scripted human walkway or pinch a doorway/curb bottleneck.
        cleared_terrain_parts: list[dict] = []
        if terrain_fillers:
            for f_eid, f_pid, f_obb in terrain_fillers:
                blocks_script = False
                for pid in visible_people:
                    if pid not in tracks:
                        continue
                    pts = [k["position"] for k in tracks[pid]]
                    for pt in pts:
                        if _dist_xz_to_obb(float(pt[0]), float(pt[2]), f_obb) <= 0.48:
                            blocks_script = True
                            break
                    if blocks_script:
                        break
                    for a, b in zip(pts, pts[1:]):
                        steps = max(2, int(math.ceil(math.hypot(b[0] - a[0], b[2] - a[2]) / 0.15)))
                        for s_i in range(steps + 1):
                            t = s_i / steps
                            wx = a[0] + t * (b[0] - a[0])
                            wz = a[2] + t * (b[2] - a[2])
                            if _dist_xz_to_obb(wx, wz, f_obb) <= 0.42:
                                blocks_script = True
                                break
                        if blocks_script:
                            break
                    if blocks_script:
                        break
                if blocks_script:
                    cleared_terrain_parts.append({"entity_id": f_eid, "part_id": f_pid})
                    stats["terrain_fillers_cleared"] += 1
                    stats["details"].append(f"shot{shot_idx}:cleared procedural filler {f_eid}.{f_pid} blocking walkway")
                else:
                    obstacles.append(f_obb)
        if cleared_terrain_parts:
            shot["cleared_terrain_parts"] = cleared_terrain_parts

        # Build 2D occupancy grid covering floor bounds + all person keyframes.
        xs, zs = [], []
        floor_box = None
        if floor_bounds:
            fx, _fy, fz, fw, _fh, fd = floor_bounds
            floor_box = (fx - 0.5 * fw + 0.18, fx + 0.5 * fw - 0.18, fz - 0.5 * fd + 0.18, fz + 0.5 * fd - 0.18)
            xs.extend([fx - 0.5 * fw, fx + 0.5 * fw])
            zs.extend([fz - 0.5 * fd, fz + 0.5 * fd])
        for pid in visible_people:
            if pid in tracks:
                for k in tracks[pid]:
                    xs.append(float(k["position"][0]))
                    zs.append(float(k["position"][2]))
            else:
                p = held_poses.get(pid, entities[pid])["position"]
                xs.append(float(p[0]))
                zs.append(float(p[2]))
        if not xs:
            xs, zs = [-3.0, 3.0], [-3.0, 3.0]
        grid_bounds = (min(xs) - 1.6, max(xs) + 1.6, min(zs) - 1.6, max(zs) + 1.6)
        grid = _NavGrid(obstacles, grid_bounds, primary_r=0.24, tight_r=0.15, soft_r=0.40, floor_box=floor_box)

        # Pass 1: Snap blocked person keyframes via BFS, route obstructed edges via 8-connected A*, align walking yaw.
        cam_target = shot.get("camera", [{}])[0].get("target")
        cam_anchor = (float(cam_target[0]), float(cam_target[2])) if cam_target else None
        for eid, keys in list(tracks.items()):
            ent = entities.get(eid)
            if not ent or ent.get("kind") != "person" or not keys:
                continue

            orig_positions = [list(k["position"]) for k in keys]
            snapped_flags = []
            unblocked_pts = [
                (float(k["position"][0]), float(k["position"][2]))
                for k in keys
                if not grid.is_blocked(float(k["position"][0]), float(k["position"][2]), tight=False)
            ]
            for key in keys:
                ox, oy, oz = (float(v) for v in key["position"])
                anchor = (
                    min(unblocked_pts, key=lambda pt: math.hypot(pt[0] - ox, pt[1] - oz))
                    if unblocked_pts
                    else cam_anchor
                )
                nx_, nz_, snapped = grid.snap_free(ox, oz, max_radius=3.5, anchor=anchor)
                if snapped and math.hypot(nx_ - ox, nz_ - oz) > 0.015:
                    key["position"] = [round(nx_, 4), round(oy, 4), round(nz_, 4)]
                    snapped_flags.append(True)
                    stats["person_obstacle_fixes"] += 1
                    stats["details"].append(
                        f"shot{shot_idx}:{eid}@f{key['frame']} snapped ({ox:.2f},{oz:.2f})->({nx_:.2f},{nz_:.2f})"
                    )
                else:
                    snapped_flags.append(False)

            # Remove awkward frozen pauses created when snapping collapses two originally moving keys onto the same wall.
            if len(keys) >= 3:
                keep_idx = [0]
                for idx_k in range(1, len(keys) - 1):
                    prev_i = keep_idx[-1]
                    orig_d = math.hypot(
                        orig_positions[idx_k][0] - orig_positions[prev_i][0],
                        orig_positions[idx_k][2] - orig_positions[prev_i][2],
                    )
                    new_d = math.hypot(
                        keys[idx_k]["position"][0] - keys[prev_i]["position"][0],
                        keys[idx_k]["position"][2] - keys[prev_i]["position"][2],
                    )
                    if (
                        snapped_flags[idx_k]
                        and orig_d >= 0.35
                        and new_d < 0.35 * orig_d
                        and grid.line_clear(
                            keys[prev_i]["position"][0], keys[prev_i]["position"][2],
                            keys[idx_k + 1]["position"][0], keys[idx_k + 1]["position"][2],
                            tight=False,
                        )
                    ):
                        stats["details"].append(
                            f"shot{shot_idx}:{eid}@f{keys[idx_k]['frame']} smoothed collapsed snap pause"
                        )
                        continue
                    keep_idx.append(idx_k)
                keep_idx.append(len(keys) - 1)
                if len(keep_idx) < len(keys):
                    keys[:] = [keys[i] for i in keep_idx]

            new_keys: list[dict] = [keys[0]]
            detour_frames: set[int] = set()
            for a, b in zip(keys, keys[1:]):
                ax, ay, az = (float(v) for v in a["position"])
                bx, by, bz = (float(v) for v in b["position"])
                f0, f1 = a["frame"], b["frame"]
                dist = math.hypot(bx - ax, bz - az)
                if f1 - f0 >= 2 and dist > 0.14 and not grid.line_clear(ax, az, bx, bz, tight=False):
                    path = grid.find_path(ax, az, bx, bz)
                    if path and len(path) > 2:
                        # Compute cumulative arc length to assign strictly increasing integer frames.
                        cum = [0.0]
                        for p0, p1 in zip(path, path[1:]):
                            cum.append(cum[-1] + math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
                        total = cum[-1] or 1.0
                        inner = path[1:-1]
                        max_inner = max(0, f1 - f0 - 1)
                        if len(inner) > max_inner and max_inner > 0:
                            step = len(inner) / max_inner
                            sel = [int(i * step) for i in range(max_inner)]
                            inner = [inner[idx] for idx in sel]
                            cum_inner = [cum[idx + 1] for idx in sel]
                        else:
                            cum_inner = cum[1:-1]
                        prev_f = f0
                        for idx_w, ((wx, wz), arc) in enumerate(zip(inner, cum_inner)):
                            rem = len(inner) - idx_w
                            raw_f = int(round(f0 + (arc / total) * (f1 - f0)))
                            wf = max(prev_f + 1, min(f1 - rem, raw_f))
                            w_t = (wf - f0) / (f1 - f0)
                            wy = ay + w_t * (by - ay)
                            wyaw = _blend_yaw(float(a.get("yaw", 0.0)), float(b.get("yaw", 0.0)), w_t)
                            new_keys.append({
                                "frame": wf,
                                "position": [round(wx, 4), round(wy, 4), round(wz, 4)],
                                "yaw": round(wyaw, 4),
                            })
                            detour_frames.add(wf)
                            prev_f = wf
                            stats["detour_waypoints_added"] += 1
                        stats["details"].append(
                            f"shot{shot_idx}:{eid} f{f0}->f{f1} A* routed ({len(inner)} waypoints)"
                        )
                new_keys.append(b)
            keys[:] = new_keys

            yaw_fixes = _align_walking_yaw(keys, detour_frames)
            if yaw_fixes:
                stats["yaw_alignments"] += yaw_fixes

        # Pass 2: Dynamic Person-vs-Person separation on free grid cells.
        tracked_people = [pid for pid in visible_people if pid in tracks and tracks[pid]]
        if len(visible_people) >= 2 and tracked_people:
            shot_start = min(tracks[pid][0]["frame"] for pid in tracked_people)
            shot_end = max(tracks[pid][-1]["frame"] for pid in tracked_people)
            sample_frames = sorted(
                set(range(shot_start, shot_end + 1, 12))
                | {k["frame"] for pid in tracked_people for k in tracks[pid]}
                | {shot_end}
            )
            min_sep = 0.46
            for f in sample_frames:
                for idx_a, pid in enumerate(tracked_people):
                    pa = _interp_key(tracks[pid], f)
                    ax, ay, az = pa["position"]
                    pushed = False
                    for oid in visible_people:
                        if oid == pid:
                            continue
                        if oid in tracked_people and tracked_people.index(oid) > idx_a:
                            continue
                        po = _interp_key(tracks[oid], f) if oid in tracks else held_poses.get(oid, entities[oid])
                        ox, _oy, oz = po["position"]
                        dx, dz = ax - ox, az - oz
                        d = math.hypot(dx, dz)
                        if d < min_sep:
                            if d < 1e-4:
                                dx, dz, d = 1.0, 0.0, 1.0
                            need = (min_sep + 0.06) - d
                            cand_x = ax + (dx / d) * need
                            cand_z = az + (dz / d) * need
                            sx, sz, _ = grid.snap_free(cand_x, cand_z, max_radius=1.2)
                            if math.hypot(sx - ox, sz - oz) > d + 0.03:
                                ax, az = sx, sz
                                pushed = True
                    if pushed:
                        existing = next((k for k in tracks[pid] if k["frame"] == f), None)
                        if existing is not None:
                            existing["position"] = [round(ax, 4), round(ay, 4), round(az, 4)]
                        else:
                            tracks[pid].append({
                                "frame": f,
                                "position": [round(ax, 4), round(ay, 4), round(az, 4)],
                                "yaw": round(float(pa["yaw"]), 4),
                            })
                            tracks[pid].sort(key=lambda k: k["frame"])
                        stats["person_person_fixes"] += 1
                        stats["details"].append(f"shot{shot_idx}:{pid}@f{f} separated from nearby person")

        # Pass 3: Coupled carried-prop trajectory synthesis + carry_bindings for arm IK.
        carry_bindings: list[dict] = []
        for qid, spec in carried.items():
            carrier = spec["carrier"]
            f_start = spec["start_frame"]
            f_end = spec["end_frame"]
            lat = spec["lat"]
            fwd = spec["fwd"]
            carry_rel_y = spec["carry_rel_y"]
            q_keys = tracks[qid]
            p_keys = tracks.get(carrier)

            before = [k for k in q_keys if k["frame"] < f_start]
            after = [k for k in q_keys if k["frame"] > f_end]
            sync_frames = {f_start, f_end}
            if p_keys:
                for pk in p_keys:
                    if f_start <= pk["frame"] <= f_end:
                        sync_frames.add(pk["frame"])
            # Preserve any authored prop frames inside the carry span too for smooth timing.
            for qk in q_keys:
                if f_start <= qk["frame"] <= f_end:
                    sync_frames.add(qk["frame"])

            synth: list[dict] = []
            for f in sorted(sync_frames):
                if p_keys:
                    ps = _interp_key(p_keys, f)
                    px, py, pz = ps["position"]
                    pyaw = float(ps["yaw"])
                else:
                    src = held_poses.get(carrier, entities[carrier])
                    px, py, pz = (float(v) for v in src["position"])
                    pyaw = float(src.get("yaw", 0.0))
                c, s = math.cos(pyaw), math.sin(pyaw)
                qx = px + lat * c + fwd * s
                qz = pz - lat * s + fwd * c
                qy = py + carry_rel_y
                synth.append({
                    "frame": f,
                    "position": [round(qx, 4), round(qy, 4), round(qz, 4)],
                    "yaw": round(pyaw, 4),
                })

            q_keys[:] = before + synth + after
            carry_bindings.append({
                "prop": qid,
                "receiver": carrier,
                "taking_hands": spec["hands"],
                "start_frame": f_start,
                "end_frame": f_end,
            })
            stats["carried_props_coupled"] += 1
            stats["details"].append(
                f"shot{shot_idx}:{qid} coupled to {carrier} f{f_start}..f{f_end} ({','.join(spec['hands'])})"
            )
        if carry_bindings:
            shot["carry_bindings"] = carry_bindings

        # Keep overhead umbrellas/parasols shifted identically with any carrier XZ adjustment.
        for qid, (carrier, orig_p_keys) in overhead_props.items():
            if carrier not in tracks or qid not in tracks:
                continue
            for qk in tracks[qid]:
                f = qk["frame"]
                old_p = _interp_key(orig_p_keys, f)["position"]
                new_p = _interp_key(tracks[carrier], f)["position"]
                dx, dz = new_p[0] - old_p[0], new_p[2] - old_p[2]
                if math.hypot(dx, dz) > 0.01:
                    qk["position"] = [
                        round(float(qk["position"][0]) + dx, 4),
                        round(float(qk["position"][1]), 4),
                        round(float(qk["position"][2]) + dz, 4),
                    ]

        # Pass 4: Camera clearance from visible solid OBBs and ALL sampled actor positions across the shot.
        cam_boxes = list(obstacles)
        person_cam_boxes: list[OBB] = []
        for pid in visible_people:
            if pid in tracks and tracks[pid]:
                pkeys = tracks[pid]
                f0_p, f1_p = pkeys[0]["frame"], pkeys[-1]["frame"]
                s_frames = sorted(set(range(f0_p, f1_p + 1, 6)) | {k["frame"] for k in pkeys})
                for sf in s_frames:
                    ps = _interp_key(pkeys, sf)
                    person_cam_boxes.append(_entity_obb(entities[pid], ps["position"], ps["yaw"], min_rx=0.22, min_rz=0.22))
            else:
                p_sample = held_poses.get(pid, entities[pid])
                person_cam_boxes.append(_entity_obb(entities[pid], p_sample["position"], p_sample.get("yaw"), min_rx=0.22, min_rz=0.22))

        for ckey in shot.get("camera", ()):
            cp = list(ckey["position"])
            tgt = ckey["target"]
            # 4a. Keep camera >= 0.45m away from any actor's full walking trajectory (prevents head near-plane flashes!).
            for _ in range(4):
                nearest_p = min(((obb, _dist_to_obb(cp, obb)) for obb in person_cam_boxes),
                                key=lambda item: item[1], default=None)
                if not nearest_p or nearest_p[1] >= 0.45:
                    break
                p_obb, p_dist = nearest_p
                need = min(0.65, 0.52 - p_dist)
                # Prefer stepping camera back along view ray (away from target) if that stays clear of walls.
                back = [cp[i] - tgt[i] for i in range(3)]
                blen = math.hypot(*back) or 1.0
                cand = [
                    cp[0] + (back[0] / blen) * need,
                    cp[1] + max(0.0, (back[1] / blen) * need) + 0.08,
                    cp[2] + (back[2] / blen) * need,
                ]
                cand_wall_d = min((_dist_to_obb(cand, ob) for ob in cam_boxes), default=9.9)
                if cand_wall_d >= 0.22 and _dist_to_obb(cand, p_obb) > p_dist + 0.05:
                    cp = cand
                    stats["camera_clearance_fixes"] += 1
                    stats["details"].append(f"shot{shot_idx}:cam@f{ckey['frame']} pulled back from moving {p_obb[0]}")
                    continue
                # Otherwise step radially away from the actor in XZ + slight upward lift.
                vx, vz = cp[0] - p_obb[1], cp[2] - p_obb[3]
                vlen = math.hypot(vx, vz) or 1.0
                cand2 = [cp[0] + (vx / vlen) * need, cp[1] + 0.12, cp[2] + (vz / vlen) * need]
                if min((_dist_to_obb(cand2, ob) for ob in cam_boxes), default=9.9) >= 0.18:
                    cp = cand2
                    stats["camera_clearance_fixes"] += 1
                    stats["details"].append(f"shot{shot_idx}:cam@f{ckey['frame']} shifted off moving {p_obb[0]}")
                    continue
                # Final fallback: lift camera slightly above head level.
                cp[1] += min(0.45, need)
                stats["camera_clearance_fixes"] += 1
                stats["details"].append(f"shot{shot_idx}:cam@f{ckey['frame']} lifted over {p_obb[0]}")

            # 4b. Keep camera >= 0.18m clear of static solid obstacles.
            for _ in range(3):
                nearest = min(((obb, _dist_to_obb(cp, obb)) for obb in cam_boxes),
                              key=lambda item: item[1], default=None)
                if not nearest or nearest[1] >= 0.18:
                    break
                obb, dist = nearest
                need = min(0.65, 0.24 - dist)
                ray = [tgt[i] - cp[i] for i in range(3)]
                rlen = math.hypot(*ray)
                if rlen > 0.45:
                    step = min(need, rlen - 0.35)
                    trial = [cp[i] + (ray[i] / rlen) * step for i in range(3)]
                    if _dist_to_obb(trial, obb) > dist + 0.02:
                        cp = trial
                        stats["camera_clearance_fixes"] += 1
                        stats["details"].append(f"shot{shot_idx}:cam@f{ckey['frame']} stepped toward target from {obb[0]}")
                        continue
                vx, vz = cp[0] - obb[1], cp[2] - obb[3]
                vlen = math.hypot(vx, vz) or 1.0
                cp[0] += (vx / vlen) * need
                cp[2] += (vz / vlen) * need
                stats["camera_clearance_fixes"] += 1
                stats["details"].append(f"shot{shot_idx}:cam@f{ckey['frame']} pushed off {obb[0]}")
            ckey["position"] = [round(v, 4) for v in cp]

        for eid, keys in tracks.items():
            last = keys[-1]
            held_poses[eid] = {"scene_id": sid, "position": list(last["position"]), "yaw": last.get("yaw", 0.0)}

    return cleaned, stats
