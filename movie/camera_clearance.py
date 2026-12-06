"""Preserve a shot's authored focus and movement while clearing the lens and its sightline."""

import math
import re
from functools import partial

from . import vehicle_camera
from .block_agent import _clear_view, _sample
from .extend_agent import _floor
from .rebuild_delta import _blocked, _blocking_boxes


def _min_box_margin(point, boxes):
    if not boxes:
        return float("inf")
    px, py, pz = point
    best = float("inf")
    for _, (x, y, z), cs, sn, half in boxes:
        sx, sy, sz = px - x, py - y, pz - z
        lx = cs * sx - sn * sz
        ly = sy
        lz = sn * sx + cs * sz
        margin = max(abs(lx) - half[0], abs(ly) - half[1], abs(lz) - half[2])
        if margin < best:
            best = margin
    return best


def _inside(point, bounds, margin):
    x, y, z, width, height, depth = bounds
    return (
        abs(point[0] - x) <= width / 2 + margin
        and abs(point[2] - z) <= depth / 2 + margin
        and y - 0.12 <= point[1] <= y + height + 0.12
    )


def _screen_xy(point, key, aspect=16 / 9):
    eye = key["position"]
    target = key["target"]
    fov = float(key.get("fov", 45.0))
    fx, fy, fz = (target[i] - eye[i] for i in range(3))
    flen = math.hypot(fx, fy, fz)
    if flen <= 1e-6 or not (0.0 < fov < 180.0):
        return None
    fwd = (fx / flen, fy / flen, fz / flen)
    rx, rz = -fwd[2], fwd[0]
    rlen = math.hypot(rx, rz)
    right = (rx / rlen, 0.0, rz / rlen) if rlen > 1e-6 else (1.0, 0.0, 0.0)
    up = (
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
    )
    dx, dy, dz = (point[i] - eye[i] for i in range(3))
    vz = dx * fwd[0] + dy * fwd[1] + dz * fwd[2]
    if vz <= 0.05:
        return None
    vx = dx * right[0] + dy * right[1] + dz * right[2]
    vy = dx * up[0] + dy * up[1] + dz * up[2]
    tan_half = math.tan(math.radians(fov) / 2.0)
    sx = 50.0 + (vx / vz) * (50.0 / aspect) / tan_half
    sy = 50.0 - (vy / vz) * 50.0 / tan_half
    return sx, sy, vz


def _eye(key, pivot, degrees, scale):
    x, y, z = key["position"]
    dx, dz = x - pivot[0], z - pivot[2]
    cs, sn = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return [pivot[0] + scale * (cs * dx - sn * dz), y, pivot[2] + scale * (sn * dx + cs * dz)]


def _interpolate(a, b, frame):
    w = (frame - a["frame"]) / (b["frame"] - a["frame"])
    return {
        "frame": frame,
        **{k: [u + w * (v - u) for u, v in zip(a[k], b[k])] for k in ("position", "target")},
        "fov": a["fov"] + w * (b["fov"] - a["fov"]),
    }


def _score(observations, region, bounds, boxes, fixed_center, profile_direction, degrees, scale):
    loss = 0
    worst_foreground = 0
    for key, bodies, carried in observations:
        eye = _eye(key, fixed_center or key["target"], degrees, scale)
        target = key["target"]
        if (
            region in bounds
            and not _inside(eye, bounds[region], -0.08)
            or any(_inside(eye, b, 0.03) for name, b in bounds.items() if name != region)
        ):
            loss += 15
        if _blocked(eye, eye, boxes):
            loss += 20
        else:
            margin = _min_box_margin(eye, boxes)
            if margin < 0.08:
                loss += 6 * (0.08 - margin) / 0.08
        if not _clear_view(eye, target, boxes):
            loss += 5
        ray = [b - a for a, b in zip(eye, target)]
        distance = max(0.01, math.hypot(*ray))
        if profile_direction:
            dx, dz = profile_direction
            alignment = abs(dx * ray[0] + dz * ray[2]) / max(0.01, math.hypot(ray[0], ray[2]))
            loss += 3 * max(0, alignment - 0.24)
        for base, dx, dz in carried:
            vx, vz = eye[0] - base[0], eye[2] - base[2]
            cosine = (dx * vx + dz * vz) / max(0.001, math.hypot(dx, dz) * math.hypot(vx, vz))
            loss += 3 * max(0, 0.15 - cosine)
        if len(bodies) > 1 and distance > 1.0:
            for base, size in bodies:
                head = [base[0], base[1] + 0.88 * size[1], base[2]]
                head_distance = math.dist(eye, head)
                loss += 10 * max(0, 1.15 - head_distance)
                worst_foreground = max(worst_foreground, 9 * max(0, 0.95 - head_distance))
        for base, size in bodies:
            for frac in (0.82, 0.55):
                joint = [base[0], base[1] + frac * size[1], base[2]]
                vec = [b - a for a, b in zip(eye, joint)]
                along = sum(v * r for v, r in zip(vec, ray)) / distance
                if not -0.12 < along < distance - 0.14:
                    continue
                across = math.sqrt(max(0, sum(v * v for v in vec) - along * along))
                radius = max(size[0], size[2]) * 0.54
                # The front actor's head or torso can fill the lens even with a clear architectural ray.
                if across < radius + max(0, along) * 0.32:
                    loss += 4 * max(0, 1.20 - math.hypot(*vec)) + 2 * max(0, 1 - across / radius)
    return worst_foreground + loss / len(observations) + 0.005 * abs(degrees) + 1.5 * abs(math.log(scale))


def _fit_terminal_group(shot, tracks, actors, props, bounds, boxes):
    """Fit a scripted medium-wide or two-shot to the actual final heads, shoulders and handled prop."""
    description = shot.get("description", "").lower()
    if not any(word in description for word in ("medium-wide", "two-shot", "two shot", "双人", "中全景")):
        return
    participants = [e for e in actors if e["id"] in tracks]
    if len(participants) < 2:
        return
    last = shot["camera"][-1]
    eye = last["position"]
    points = []
    for e in participants:
        base, size = tracks[e["id"]][-1]["position"], e["size"]
        points.extend([base[0], base[1] + h * size[1], base[2]] for h in (0.45, 1.04))
        for side in (-1, 1):
            points.append([base[0] + side * 0.5 * size[0], base[1] + 0.76 * size[1], base[2]])
    for p in props:
        keys = tracks.get(p["id"], [])
        if len(keys) > 1 and max(p["size"]) < 0.65:
            points.append(keys[-1]["position"])
    center = [sum(p[i] for p in points) / len(points) for i in range(3)]

    def fit(seat):
        vectors = [[v - u for u, v in zip(seat, p)] for p in points]
        average = [sum(v[i] / max(0.001, math.hypot(*v)) for v in vectors) for i in range(3)]
        forward = [v / max(0.001, math.hypot(*average)) for v in average]
        right = [forward[2], 0, -forward[0]]
        right = [v / max(0.001, math.hypot(*right)) for v in right]
        up = [-right[2] * forward[1], right[2] * forward[0] - right[0] * forward[2], right[0] * forward[1]]

        def dot(a, b):
            return sum(x * y for x, y in zip(a, b))

        depths = [dot(v, forward) for v in vectors]
        if min(depths) <= 0.08:
            return None
        slope = max(max(abs(dot(v, up)), 0.5625 * abs(dot(v, right))) / d for v, d in zip(vectors, depths))
        distance = math.dist(seat, center)
        return [v + distance * d for v, d in zip(seat, forward)], math.degrees(2 * math.atan(1.12 * slope))

    fixed = all(math.dist(k["position"], eye) < 0.03 for k in shot["camera"])
    heads = [
        [
            tracks[e["id"]][-1]["position"][0],
            tracks[e["id"]][-1]["position"][1] + e["size"][1] * 0.88,
            tracks[e["id"]][-1]["position"][2],
        ]
        for e in participants
    ]
    result = fit(eye)
    if fixed and (result is None or result[1] > 78 or min(math.dist(eye, h) for h in heads) < 0.85):
        candidates = []
        room = bounds.get(shot["scene_id"])
        for degrees in range(0, 360, 20):
            angle = math.radians(degrees)
            for radius in (1.3, 1.8, 2.3, 2.8):
                seat = [center[0] + radius * math.sin(angle), eye[1], center[2] + radius * math.cos(angle)]
                if room and not _inside(seat, room, -0.12):
                    continue
                projection = fit(seat)
                if not projection or projection[1] > 78 or min(math.dist(seat, h) for h in heads) < 0.85:
                    continue
                if any(not _clear_view(seat, h, boxes) for h in heads):
                    continue
                missed = sum(not _clear_view(seat, k["target"], boxes) for k in shot["camera"])
                cost = (
                    10 * missed / len(shot["camera"])
                    + math.dist(seat, eye)
                    + 0.016 * abs(48 - projection[1])
                )
                candidates.append((cost, seat, projection))
        if candidates:
            _, eye, result = min(candidates, key=lambda item: item[0])
            for key in shot["camera"]:
                key["position"] = list(eye)
    if result:
        last["target"], field = result
        last["fov"] = max(last["fov"], min(86.0, field))


def clear_shots(shots, staging, *, continued=False):
    moving_prop_ids = {
        t["entity_id"]
        for shot in shots
        for t in shot.get("tracks", ())
        if len({tuple(round(v, 3) for v in k["position"]) for k in t.get("keys", ()) if "position" in k}) > 1
    }
    boxes = _blocking_boxes(
        [e for e in staging["entities"] if not (e["kind"] == "prop" and e["id"] in moving_prop_ids)],
        include_structural_props=True,
    )
    bounds = {}
    for scene in staging["scenes"]:
        floor = _floor(staging, scene["id"]) if scene.get("enclosure") else None
        if floor:
            bounds[scene["id"]] = floor[2]
    props = [e for e in staging["entities"] if e["kind"] == "prop"]
    actors = [e for e in staging["entities"] if e["kind"] == "person"]
    poses = {e["id"]: (e["scene_id"], e["position"]) for e in actors}
    for index, shot in enumerate(shots):
        region = shot["scene_id"]
        authored = shot["camera"]
        tracks = {t["entity_id"]: t["keys"] for t in shot["tracks"]}
        samples = [authored[0]]
        for previous in range(len(authored) - 1):
            a, b = authored[previous : previous + 2]
            samples.extend(_interpolate(a, b, f) for f in range(a["frame"] + 12, b["frame"], 12))
            samples.append(b)
        static = all(math.dist(authored[0]["position"], k["position"]) < 0.02 for k in authored)
        center = [sum(k["target"][i] for k in samples) / len(samples) for i in range(3)]
        observations = []
        for key in samples:
            bodies = []
            for e in actors:
                name = e["id"]
                if name in tracks:
                    place = _sample(tracks[name], key["frame"])[0]
                elif poses[name][0] == region or any(
                    _inside(poses[name][1], b, 0.1) for b in bounds.values()
                ):
                    place = poses[name][1]
                else:
                    continue
                bodies.append((place, e["size"]))
            carried = []
            for prop in props:
                keys = tracks.get(prop["id"], [])
                if len(keys) < 2 or max(prop["size"]) > 0.65:
                    continue
                xyz = _sample(keys, key["frame"])[0]
                for base, size in bodies:
                    dx, dz = xyz[0] - base[0], xyz[2] - base[2]
                    if 0.075 < math.hypot(dx, dz) < 0.65 and 0.3 < (xyz[1] - base[1]) / size[1] < 1.15:
                        carried.append((base, dx, dz))
            observations.append((key, bodies, carried))

        description = shot.get("description", "").lower()
        profile = None
        if any(
            term in description for term in ("lateral", "side-on", "in profile", "侧面跟拍", "横向跟拍")
        ):
            paths = [tracks[e["id"]] for e in actors if e["id"] in tracks]
            if paths:
                path = max(paths, key=lambda keys: math.dist(keys[0]["position"], keys[-1]["position"]))
                a, b = path[0]["position"], path[-1]["position"]
                dx, dz = b[0] - a[0], b[2] - a[2]
                length = math.hypot(dx, dz)
                if length > 0.5:
                    profile = dx / length, dz / length
        score = partial(_score, observations, region, bounds, boxes, center if static else None, profile)
        if (
            not (index == 0 and continued)
            and not vehicle_camera.cue(shot, staging["entities"])
        ):
            if score(0, 1) > 0.35:
                turns = (0, 20, -20, 40, -40, 68, -68, 95, -95, 140, -140, 180)
                deg, scale = min(
                    ((d, s) for d in turns for s in (1, 0.8, 0.62, 1.2)), key=lambda choice: score(*choice)
                )
                if deg or scale != 1:
                    for key in authored:
                        key["position"] = _eye(key, center if static else key["target"], deg, scale)
            if boxes and any(_min_box_margin(k["position"], boxes) < 0.08 for k in authored):
                # Radial push-out when orbiting around target still leaves eye inside/grazing a wall/pillar.
                room = bounds.get(region)
                for key in authored:
                    if _min_box_margin(key["position"], boxes) >= 0.08:
                        continue
                    ex, ey, ez = key["position"]
                    best_pt = None
                    best_cost = float("inf")
                    for dist in (0.12, 0.22, 0.36, 0.55):
                        for dx, dy, dz in (
                            (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1),
                            (0.707, 0, 0.707), (-0.707, 0, 0.707), (0.707, 0, -0.707), (-0.707, 0, -0.707),
                            (0, 1, 0),
                        ):
                            cand = [ex + dx * dist, ey + dy * dist, ez + dz * dist]
                            if room and not _inside(cand, room, -0.08):
                                continue
                            if _min_box_margin(cand, boxes) < 0.08 or not _clear_view(cand, key["target"], boxes):
                                continue
                            if dist < best_cost:
                                best_cost = dist
                                best_pt = cand
                    if best_pt is not None:
                        key["position"] = best_pt
        close = any(word in description for word in ("close-up", "closeup", "macro", "insert", "特写", "近景"))
        tabletop = bool(re.search(r"hand|table|bench|workbench|desk|counter|surface|手|桌|台", description))
        if close and not (index == 0 and continued):
            if index > 0 and tabletop:
                active_props = [
                    p for p in props if tracks.get(p["id"]) and max(p["size"]) <= 0.65
                ]

                def _is_moving(p):
                    ks = tracks[p["id"]]
                    return len(ks) > 1 and any(
                        math.dist(k["position"], ks[0]["position"]) > 0.01
                        or abs(k.get("yaw", 0.0) - ks[0].get("yaw", 0.0)) > 0.05
                        for k in ks[1:]
                    )

                supports = [
                    e
                    for e in staging["entities"]
                    if e.get("scene_id") == region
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

                def _on_support(pos):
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

                def _at_chest_height(pos):
                    return any(
                        0.45 * size[1] <= pos[1] - base[1] <= 0.88 * size[1]
                        and math.hypot(pos[0] - base[0], pos[2] - base[2]) < 0.45
                        for base, size in observations[0][1]
                    )

                def _prop_rank(p, frame):
                    pos = _sample(tracks[p["id"]], frame)[0]
                    on_sup = _on_support(pos)
                    moving = _is_moving(p)
                    chest = _at_chest_height(pos)
                    sup_dist = (
                        min(math.hypot(pos[0] - sup["position"][0], pos[2] - sup["position"][2]) for sup in supports)
                        if supports
                        else 0.0
                    )
                    return (
                        1 if (moving and on_sup) else 0,
                        1 if on_sup else 0,
                        1 if (moving and not chest) else 0,
                        1 if moving else 0,
                        0 if chest else 1,
                        -sup_dist,
                        max(p["size"]),
                    )

                candidate_props = active_props
                if candidate_props and observations:
                    for key in authored:
                        torso_aimed = any(
                            0.45 * size[1] <= key["target"][1] - base[1] <= 0.88 * size[1]
                            and math.hypot(key["target"][0] - base[0], key["target"][2] - base[2]) < 0.35
                            for base, size in observations[0][1]
                        )
                        if torso_aimed:
                            best_p = max(
                                candidate_props,
                                key=lambda p: _prop_rank(p, key["frame"]),
                            )
                            p_pos = _sample(tracks[best_p["id"]], key["frame"])[0]
                            new_target = [p_pos[0], p_pos[1] + 0.5 * best_p["size"][1], p_pos[2]]
                            if _clear_view(key["position"], new_target, boxes):
                                key["target"] = new_target
            for key in authored:
                for prop in props:
                    keys = tracks.get(prop["id"], [])
                    if not keys or max(prop["size"]) > 0.65:
                        continue
                    pos = _sample(keys, key["frame"])[0]
                    pos = [pos[0], pos[1] + 0.5 * prop["size"][1], pos[2]]
                    if math.dist(pos, key["target"]) <= max(prop["size"]) * 0.55:
                        dist = max(0.05, math.dist(pos, key["position"]))
                        width = max(prop["size"][0], prop["size"][2])
                        min_fov = 17
                        if tabletop or any(e["id"] in tracks for e in actors):
                            width = max(width, 0.38)
                            min_fov = 28
                        # Keep the featured prop readable in an insert while leaving room for the hands.
                        lens = math.degrees(2 * math.atan(width / (0.19 * 2 * (16 / 9) * dist)))
                        key["fov"] = max(min_fov, min(key["fov"], lens))
            if index > 0:
                room = bounds.get(region)
                cast_ids = set(shot.get("identity_ids", ()))
                framed_actors = [e for e in actors if e["id"] in tracks or e["id"] in cast_ids]
                tracked_props = [p for p in props if p["id"] in tracks and max(p["size"]) <= 0.65]
                for key in authored:
                    actor_boxes = []
                    for e in framed_actors:
                        if e["id"] in tracks:
                            base = _sample(tracks[e["id"]], key["frame"])[0]
                        elif poses[e["id"]][0] == region:
                            base = poses[e["id"]][1]
                        else:
                            continue
                        sz = e["size"]
                        ht = _screen_xy([base[0], base[1] + sz[1] * 1.02, base[2]], key)
                        hm = _screen_xy([base[0], base[1] + sz[1] * 0.90, base[2]], key)
                        ch = _screen_xy([base[0], base[1] + sz[1] * 0.72, base[2]], key)
                        if not (ht and hm and ch and ht[2] > 0.25):
                            continue
                        if not (5.0 <= ch[0] <= 95.0 and 5.0 <= hm[0] <= 95.0):
                            continue
                        if not (12.0 <= ch[1] <= 90.0 and hm[1] >= -12.0):
                            continue
                        if tabletop and ch[1] < 25.0 and hm[1] < -5.0:
                            continue
                        if -25.0 <= ht[1] < 6.0:
                            actor_boxes.append((base, sz))
                    if not actor_boxes:
                        continue
                    prop_pts = []
                    for p in tracked_props:
                        pp = _sample(tracks[p["id"]], key["frame"])[0]
                        ps = _screen_xy([pp[0], pp[1] + 0.5 * p["size"][1], pp[2]], key)
                        if ps and 0.0 <= ps[0] <= 100.0 and 0.0 <= ps[1] <= 98.0:
                            prop_pts.append([pp[0], pp[1], pp[2]])
                            prop_pts.append([pp[0], pp[1] + p["size"][1], pp[2]])
                    eye0 = key["position"]
                    tgt0 = key["target"]
                    fov0 = float(key.get("fov", 45.0))
                    fx, fy, fz = (tgt0[i] - eye0[i] for i in range(3))
                    flen = math.hypot(fx, fy, fz)
                    if flen <= 1e-6:
                        continue
                    fwd = (fx / flen, fy / flen, fz / flen)
                    best_adj = None
                    best_cost = float("inf")
                    max_fov = min(56.0, max(fov0 + 12.0, 52.0))
                    for back in (0.0, 0.15, 0.30, 0.45, 0.60):
                        cand_eye = [eye0[i] - fwd[i] * back for i in range(3)]
                        if room and not _inside(cand_eye, room, -0.08):
                            continue
                        if boxes and _min_box_margin(cand_eye, boxes) < 0.08:
                            continue
                        for lift in (0.0, 0.05, 0.10, 0.16, 0.22):
                            cand_tgt = [tgt0[0], tgt0[1] + lift, tgt0[2]]
                            if not _clear_view(cand_eye, cand_tgt, boxes):
                                continue
                            for df in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0):
                                cand_fov = fov0 + df
                                if cand_fov > max_fov:
                                    continue
                                cand_key = {**key, "position": cand_eye, "target": cand_tgt, "fov": cand_fov}
                                heads_ok = all(
                                    (s := _screen_xy([b[0], b[1] + sz[1] * 1.02, b[2]], cand_key)) is not None
                                    and s[1] >= 6.0
                                    for b, sz in actor_boxes
                                )
                                if not heads_ok:
                                    continue
                                props_ok = all(
                                    (ps := _screen_xy(pt, cand_key)) is not None and 4.0 <= ps[1] <= 94.0
                                    for pt in prop_pts
                                )
                                if not props_ok:
                                    continue
                                cost = back * 3.0 + df * 0.15 + lift * 2.0
                                if cost < best_cost:
                                    best_cost = cost
                                    best_adj = (cand_eye, cand_tgt, cand_fov)
                    if best_adj is not None:
                        key["position"], key["target"], key["fov"] = best_adj
        if not (index == 0 and continued):
            _fit_terminal_group(shot, tracks, actors, props, bounds, boxes)
        for e in actors:
            if e["id"] in tracks:
                poses[e["id"]] = region, tracks[e["id"]][-1]["position"]
    return shots
