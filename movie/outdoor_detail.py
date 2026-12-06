"""Extend measured outdoor ground with editable relief anchored to its own floor."""

import bisect
import math
import re
from functools import partial


def _text(refs, sid, description):
    views = [
        ref.get("view", "")
        for ref in refs
        if ref.get("kind", "scene") == "scene" and (ref.get("target_id") or ref.get("id")) == sid
    ]
    return " ".join([description, *views]).replace("_", " ").lower()


def _local(point, floor, owner):
    dx, dz = point[0] - owner["position"][0], point[2] - owner["position"][2]
    c, s = math.cos(owner["yaw"]), math.sin(owner["yaw"])
    x, z = c * dx - s * dz - floor["position"][0], s * dx + c * dz - floor["position"][2]
    c, s = math.cos(floor["rotation"][1]), math.sin(floor["rotation"][1])
    return c * x - s * z, s * x + c * z


def _road_samples(shell, floor, vehicles, shots):
    if not vehicles:
        return [], 1.5
    paths = {e["id"]: [] for e in vehicles}
    for shot in shots:
        if shot.get("scene_id") == shell["scene_id"]:
            for track in shot.get("tracks", ()):
                if track["entity_id"] in paths:
                    paths[track["entity_id"]].extend(
                        _local(k["position"], floor, shell) for k in track["keys"]
                    )

    def travel(vehicle):
        points = paths[vehicle["id"]]
        return sum(math.dist(points[i - 1], points[i]) for i in range(1, len(points)))

    vehicle = max(vehicles, key=travel)
    positions = paths[vehicle["id"]]
    if len(vehicles) == 1 and not positions:
        positions = [_local(vehicle["position"], floor, shell)]
    return positions, min(vehicle["size"][0], vehicle["size"][2])


def _stations(width, length, samples, flags, vehicle_width, bent):
    # Only interpolate across the observed driving path. A shallow inferred bend
    # is confined to its unobserved distant end and stays within the same lane.
    samples = sorted(samples) or [(0, 0)]
    u_values = [p[0] for p in samples]

    def center(u):
        k = bisect.bisect_right(u_values, u)
        if not k:
            return samples[0][1]
        if k == len(samples):
            distal = max(0, u - max(samples[-1][0] + 2, 0.28 * length))
            curve = min(1, distal / max(2, 0.21 * length)) ** 2 if bent else 0
            return samples[-1][1] + 0.36 * vehicle_width * curve
        a, b = samples[k - 1 : k + 1]
        return a[1] + (b[1] - a[1]) * (u - a[0]) / (b[0] - a[0])

    pavement = max(3.1, 2.7 * vehicle_width)
    if flags:
        distances = sorted(abs(v - center(u)) for u, v, _ in flags)
        gap = distances[len(distances) // 2]
        if 0.65 * pavement < 2 * gap < 1.55 * pavement:
            pavement = 2 * gap - 0.20
    pavement = min(width * 0.65, pavement)
    n = max(4, min(24, math.ceil(length / 5.5)))
    step = (length - 0.15) / n
    edges = [-length / 2 + 0.075 + step * j for j in range(n + 1)]
    return [
        (edges[i], center(edges[i]), edges[i + 1], center(edges[i + 1]), pavement) for i in range(n)
    ]


def _decorate(shell, floor, neighbors, shots, text):
    by_id = {p["id"]: p for p in shell["parts"]}
    # Keep authored roads, curbs and terrain under direct artist control.
    if any(
        re.search(r"road.surface|roadbed|track.surface|carriageway|路面", k)
        and not k.startswith("terrain_")
        for k in by_id
    ):
        return shell
    vehicles = [
        e
        for e in neighbors
        if e["kind"] == "prop"
        and re.search(
            r"\b(car|truck|vehicle|buggy|van|kart|motorcycle)s?\b|赛车|汽车|车辆",
            (e["id"] + " " + e["label"] + " " + str(e.get("structure_type") or "")).replace("_", " ").lower(),
        )
    ]
    flags = [
        e
        for e in neighbors
        if re.search(r"flag|pennant|标旗|路旗", (e["id"] + " " + e["label"] + " " + str(e.get("structure_type") or "")).lower())
    ]
    samples, vehicle_width = _road_samples(shell, floor, vehicles, shots)
    dx, _, dz = floor["size"]
    along_x = dx > dz
    if len(samples) >= 2:
        changes = [max(p[i] for p in samples) - min(p[i] for p in samples) for i in (0, 1)]
        if max(changes) > 2 * vehicle_width:
            along_x = changes[0] > changes[1]
    length, width = (dx, dz) if along_x else (dz, dx)
    if length < 10 or width < 4:
        return shell

    def uv(x, z):
        return (x, z) if along_x else (z, x)

    def xz(u, v):
        return (u, v) if along_x else (v, u)

    marks = [(*uv(*_local(e["position"], floor, shell)), e["size"][1]) for e in flags]
    lines = _stations(
        width,
        length,
        [uv(*p) for p in samples],
        marks,
        vehicle_width,
        re.search(r"bend|curve|弯道|转弯", text),
    )
    # A later shot may see additional evidence. Retain the persistent centerline
    # and shoulder locations, including any user-edited translations and yaw.
    existing = sorted(
        (
            p
            for p in by_id.values()
            if p["id"].startswith("terrain_road_") and p["parent_id"] == floor["id"]
        ),
        key=lambda p: p["id"],
    )
    if existing:
        spans = [
            (p["position"][0], p["position"][2], p["rotation"][1], p["size"][2] - 0.14, p["size"][0])
            for p in existing
        ]
    else:
        spans = []
        for u, v, u2, v2, breadth in lines:
            if max(abs(v), abs(v2)) + breadth / 2 > width / 2:
                return shell
            x, z = xz(u, v)
            x2, z2 = xz(u2, v2)
            spans.append(
                (
                    (x + x2) / 2,
                    (z + z2) / 2,
                    math.atan2(x2 - x, z2 - z),
                    math.hypot(x2 - x, z2 - z),
                    breadth,
                )
            )
    if not spans:
        return shell
    additions = []
    top = floor["size"][1] / 2

    def add(key, shape, x, y, z, size, rotation=(0, 0, 0)):
        if key in by_id:
            return
        part = {
            "id": key,
            "parent_id": floor["id"],
            "shape": shape,
            "position": [round(i, 4) for i in (x, top + y, z)],
            "rotation": [round(i, 5) for i in rotation],
            "size": [round(i, 4) for i in size],
        }
        additions.append(part)
        by_id[key] = part

    ruts = re.search(r"\bruts?\b|wheel tracks?|tire tracks?|tyre tracks?|车辙|轮迹", text)
    rocky = re.search(r"\brock(?:s|y)?\b|\bboulders?\b|岩石|石块|碎石堆|石坡", text)
    grass = re.search(r"\bgrass(?:y|es)?\b|草丛|草地|草坡|枯草", text)
    slopes = re.search(r"foothill|hills?|hilly|slope|rocky (?:outer )?bank|山坡|丘陵|山脚|路堤", text)
    flagged = re.search(r"\bflags\b|\bpennants\b|多面.{0,2}旗|一排.{0,3}旗|沿途.{0,4}旗", text)
    # An existing single marker stays singular unless multiple markers were observed.
    flag_points = [_local(e["position"], floor, shell) for e in flags]
    first_x, first_z, first_yaw, _, _ = spans[len(spans) // 2]
    signed = [
        (x - first_x) * math.cos(first_yaw) - (z - first_z) * math.sin(first_yaw)
        for x, z in flag_points
    ]
    outside = 1 if not signed or sum(signed) >= 0 else -1

    def place_local(origin, key, shape, lateral, forward, y, size, rotation=(0, 0, 0)):
        x, z, yaw, cs, sn = origin
        px, pz = x + cs * lateral + sn * forward, z - sn * lateral + cs * forward
        add(key, shape, px, y, pz, size, (rotation[0], yaw + rotation[1], rotation[2]))

    for j, (x, z, yaw, span, breadth) in enumerate(spans):
        cs, sn = math.cos(yaw), math.sin(yaw)
        place = partial(place_local, (x, z, yaw, cs, sn))
        tag = f"{j:02d}"
        place("terrain_road_" + tag, "box", 0, 0, 0.005, (breadth, 0.010, span + 0.14))
        for sign in (-1, 1):
            side = "l" if sign < 0 else "r"
            place(
                f"terrain_verge_{tag}_{side}",
                "box",
                sign * (breadth / 2 + 0.24),
                0,
                0.003,
                (0.52, 0.008, span + 0.18),
            )
            if ruts:
                place(
                    f"terrain_rut_{tag}_{side}",
                    "box",
                    sign * 0.405 * vehicle_width,
                    0,
                    0.011,
                    (max(0.12, 0.13 * vehicle_width), 0.004, span + 0.13),
                )
            if grass and j % 2 == (sign + 1) // 2:
                for k in range(3):
                    offset = 0.55 + 0.19 * k + 0.15 * math.sin(3 * j + k)
                    height = 0.21 + 0.08 * math.cos(j + k)
                    place(
                        f"terrain_grass_{tag}_{side}_{k}",
                        "cone",
                        sign * (breadth / 2 + offset),
                        span * (0.22 * math.sin(2 * j) + k * 0.055),
                        height / 2,
                        (0.16, height, 0.13),
                        (0.13 * math.sin(j + k), 0, sign * (k - 1) * 0.25),
                    )
        if rocky and j % 3 == 1:
            for k in range(3):
                a = 0.44 + 0.24 * math.sin(1.7 * j + k)
                place(
                    f"terrain_stone_{tag}_{k}",
                    "sphere",
                    outside * (0.5 * breadth + 1.5 + a + 0.30 * k),
                    span * (0.18 * k - 0.2),
                    0.23 * a,
                    (1.8 * a, 0.95 * a, 1.4 * a),
                    (0.09 * k, 0.6 * k, 0.11 * k),
                )
        if slopes and j % 4 == 1 and width > breadth + 5:
            # Low, broken banks are wholly outside the road and camera passing lane.
            side = outside if j % 8 == 1 else -outside
            w = min(0.35 * width, 8.5)
            h = min(0.14 * width, 1.8 + 0.9 * math.sin(j) ** 2)
            edge = max(breadth / 2 + 2.6, width / 2 - w * 0.55)
            place(
                f"terrain_bank_{tag}",
                "dome",
                side * edge,
                0,
                h / 2 - 0.06,
                (w, h, min(2.7 * span, 17)),
                (0, 0.07 * math.sin(j), 0),
            )
        if flagged and flags and j % 3 == 1:
            cross = outside * (breadth / 2 + 0.34)
            px, pz = x + cs * cross, z - sn * cross
            if all(math.hypot(px - fx, pz - fz) > 3 for fx, fz in flag_points):
                h = max(0.35, min(1.4, flags[0]["size"][1]))
                place(f"terrain_flag_{tag}_mast", "cylinder", cross, 0, h * 0.5, (0.035, h, 0.035))
                place(
                    f"terrain_flag_{tag}_cloth",
                    "cone",
                    cross + 0.13,
                    0,
                    h * 0.84,
                    (0.23, 0.27, 0.045),
                    (0, 0, -math.pi / 2),
                )
    return {**shell, "parts": [*shell["parts"], *additions]} if additions else shell


def refine_outdoor(world, references=(), shots=(), *, granularity=None):
    scenes = {s["id"]: s for s in world.get("scenes", ()) if not s.get("enclosure")}
    result = []
    changed = False
    for e in world["entities"]:
        sid = e.get("scene_id")
        if sid in scenes and e.get("kind") == "architecture":
            stype = str(e.get("structure_type") or "").strip().casefold()
            if stype in ("terrain", "courtyard_terrain", "canal_bank", "hillside", "road_terrain"):
                from .structure_geometry import normalize_granularity, _build_terrain
                gran = normalize_granularity(granularity if granularity is not None else e.get("granularity") or world.get("granularity"), default="medium")
                new_parts = _build_terrain(e, stype, gran, shots=shots)
                if new_parts != e["parts"]:
                    e = {**e, "parts": new_parts}
                    changed = True
                result.append(e)
                continue
            text = _text(references, sid, scenes[sid].get("description", ""))
            floor = next(
                (
                    p
                    for p in e["parts"]
                    if p["id"] == "floor"
                    and p["shape"] == "box"
                    and not p["parent_id"]
                    and abs(p["rotation"][0]) + abs(p["rotation"][2]) < 0.001
                ),
                None,
            )
            if (
                floor
                and not any(p["id"].startswith(("ceiling", "wall_")) for p in e["parts"])
                and re.search(r"gravel|unpaved|dirt road|dirt track|off.road|砂石|碎石|土路", text)
                and re.search(r"course|track|road|rut|lane|赛道|土路|路面|车辙|山路|车道", text)
            ):
                updated = _decorate(
                    e, floor, [n for n in world["entities"] if n.get("scene_id") == sid], shots, text
                )
                changed |= updated is not e
                e = updated
        result.append(e)
    return {**world, "entities": result} if changed else world
