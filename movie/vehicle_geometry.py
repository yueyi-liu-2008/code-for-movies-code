"""Parametric coachwork fitted to the vehicle and its measured wheel centers, in local meters."""

import math
import re


AXES = {"z+": 0, "x+": math.pi / 2, "z-": math.pi, "x-": -math.pi / 2}


def _part(name, shape, position, size, parent=None, rotation=(0, 0, 0)):
    return {
        "id": name,
        "parent_id": parent,
        "shape": shape,
        "position": [round(x, 6) for x in position],
        "size": [round(x, 6) for x in size],
        "rotation": [round(x, 8) for x in rotation],
    }


def _turn(v, yaw):
    x, y, z = v
    c, s = math.cos(yaw), math.sin(yaw)
    return [c * x + s * z, y, -s * x + c * z]


def _point(p, parts):
    center = p["position"][:]
    parent = p["parent_id"]
    heading = p["rotation"][1]
    while parent in parts:
        anchor = parts[parent]
        angle = anchor["rotation"][1]
        center = [v + a for v, a in zip(_turn(center, angle), anchor["position"])]
        heading += angle
        parent = anchor["parent_id"]
    return center, heading


def _local(p, base, parts):
    pos, _ = _point(p, parts)
    center, yaw = _point(base, parts)
    return _turn([v - a for v, a in zip(pos, center)], -yaw)


def _heading(body, parts):
    # A front lamp and a rear wing disambiguate forward. Only the long axis is assumed otherwise.
    x, _, z = body["size"]
    axis = 0 if x > z else 2
    votes = []
    for p in parts.values():
        name = p["id"].casefold()
        if re.search("headl|head_l|grille|front_wheel|front_tire|前灯|前轮|车头", name):
            sign = 1
        elif re.search("taill|tail_l|rear_wing|rear_wheel|rear_tire|尾灯|后轮|尾翼", name):
            sign = -1
        else:
            continue
        votes.append(sign * _local(p, body, parts)[axis])
    return ("x" if axis == 0 else "z") + ("-" if sum(votes) < 0 else "+")


def _dimensions(p, axis):
    x, y, z = p["size"]
    return (x, y, z) if axis[0] == "z" else (z, y, x)


def _loft(axis, rows):
    return {"axis": axis, "loft": [[round(x, 5) for x in row] for row in rows]}


def _profile_at(z, stations, index):
    for a, b in zip(stations, stations[1:]):
        if z <= b[0]:
            t = max(0, min(1, (z - a[0]) / (b[0] - a[0])))
            return (1 - t) * a[index] + t * b[index]
    return stations[-1][index]


def _shell(axis, body, wheels, parts):
    width, height, length = _dimensions(body, axis)
    yaw = AXES[axis]
    # (station, deck height, half width). Wheel clearance forms actual cutouts in the coachwork.
    stations = [
        (-0.5, 0.20, 0.415),
        (-0.465, 0.32, 0.482),
        (-0.37, 0.43, 0.497),
        (-0.17, 0.48, 0.50),
        (0.05, 0.49, 0.50),
        (0.26, 0.46, 0.50),
        (0.41, 0.40, 0.490),
        (0.475, 0.29, 0.470),
        (0.50, 0.20, 0.438),
    ]
    end_panels = {}
    for part in parts.values():
        if not re.search(r"head.?light|tail.?light|(?:^|_)lamp(?:_|$)|grill|前灯|尾灯|格栅", part["id"], re.I):
            continue
        x, y, z = _turn(_local(part, body, parts), -yaw)
        if abs(z) < 0.38 * length:
            continue
        end = 1 if z > 0 else -1
        panel_height = sorted(part["size"])[1] if part["shape"] == "cylinder" else part["size"][1]
        required_height = (y + panel_height * 0.55) / height
        required_width = (abs(x) + max(part["size"][0], part["size"][2]) * 0.51) / width
        prev = end_panels.get(end, (-0.5, 0))
        end_panels[end] = (max(prev[0], required_height), max(prev[1], required_width))
    arches = {}
    for p in wheels:
        _, cy, cz = _turn(_local(p, body, parts), -yaw)
        radius = sorted(p["size"])[1] / 2 * 1.085
        key = round(cz / length, 3)
        arches[key] = (cz / length, cy / height, radius / length, radius / height)
    coords = {s[0] for s in stations}
    for zc, _, rz, _ in arches.values():
        coords.update(
            round(zc + rz * t, 5)
            for t in (-1, -0.96, -0.84, -0.67, -0.43, -0.2, 0, 0.2, 0.43, 0.67, 0.84, 0.96, 1)
            if -0.5 < zc + rz * t < 0.5
        )
    rows = []
    for z in sorted(coords):
        top = _profile_at(z, stations, 1)
        outer = _profile_at(z, stations, 2)
        face_height, face_width = end_panels.get(1 if z > 0 else -1, (-0.5, 0))
        face_weight = max(0, min(1, (abs(z) - 0.35) / 0.13))
        top += face_weight * max(0, min(0.50, face_height) - top)
        outer += face_weight * max(0, min(0.505, face_width * 1.03) - outer)
        crown = max(outer * 0.90, min(outer * 0.99, face_width * face_weight))
        bottom = -0.49
        for wheel_z, wheel_y, rz, ry in arches.values():
            span = (z - wheel_z) / rz
            if abs(span) <= 1.0:
                bottom = max(bottom, wheel_y + ry * math.sqrt(max(0, 1 - span * span)))
        bottom = min(bottom, top - 0.055)
        hip = min(top - 0.035, max(bottom + 0.020, top - 0.105))
        rows.append([z, bottom, hip, top, outer * 0.974, outer, crown])
    return _loft(axis, rows)


CABIN = [
    (-0.5, -0.5, -0.47, -0.43, 0.445, 0.45, 0.426),
    (-0.40, -0.5, -0.38, -0.15, 0.47, 0.47, 0.427),
    (-0.28, -0.5, -0.22, 0.34, 0.482, 0.468, 0.407),
    (-0.22, -0.5, -0.18, 0.46, 0.495, 0.474, 0.397),
    (-0.14, -0.5, -0.18, 0.50, 0.50, 0.475, 0.400),
    (0.13, -0.5, -0.18, 0.495, 0.50, 0.475, 0.399),
    (0.20, -0.5, -0.20, 0.44, 0.498, 0.474, 0.402),
    (0.34, -0.5, -0.32, 0.095, 0.487, 0.474, 0.430),
    (0.50, -0.5, -0.472, -0.44, 0.455, 0.459, 0.444),
]


def _add_at(parts, base, axis, name, shape, pos, size, *, yaw=0, pitch=0):
    """Add in the parent's fore/aft frame, keeping arbitrary original anchor hierarchy."""
    if name in parts:
        return
    turn = AXES[axis]
    # Ry(turn) Rx(pitch) with yaw=0 on the tilted transverse parts; compose in XYZ order.
    angles = _xyz_yx(turn + yaw, pitch)
    parts[name] = _part(name, shape, _turn(pos, turn), size, base["id"], angles)


def _xyz_yx(yaw, pitch):
    c, s = math.cos(yaw), math.sin(yaw)
    a, b = math.cos(pitch), math.sin(pitch)
    sy = s * a
    ry = math.asin(max(-1, min(1, sy)))
    if abs(sy) > 0.999999:
        return [math.atan2(c * b, a), ry, 0]
    return [math.atan2(b, c * a), ry, math.atan2(-s * b, c)]


def _beam(parts, base, axis, name, start, end, thick, depth):
    if name in parts:
        return
    start, end = _turn(start, AXES[axis]), _turn(end, AXES[axis])
    vec = [b - a for a, b in zip(start, end)]
    length = math.hypot(*vec)
    if length <= 0:
        return
    x, y, z = [v / length for v in vec]
    rot = (math.atan2(z, y), 0, -math.asin(max(-1, min(1, x))))
    parts[name] = _part(
        name, "box", [(a + b) / 2 for a, b in zip(start, end)], (thick, length, depth), base["id"], rot
    )


def _glazing(cabin, parts, axis):
    w, h, d = _dimensions(cabin, axis)
    if cabin["shape"] == "box":
        cabin["shape"] = _loft(axis, CABIN)
    _add_at(
        parts, cabin, axis, "coach_roof", "box", (0, 0.484 * h, -0.004 * d), (0.79 * w, 0.046 * h, 0.313 * d)
    )
    # Windshield and backlight occupy raked faces of the dark glasshouse, framed with paint.
    for sign, label in ((-1, "left"), (1, "right")):

        def pt(z, top_weight, delta=0):
            belt = _profile_at(z, CABIN, 2)
            top = _profile_at(z, CABIN, 3)
            width = (1 - top_weight) * _profile_at(z, CABIN, 5) + top_weight * _profile_at(z, CABIN, 6)
            return (sign * (width + 0.009) * w, (belt + (top - belt) * top_weight + delta) * h, z * d)

        for name, z1, z2, scale in (
            ("a", 0.48, 0.16, 0.037),
            ("b", 0.005, -0.025, 0.034),
            ("c", -0.47, -0.22, 0.060),
        ):
            _beam(
                parts,
                cabin,
                axis,
                "coach_pillar_" + label + "_" + name,
                pt(z1, 0),
                pt(z2, 1),
                scale * w,
                0.034 * d,
            )
        for i, (a, b) in enumerate(zip(CABIN, CABIN[1:])):
            _beam(
                parts,
                cabin,
                axis,
                f"coach_sill_{label}_{i}",
                pt(a[0], 0, -0.04),
                pt(b[0], 0, -0.04),
                0.024 * w,
                0.048 * h,
            )


def _named(parts, aliases):
    return next((p for p in parts.values() if p["id"].casefold() in aliases), None)


def _wheels(parts):
    return [
        p
        for p in parts.values()
        if re.search(r"wheel|tyre|tire|车轮|轮胎|前轮|后轮", p["id"], re.I)
        and not re.search(r"rim|hub|spoke|steering|well|arch|trim|spare|wheelbase", p["id"], re.I)
        and (
            p["shape"] in ("cylinder", "torus", "sphere", "box")
            or isinstance(p["shape"], dict)
            and "profile" in p["shape"]
        )
    ]


def vehicle_parts(size, variant="car"):
    """Editable provisional passenger car; x is width, z is length unless x is the long dimension."""
    x, h, z = size
    w, d = min(x, z), max(x, z)
    axis = "z+" if z >= x else "x+"
    turn = AXES[axis]
    body = _part("body", "box", (0, 0.395 * h, 0), (x, 0.43 * h, z))
    cabin_size = (0.82 * w, 0.37 * h, 0.47 * d)
    if axis == "x+":
        cabin_size = (cabin_size[2], cabin_size[1], cabin_size[0])
    cabin = _part("cabin", "box", _turn((0, 0.78 * h, -0.035 * d), turn), cabin_size)
    parts = [body, cabin]
    radius = min(0.243 * h, 0.092 * d)
    for side, label in ((-1, "left"), (1, "right")):
        for end, name in ((-1, "rear"), (1, "front")):
            pos = _turn((side * 0.445 * w, radius, end * 0.305 * d), turn)
            wheel_size = (
                (0.128 * w, 2 * radius, 2 * radius) if axis == "z+" else (2 * radius, 2 * radius, 0.128 * w)
            )
            parts.append(_part(label + "_" + name + "_wheel", "cylinder", pos, wheel_size))
    return parts


def _wheel(p, body, parts, axis, appearance, *, granularity="medium"):
    w, bh, bl = _dimensions(body, axis)
    x, cy, z = _turn(_local(p, body, parts), -AXES[axis])
    side = 1 if x >= 0 else -1
    width, diameter, _ = sorted(p["size"])
    had_axial_dimensions = p["size"][1] < min(p["size"][0], p["size"][2]) * 0.73
    if p.get("authored_axis") and not had_axial_dimensions:
        return
    if not p.get("authored_axis"):
        p["size"] = [diameter, width, diameter]
        p["shape"] = {
            "profile": [
                [-0.5, 0.342, 0.342, 0],
                [-0.47, 0.427, 0.427, 0],
                [-0.36, 0.485, 0.485, 0],
                [-0.24, 0.50, 0.50, 0],
                [0.24, 0.50, 0.50, 0],
                [0.36, 0.485, 0.485, 0],
                [0.47, 0.427, 0.427, 0],
                [0.5, 0.342, 0.342, 0],
            ]
        }
    # Set the axle toward the actual exterior even if the source used an unrotated Y-cylinder
    # and supplied width/height/depth of the mounted wheel. Rim parts then follow wheel edits.
    angle = _point(body, parts)[1] + AXES[axis]
    parent = parts.get(p["parent_id"])
    if parent:
        angle -= _point(parent, parts)[1]
    nx, _, nz = _turn([side, 0, 0], angle)
    ax, ay, az = p["rotation"]
    # Three.js cylinder axis in its parent's coordinates, including an existing steering/camber pose.
    axis_x = -math.cos(ay) * math.sin(az)
    axis_z = math.sin(ax) * math.cos(az) + math.cos(ax) * math.sin(ay) * math.sin(az)
    alignment = axis_x * nx + axis_z * nz
    exterior = 1
    if p.get("authored_axis") or had_axial_dimensions and abs(alignment) > 0.72:
        exterior = 1 if alignment > 0 else -1
    else:
        p["rotation"] = [math.atan2(nz, 0) if abs(nz) > 1e-6 else 0, 0, -math.asin(max(-1, min(1, nx)))]

    if granularity == "low":
        return

    def attached(suffix, shape, pos, dims, rot=(0, 0, 0)):
        name = p["id"] + "_" + suffix
        parts.setdefault(name, _part(name, shape, (pos[0], exterior * pos[1], pos[2]), dims, p["id"], rot))

    out = width * 0.505
    attached("rim_barrel", "cylinder", (0, out, 0), (0.69 * diameter, 0.025 * width, 0.69 * diameter))
    attached(
        "rim_lip",
        "torus",
        (0, out + 0.015 * width, 0),
        (0.69 * diameter, 0.69 * diameter, 0.043 * width),
        (math.pi / 2, 0, 0),
    )
    if granularity == "high" or (appearance and re.search(r"spoke|轮辐|辐条", appearance)):
        spokes = 10 if (appearance and re.search("multi.?spoke|多辐", appearance)) else 6
        for i in range(spokes):
            theta = i * 2 * math.pi / spokes
            attached(
                "spoke_" + str(i),
                "box",
                (0.192 * diameter * math.sin(theta), out + 0.077 * width, 0.192 * diameter * math.cos(theta)),
                (0.045 * diameter, 0.085 * width, 0.285 * diameter),
                (0, theta, 0),
            )
    attached(
        "hub", "cylinder", (0, out + 0.088 * width, 0), (0.215 * diameter, 0.145 * width, 0.215 * diameter)
    )
    # A strip following the upper semicircle models a flared lip while leaving a real open wheel well.
    r = diameter * 0.55
    segments = []
    for t in (-1, -0.97, -0.88, -0.73, -0.52, -0.29, 0, 0.29, 0.52, 0.73, 0.88, 0.97, 1):
        y = math.sqrt(max(0, 1 - t * t))
        segments.append([t / 2, (y - 0.55) / 1.16, (y - 0.516) / 1.16, (y - 0.470) / 1.16, 0.41, 0.50, 0.41])
    label = "coach_arch_" + p["id"]
    rim_width = w * (0.080 if (appearance and re.search("flare|widebody|宽体|宽轮拱", appearance)) else 0.038)
    _add_at(
        parts,
        body,
        axis,
        label,
        _loft("z+", segments),
        (side * (w / 2 - rim_width * 0.24), cy + 0.55 * r, z),
        (rim_width, r * 1.16, 2 * r),
    )


def _accessories(parts, body, cabin, axis, cabin_axis, appearance, *, granularity="medium"):
    w, h, d = _dimensions(body, axis)
    names = " ".join(parts).casefold()
    if (
        appearance
        and re.search(r"hood stripe|longitudinal.{0,16}stripe|cent[er]+.{0,10}stripe|引擎盖.{0,6}条纹", appearance)
        and "stripe" not in names
    ):
        _add_at(
            parts, body, axis, "hood_stripe", "box", (0, 0.47 * h, 0.311 * d), (0.16 * w, 0.020 * h, 0.31 * d)
        )
    for s, side in ((-1, "left"), (1, "right")):
        _add_at(
            parts,
            body,
            axis,
            "coach_rocker_" + side,
            "box",
            (s * 0.477 * w, -0.415 * h, 0),
            (0.065 * w, 0.12 * h, 0.398 * d),
        )
        _add_at(
            parts,
            body,
            axis,
            "coach_beltline_" + side,
            "box",
            (s * 0.498 * w, 0.248 * h, -0.002 * d),
            (0.012 * w, 0.03 * h, 0.82 * d),
        )
    # Preserve absent race-specific equipment on everyday road cars.
    if appearance and re.search(r"wing|spoiler|扰流|尾翼", appearance) and not _named(
        parts, ("rear_wing", "spoiler", "wing", "coach_rear_wing")
    ):
        for s, side in ((-1, "left"), (1, "right")):
            _add_at(
                parts,
                body,
                axis,
                "coach_wing_post_" + side,
                "box",
                (s * 0.30 * w, 0.75 * h, -0.414 * d),
                (0.04 * w, 0.59 * h, 0.06 * d),
            )
        _add_at(
            parts,
            body,
            axis,
            "coach_rear_wing",
            "box",
            (0, 1.07 * h, -0.405 * d),
            (0.94 * w, 0.12 * h, 0.084 * d),
        )
    if appearance and re.search(r"roof scoop|roof intake|车顶进气|顶置进气", appearance) and not _named(
        parts, ("roof_scoop", "roof_intake", "coach_roof_scoop", "scoop_top")
    ):
        cw, ch, cd = _dimensions(cabin, cabin_axis)
        _add_at(
            parts,
            cabin,
            cabin_axis,
            "coach_roof_scoop",
            "box",
            (0, 0.55 * ch, 0.025 * cd),
            (0.26 * cw, 0.18 * ch, 0.18 * cd),
        )
    for side, zfit in (("front", 0.486), ("rear", -0.48)):
        _add_at(
            parts,
            body,
            axis,
            "coach_" + side + "_bumper",
            "box",
            (0, -0.31 * h, zfit * d),
            (0.89 * w, 0.18 * h, 0.047 * d),
        )
    _add_at(
        parts,
        body,
        axis,
        "coach_front_intake",
        "box",
        (0, -0.28 * h, 0.511 * d),
        (0.39 * w, 0.16 * h, 0.015 * d),
    )
    if granularity == "high" or (appearance and re.search("wiper|雨刷|雨刮", appearance)):
        cw, ch, cd = _dimensions(cabin, cabin_axis)
        for s, side in ((-1, "left"), (1, "right")):
            _beam(
                parts,
                cabin,
                axis,
                "coach_wiper_" + side,
                (s * 0.24 * cw, -0.28 * ch, 0.439 * cd),
                ((s * 0.24 + 0.17) * cw, -0.20 * ch, 0.422 * cd),
                0.015 * cw,
                0.023 * ch,
            )
    if granularity == "high":
        for s, side in ((-1, "left"), (1, "right")):
            _add_at(
                parts,
                body,
                axis,
                "coach_mirror_" + side,
                "box",
                (s * 0.53 * w, 0.46 * h, 0.14 * d),
                (0.08 * w, 0.14 * h, 0.04 * d),
            )


def _details(parts, body, axis, appearance):
    w, bh, d = _dimensions(body, axis)
    for p in list(parts.values()):
        name = p["id"].casefold()
        if name.startswith("coach_") and name not in ("coach_rear_wing", "coach_roof_scoop"):
            continue
        ppos, phi = _point(p, parts)
        _, body_phi = _point(body, parts)
        forward = body_phi + AXES[axis] - phi
        face = min(
            AXES, key=lambda a: abs(math.atan2(math.sin(AXES[a] - forward), math.cos(AXES[a] - forward)))
        )
        pw, ph, pd = _dimensions(p, face)
        if name in ("rear_wing", "wing", "spoiler", "coach_rear_wing") and p["shape"] == "box":
            p["shape"] = _loft(
                face,
                [
                    [-0.5, -0.18, -0.04, 0.08, 0.47, 0.49, 0.48],
                    [-0.33, -0.38, -0.03, 0.31, 0.49, 0.5, 0.493],
                    [0.16, -0.46, 0.09, 0.43, 0.485, 0.5, 0.488],
                    [0.5, -0.05, 0.08, 0.22, 0.485, 0.497, 0.48],
                ],
            )
            for s, sl in ((-1, "left"), (1, "right")):
                _add_at(
                    parts,
                    p,
                    face,
                    "coach_wing_end_" + sl,
                    "box",
                    (s * 0.491 * pw, 0, 0),
                    (0.024 * pw, ph * 2.0, pd * 0.99),
                )
        elif name in ("roof_scoop", "roof_intake", "coach_roof_scoop") and p["shape"] == "box":
            p["shape"] = _loft(
                face,
                [
                    [-0.50, -0.48, -0.43, -0.34, 0.34, 0.36, 0.3],
                    [-0.22, -0.5, -0.07, 0.20, 0.44, 0.46, 0.39],
                    [0.27, -0.5, 0.23, 0.47, 0.49, 0.50, 0.43],
                    [0.50, -0.5, 0.22, 0.41, 0.46, 0.48, 0.41],
                ],
            )
            _add_at(
                parts,
                p,
                face,
                "coach_scoop_mouth",
                "box",
                (0, -0.04 * ph, 0.507 * pd),
                (0.70 * pw, 0.50 * ph, 0.032 * pd),
            )
        elif (
            "stripe" in name
            and "hood" in name
            and (p["shape"] == "box" or isinstance(p["shape"], dict) and "loft" in p["shape"])
        ):
            local = _turn(_local(p, body, parts), -AXES[axis])
            # Follow the sloping bonnet, using sampled top Y values of the body loft.
            if not isinstance(body["shape"], dict) or "loft" not in body["shape"]:
                continue
            band = []
            vertical = max(ph, bh * 0.28)
            skin = body["shape"]["loft"]
            stations = [(row[0] * d - local[2]) / pd for row in skin]
            for t in [-0.5, *(v for v in stations if -0.4998 < v < 0.4998), 0.5]:
                y = (_profile_at((local[2] + t * pd) / d, skin, 3) * bh - local[1] + 0.008 * bh) / vertical
                band.append([t, y - 0.008, y - 0.003, y, 0.499, 0.5, 0.495])
            p["size"][1] = vertical
            p["shape"] = _loft(face, band)


def _fascias(parts, body, axis, appearance, *, granularity="medium"):
    """Keep measured lamp spacing and project the visible lenses onto the actual exterior skin."""
    w, h, d = _dimensions(body, axis)
    measured = {"front": [], "rear": []}
    grille = None
    for key, part in list(parts.items()):
        if key.startswith("coach_"):
            continue
        x, y, z = _turn(_local(part, body, parts), -AXES[axis])
        if abs(z) < 0.32 * d:
            continue
        name = key.casefold()
        if "grill" in name or "格栅" in name:
            grille = part
            continue
        if not re.search(r"head.?light|tail.?light|head.?lamp|lamp(?:_|$)|前灯|尾灯|大灯", name):
            continue
        end = "front" if z > 0 else "rear"
        round_lens = (
            part["shape"] == "cylinder" or end == "front" and bool(appearance) and re.search(r"round|circular|圆灯", appearance)
        )
        width, height, _ = _dimensions(part, axis)
        if part["shape"] == "cylinder":
            width = height = sorted(part["size"])[1]
        count = (
            2
            if round_lens
            and width > 1.55 * height
            and appearance
            and re.search(r"pair|double|four|四灯", name + " " + appearance)
            else 1
        )
        for i in range(count):
            lens_width = min(width / count * 0.92, height) if round_lens else width
            measured[end].append(
                (x + (i - (count - 1) / 2) * width / count, y, lens_width, height, bool(round_lens))
            )
    front_cue = granularity == "high" or (bool(appearance) and re.search(r"head.?light|head.?lamp|round lamps?|lit lamps?|前灯|圆灯|大灯", appearance))
    rear_cue = granularity == "high" or (bool(appearance) and re.search(
        r"tail.?light|tail.?lamp|rear.{0,25}lamps?|tail panel.{0,30}lamps?|red lamps?|尾灯", appearance
    ))
    if front_cue and not measured["front"]:
        four = bool(appearance) and re.search(r"four.{0,16}lamps?|quad|四灯|四盏", appearance)
        circle = bool(appearance and re.search(r"round|circular|圆灯", appearance))
        for side in (-1, 1):
            for center in [0.285, 0.387] if four else [0.33]:
                measured["front"].append(
                    (side * center * w, 0.110 * h, 0.089 * w if circle else 0.184 * w, 0.242 * h, circle)
                )
    if rear_cue and not measured["rear"]:
        for side in (-1, 1):
            measured["rear"].append((side * 0.337 * w, 0.105 * h, 0.182 * w, 0.217 * h, False))

    for end, lenses in measured.items():
        if not lenses:
            continue
        # Leave the authored source anchors intact; the mounting bezel occupies the gap to the measured shell.
        sign = 1 if end == "front" else -1
        if end == "rear" and appearance and re.search("tail panel|rear panel|尾板", appearance):
            _add_at(
                parts,
                body,
                axis,
                "coach_tail_panel",
                "box",
                (0, 0.099 * h, -0.500 * d),
                (0.845 * w, 0.30 * h, 0.015 * d),
            )
        for s, side in ((-1, "left"), (1, "right")):
            bank = sorted((lens for lens in lenses if (lens[0] >= 0) == (s > 0)), key=lambda l: abs(l[0]))
            if not bank:
                continue
            xmin, xmax = min(x - lw / 2 for x, _, lw, _, _ in bank), max(x + lw / 2 for x, _, lw, _, _ in bank)
            ymin, ymax = min(y - lh / 2 for _, y, _, lh, _ in bank), max(y + lh / 2 for _, y, _, lh, _ in bank)
            _add_at(
                parts,
                body,
                axis,
                "coach_" + end + "_pocket_" + side,
                "box",
                ((xmin + xmax) / 2, (ymin + ymax) / 2, sign * 0.495 * d),
                (xmax - xmin + 0.022 * w, ymax - ymin + 0.050 * h, 0.026 * d),
            )
            for i, (x, y, lw, lh, rounded) in enumerate(bank):
                role = "front_lens" if end == "front" else "tail_lens"
                if end == "front" and appearance and re.search(r"\blit\b|illuminated|点亮", appearance):
                    role = "lit_front_lens"
                _add_at(
                    parts,
                    body,
                    axis,
                    f"coach_{role}_{side}_{i}",
                    "cylinder" if rounded else "box",
                    (x, y, sign * 0.509 * d),
                    (lw, 0.008 * d, lh) if rounded else (lw, lh, 0.008 * d),
                    pitch=sign * math.pi / 2 if rounded else 0,
                )
            if end == "front" and appearance and re.search(r"amber.{0,12}corner|琥珀.{0,8}灯", appearance):
                x = s * (max(abs(xmin), abs(xmax)) + 0.02 * w)
                _add_at(
                    parts,
                    body,
                    axis,
                    "coach_amber_corner_" + side,
                    "box",
                    (x, (ymin + ymax) / 2, 0.507 * d),
                    (0.032 * w, 0.105 * h, 0.009 * d),
                )
    if grille is not None or granularity == "high" or (appearance and re.search(r"grill|格栅", appearance)):
        x, y, _ = _turn(_local(grille, body, parts), -AXES[axis]) if grille else (0, 0.093 * h, 0)
        gw, gh, _ = _dimensions(grille, axis) if grille else (0.425 * w, 0.166 * h, 0)
        _add_at(parts, body, axis, "coach_front_grille", "box", (x, y, 0.501 * d), (gw, gh, 0.018 * d))
        for j in (-1, 0, 1):
            _add_at(
                parts,
                body,
                axis,
                f"coach_front_grille_slat_{j + 1}",
                "box",
                (x, y + j * gh * 0.275, 0.511 * d),
                (gw * 0.91, gh * 0.062, 0.004 * d),
            )


def _wing_mounts(parts, body, axis):
    """Bind a measured spoiler to the deck at its mounts, preserving the open gap between them."""
    wing = _named(parts, ("rear_wing", "wing", "spoiler", "coach_rear_wing"))
    if not wing:
        return
    w, h, d = _dimensions(body, axis)
    wx, wy, wz = _turn(_local(wing, body, parts), -AXES[axis])
    supports = [
        p
        for key, p in parts.items()
        if not key.startswith("coach_mount")
        and re.search("wing|spoiler|尾翼", key, re.I)
        and re.search("stay|upright|post|mount|pylon|bracket|support|支柱", key, re.I)
    ]
    if supports:
        locations = [_turn(_local(p, body, parts), -AXES[axis]) for p in supports]
    else:
        wing_width, _, _ = _dimensions(wing, axis)
        locations = [(wx + s * 0.347 * wing_width, wy, wz) for s in (-1, 1)]
    for i, (x, _, z) in enumerate(locations):
        local_top = _profile_at(z / d, body["shape"]["loft"], 3) * h
        # Start inside the deck and penetrate the wing centerline, keeping the lateral mounts visibly continuous.
        foot = (x * 0.98, local_top - 0.13 * h, z)
        tip = (x, wy, z if abs(z - wz) < max(wing["size"][0], wing["size"][2]) * 0.03 else wz)
        _beam(parts, body, axis, f"coach_mount_wing_{i}", foot, tip, 0.038 * w, 0.040 * d)


_PASSENGER_TYPES = frozenset({
    "car", "coupe", "sedan", "saloon", "hatchback", "suv",
    "crossover", "automobile", "sports_car", "rally_car",
})
_NON_PASSENGER_TYPES = frozenset({
    "truck", "van", "boat", "ferry", "train", "tram", "cart", "wagon",
})


def _is_passenger(entity, appearance="", parts=None):
    if entity.get("kind") != "prop":
        return False
    parts = parts if parts is not None else {p["id"]: p for p in entity.get("parts", ())}
    stype = str(entity.get("structure_type") or "").strip().casefold()
    if stype in _NON_PASSENGER_TYPES:
        return False
    tagged = stype in _PASSENGER_TYPES
    if not tagged:
        text = " ".join(
            [
                entity.get("id", "").replace("_", " "),
                entity.get("label", ""),
                appearance or "",
            ]
        )
        tagged = bool(re.search(
            r"\b(car|coupe|sedan|saloon|hatchback|suv|crossover|automobile)\b|赛车|轿车|汽车|越野车", text, re.I
        ))
    tagged = tagged or (
        "car_body" in parts or ("body" in parts and "cabin" in parts and len(_wheels(parts)) >= 4)
    )
    if not tagged:
        return False
    body = _named(parts, ("body", "car_body", "body_shell", "chassis", "chassis_body", "shell"))
    return body is not None and max(body["size"][0], body["size"][2]) > 1.35 * min(
        body["size"][0], body["size"][2]
    )


def refine_vehicle(entity, appearance="", *, granularity=None):
    """Refine a passenger vehicle on an already-owned mutable copy; leave all other entities alone."""
    parts = {p["id"]: p for p in entity["parts"]}
    if not _is_passenger(entity, appearance, parts):
        return entity
    from .structure_geometry import normalize_granularity
    gran = normalize_granularity(granularity if granularity is not None else entity.get("granularity"), default="medium")
    appearance = (appearance or "").casefold()
    body = _named(parts, ("body", "car_body", "body_shell", "chassis", "chassis_body", "shell"))
    previous = body["shape"]
    if previous != "box" and not (
        isinstance(previous, dict) and "loft" in previous and "coach_undertray" in parts
    ):
        return entity
    axis = previous["axis"] if isinstance(previous, dict) else _heading(body, parts)
    w, h, d = _dimensions(body, axis)
    wheels = _wheels(parts)
    if not wheels:
        for s, side in ((-1, "left"), (1, "right")):
            for sign, tag in ((-1, "rear"), (1, "front")):
                r = min(0.55 * h, 0.09 * d)
                _add_at(
                    parts,
                    body,
                    axis,
                    "coach_" + side + "_" + tag + "_wheel",
                    "cylinder",
                    (s * 0.442 * w, -0.36 * h, sign * 0.30 * d),
                    (0.13 * w, 2 * r, 2 * r),
                )
        wheels = [p for p in parts.values() if p["id"].startswith("coach_") and p["id"].endswith("_wheel")]
    if not isinstance(previous, dict):
        body["shape"] = _shell(axis, body, wheels, parts)
    _add_at(parts, body, axis, "coach_undertray", "box", (0, -0.260 * h, 0), (0.73 * w, 0.38 * h, 0.89 * d))
    cabin = _named(
        parts, ("cabin", "cab", "glasshouse", "cockpit", "passenger_cabin", "greenhouse", "cabin_shell")
    )
    if not cabin:
        _add_at(
            parts, body, axis, "coach_cabin", "box", (0, 0.918 * h, -0.034 * d), (0.80 * w, 0.88 * h, 0.46 * d)
        )
        cabin = parts["coach_cabin"]
    cabin_angle = _point(body, parts)[1] + AXES[axis] - _point(cabin, parts)[1]
    cabin_axis = min(
        AXES, key=lambda a: abs(math.atan2(math.sin(AXES[a] - cabin_angle), math.cos(AXES[a] - cabin_angle)))
    )
    if gran == "low":
        if cabin["shape"] == "box":
            cabin["shape"] = _loft(cabin_axis, CABIN)
        for wheel in wheels:
            _wheel(wheel, body, parts, axis, appearance, granularity=gran)
        entity["parts"] = list(parts.values())
        return entity
    if cabin["shape"] == "box":
        _glazing(cabin, parts, cabin_axis)
    for wheel in wheels:
        _wheel(wheel, body, parts, axis, appearance, granularity=gran)
    _accessories(parts, body, cabin, axis, cabin_axis, appearance, granularity=gran)
    _details(parts, body, axis, appearance)
    _fascias(parts, body, axis, appearance, granularity=gran)
    _wing_mounts(parts, body, axis)
    entity["parts"] = list(parts.values())
    return entity
