"""Build a first editable world from observed dimensions and a compact visual inventory."""

import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from .media import FPS, _review_frames
from .pipeline import InvalidModelData, assert_pure_geometry_payload

TYPES = (
    "person",
    "table",
    "cabinet",
    "shelf",
    "board",
    "lamp",
    "case",
    "dial",
    "door",
    "window",
    "custom",
    "structure",
    "car",
    "building",
    "bridge",
    "stairs",
    "truck",
    "boat",
    "terrain",
)
SHAPES = {
    "box",
    "sphere",
    "cylinder",
    "capsule",
    "cone",
    "dome",
    "torus",
    "gable",
    "wedge",
    "hip",
    "arch",
}


# Geometry capability discovery. Only forms relevant to the current input are advertised.
_FORM_NAMES = {
    "person": r"\b(?:person|human|people|man|woman|child)\b|人物|男孩|女孩",
    "car": r"\b(?:cars?|vehicles?|coupe|sedan|hatchback|automobile|suv)\b|赛车|汽车|轿车",
    "truck": r"\b(?:trucks?|vans?|lorr(?:y|ies)|wagons?|carts?)\b|卡车|货车|厢式车|马车",
    "boat": r"\b(?:boats?|ferr(?:y|ies)|ships?|skiffs?|barges?)\b|船|小船|渡船",
    "building": r"\b(?:buildings?|houses?|workshops?|pavilions?|towers?|cottages?|shops?|halls?)\b|建筑|房屋|作坊|亭|楼|阁",
    "bridge": r"\b(?:bridges?|footbridges?|viaducts?|overpass(?:es)?)\b|桥|石桥|拱桥",
    "stairs": r"\b(?:stairs|staircase|stairway|steps)\b|楼梯|台阶",
    "terrain": r"\b(?:terrains?|courtyards?|canals?|riverbanks?|hills?|hillside|roads?|paths?|yards?)\b|地形|院落|庭院|河岸|山坡|道路",
    "table": r"\b(?:tables?|workbenches|workbench|desk)\b|工作台|桌",
    "cabinet": r"\b(?:cabinet|cupboard|drawers?)s?\b|抽屉|柜",
    "shelf": r"\b(?:shelf|shelves|shelving|bookcase)\b|书架|置物架",
    "window": r"\bwindows?\b|窗", "door": r"\b(?:doors?|doorway)\b|门",
    "board": r"\b(?:boards?|pegboards?)\b|工具板|挂板",
    "lamp": r"\blamps?\b|灯", "case": r"\b(?:case|box|boxes|chest)\b|盒|箱",
    "dial": r"\b(?:dials?|clocks?|gauges?)\b|钟|表盘",
}
_FORM_PARAMETERS = {
    "person": "a,b=arm lift angles",
    "cabinet": "a,b=columns,rows",
    "window": "a,b=columns,rows",
    "shelf": "a=levels",
    "board": "a=attachment count",
    "door": "a=opening angle",
    "car": "width,height,length; local forward +Z",
    "truck": "width,height,length; local forward +Z",
    "boat": "width,height,length; local forward +Z",
    "building": "width,height,depth",
    "bridge": "width,height,length",
    "stairs": "width,height,depth; a=steps",
    "terrain": "width,height,depth",
    "structure": "explicit multi-part architecture; author concrete P parts (never leave blank)",
}


def available_forms(text, identities):
    text = text.replace("_", " ").casefold()
    present = {k for k, pattern in _FORM_NAMES.items() if re.search(pattern, text)}
    if any(e.get("kind") == "person" for e in identities):
        present.add("person")
    return {name: _FORM_PARAMETERS.get(name, "") for name in sorted(present | {"custom", "structure"})}


def schema():
    return {
        "type": "object",
        "properties": {"lines": {"type": "array", "items": {"type": "string"}}},
        "required": ["lines"],
        "additionalProperties": False,
    }


def _decode(response, *, require_observations=True):
    rows = {k: [] for k in ("scenes", "entities", "parts", "links", "on", "views", "cuts", "issues", "refs")}

    def frame(token):
        if token.startswith("[") and token.endswith("]"):
            token = token[1:-1]
        match = re.fullmatch(r"(?:f(?:rame)?[:=#]?)?([0-9]+)", token, re.I)
        if not match:
            raise ValueError(f"invalid frame label {token!r}")
        return int(match[1])

    def number(v):
        try:
            return int(v)
        except ValueError:
            return float(v)

    for line in response["lines"]:
        # Some replies echo the optional-parent notation glued to the part ID.
        # The following standalone '-' explicitly declares the root parent.
        if line.startswith("P "):
            line = re.sub(r"^(P\s+\S+\s+[^|\s]+)\|-(?=\s+-\s+)", r"\1", line)
        head, _, description = line.strip().partition("|")
        raw_tokens = head.strip().split()
        head = []
        tok_idx = 0
        while tok_idx < len(raw_tokens):
            tok = raw_tokens[tok_idx]
            if (
                tok_idx + 1 < len(raw_tokens)
                and tok.lstrip("[").casefold() == "h3"
                and re.fullmatch(r"f(?:rame)?[:=#]?[0-9]+\]?", raw_tokens[tok_idx + 1], re.I)
            ):
                nxt = raw_tokens[tok_idx + 1]
                if tok.startswith("[") and nxt.endswith("]"):
                    nxt = nxt[:-1]
                head.append(nxt)
                tok_idx += 2
                continue
            head.append(tok)
            tok_idx += 1
        _require(bool(head), "Empty construction line.")
        code, args = head[0], head[1:]
        description = description.strip()
        try:
            if (
                code == "S"
                and len(args) == 9
                and args[1].lower()
                in ("1", "0", "indoor1", "out0", "indoor", "outdoor", "true", "false", "in", "out")
            ):
                rows["scenes"].append(
                    {
                        "id": args[0],
                        "interior": args[1].lower() in ("1", "indoor1", "indoor", "true", "in"),
                        "frame": frame(args[2]),
                        "bounds": list(map(number, args[3:])),
                    }
                )
            elif code == "E" and len(args) in (11, 12, 13):
                rows["entities"].append([args[0], int(args[1]), args[2], frame(args[3]), *map(number, args[4:])])
            elif code == "P" and len(args) in (10, 13):
                rows["parts"].append(
                    [args[0], args[1], "" if args[2] == "-" else args[2], args[3], *map(number, args[4:])]
                )
            elif code == "T" and len(args) == 2:
                rows["on"].append(args)
            elif code == "L" and len(args) == 4:
                door, start, end, citation = args
                rows["links"].append(["passage_" + door, start, end, door, frame(citation)])
            elif code == "L" and len(args) == 5:
                rows["links"].append([*args[:4], frame(args[4])])
            elif code == "V" and len(args) in (7, 10, 11):
                rows["views"].append([frame(args[0]), args[1], *map(number, args[2:10]), *args[10:]])
            elif code == "R" and len(args) in (2, 6) and description:
                rows["refs"].append([args[0], frame(args[1]), description, *map(number, args[2:])])
            elif code == "I" and len(args) >= 1 and description:
                category = " ".join(args[1:])
                severity = category if category in ("minor", "material") else "material"
                detail = description if not category or severity == category else category + ": " + description
                rows["issues"].append([frame(args[0]), severity, detail])
            elif code == "Z" and not args and description:
                rows["state"] = description
            else:
                raise ValueError("wrong field count")
        except (ValueError, IndexError) as err:
            raise InvalidModelData(f"Invalid build row {code}: {err}") from err
    if require_observations:
        _require(rows.get("state") and rows["views"], "Supply observations and cameras.")
    rows["cuts"] = [v[0] for v in rows["views"][1:]]
    return rows


def _require(ok, reason):
    if not ok:
        raise InvalidModelData("First-world construction: " + reason)


def _add(parts, name, shape, position, size, parent=None, rotation=(0, 0, 0)):
    parts.append(
        {
            "id": name,
            "parent_id": parent,
            "shape": shape,
            "position": list(position),
            "size": list(size),
            "rotation": list(rotation),
        }
    )


def part_shape(value):
    """Decode normalized silhouette rings, parametric arch/stairs, or structural primitives."""
    if isinstance(value, dict):
        if set(value) == {"profile"}:
            rings = value["profile"]
            _require(
                isinstance(rings, list)
                and 2 <= len(rings) <= 12
                and all(
                    isinstance(r, list)
                    and len(r) == 4
                    and all(type(v) in (int, float) and math.isfinite(v) for v in r)
                    and 0 <= r[1] <= 0.5
                    and r[2] >= 0
                    and abs(r[3]) + r[2] <= 0.501
                    and abs(r[0]) <= 0.501
                    for r in rings
                )
                and all(a[0] < b[0] for a, b in zip(rings, rings[1:])),
                "Invalid profile shape.",
            )
            return value
        if set(value) == {"loft", "axis"}:
            _require(value.get("axis") in ("z+", "z-", "x+", "x-") and isinstance(value.get("loft"), list) and len(value["loft"]) >= 2, "Invalid loft shape.")
            return value
        if set(value) == {"arch_span"}:
            spec = value["arch_span"]
            _require(
                isinstance(spec, dict)
                and set(spec) == {"axis", "rise", "thickness", "segments"}
                and spec["axis"] in ("x", "z")
                and type(spec["rise"]) in (int, float)
                and math.isfinite(spec["rise"])
                and 0 < spec["rise"] <= 1.0
                and type(spec["thickness"]) in (int, float)
                and math.isfinite(spec["thickness"])
                and 0 < spec["thickness"] <= 0.49
                and type(spec["segments"]) is int
                and 3 <= spec["segments"] <= 64,
                "Invalid arch_span shape.",
            )
            return value
        if set(value) == {"stairs"}:
            spec = value["stairs"]
            _require(
                isinstance(spec, dict)
                and set(spec) == {"axis", "steps"}
                and spec["axis"] in ("z+", "z-", "x+", "x-")
                and type(spec["steps"]) is int
                and 2 <= spec["steps"] <= 64,
                "Invalid stairs shape.",
            )
            return value
        raise InvalidModelData(f"Unsupported shape object {value!r}.")

    token = str(value).strip().lower()
    aliases = {
        "cuboid": "box",
        "cube": "box",
        "ellipsoid": "sphere",
        "gable_roof": "gable",
        "hip_roof": "hip",
    }
    token = aliases.get(token, token)
    if token.startswith("stairs:"):
        raw = [part.strip() for part in token[7:].replace(":", ",").split(",") if part.strip()]
        _require(len(raw) == 2 and raw[0] in ("z+", "z-", "x+", "x-"), f"Invalid stairs shape {value!r}.")
        try:
            steps = int(raw[1])
        except ValueError as exc:
            raise InvalidModelData(f"Invalid stairs step count in {value!r}.") from exc
        _require(2 <= steps <= 64, f"Stairs steps must be between 2 and 64 in {value!r}.")
        return {"stairs": {"axis": raw[0], "steps": steps}}
    if token.startswith("arch_span:"):
        raw = [part.strip() for part in token[10:].replace(":", ",").split(",") if part.strip()]
        _require(len(raw) == 4 and raw[0] in ("x", "z"), f"Invalid arch_span shape {value!r}.")
        try:
            rise, thickness, segments = float(raw[1]), float(raw[2]), int(raw[3])
        except ValueError as exc:
            raise InvalidModelData(f"Invalid arch_span parameters in {value!r}.") from exc
        if rise > 1.0 or thickness > 0.5:
            rise /= 100.0
            thickness /= 100.0
        _require(
            math.isfinite(rise)
            and math.isfinite(thickness)
            and 0 < rise <= 1.0
            and 0 < thickness <= 0.49
            and 3 <= segments <= 64,
            f"Out-of-range arch_span parameters in {value!r}.",
        )
        return {"arch_span": {"axis": raw[0], "rise": rise, "thickness": thickness, "segments": segments}}
    if not token.startswith("rings:"):
        _require(token in SHAPES, f"Unsupported shape {value!r}; use a primitive or rings.")
        return token
    try:
        rings = [[float(v) / 100 for v in row.split(",")] for row in token[6:].split("/")]
    except ValueError as exc:
        raise InvalidModelData("Non-numeric contour ring.") from exc
    if 2 <= len(rings) <= 12 and all(len(r) == 4 and all(map(math.isfinite,r)) for r in rings):
        if rings[0][0] == 0 and rings[-1][0] == 1:
            # Full-height profiles may measure y from the part's base.
            for r in rings:
                r[0] -= .5
        depth = max(abs(r[3]) + r[2] for r in rings)
        if .501 < depth <= .55:
            # Fit a small measured overshoot inside the declared local depth,
            # retaining relative depth offsets and radii along the contour.
            for r in rings:
                r[2] *= .5/depth
                r[3] *= .5/depth
    _require(2 <= len(rings) <= 12 and all(len(r) == 4 and all(math.isfinite(v) for v in r)
             and 0 <= r[1] <= .5 and r[2] >= 0 and abs(r[3]) + r[2] <= .501
             and abs(r[0]) <= .501 for r in rings)
             and all(a[0] < b[0] for a, b in zip(rings, rings[1:])),
             "Use 2–12 ascending rings within the part bounds.")
    return {"profile": rings}


def _furniture(template, size, a, b):
    """Parametric primitives in local meters, with origin at center of the base."""
    w, h, d = size
    p = []

    def box(name, x, y, z, sx, sy, sz, parent=None):
        _add(p, name, "box", (x * w, y * h, z * d), (sx * w, sy * h, sz * d), parent)

    def shaped(name, shape, xyz, dims, parent=None, rot=(0, 0, 0)):
        _add(
            p,
            name,
            shape,
            [x * v for x, v in zip(xyz, size)],
            [x * v for x, v in zip(dims, size)],
            parent,
            rot,
        )

    if template == "car":
        from .vehicle_geometry import vehicle_parts
        return vehicle_parts(size)
    if template == "stairs":
        steps = max(2, min(64, round(a) if a else 6))
        axis = "x+" if w > d else "z+"
        _add(p, "flight", {"stairs": {"axis": axis, "steps": steps}}, (0, 0.5 * h, 0), (w, h, d))
        return p
    if template in ("building", "bridge", "truck", "boat", "terrain"):
        from .structure_geometry import refine_structure
        kind = "prop" if template in ("truck", "boat") else "architecture"
        seed = {"id": template, "kind": kind, "structure_type": template, "size": list(size), "parts": []}
        return refine_structure(seed, "low" if template == "building" else "medium")["parts"]
    if template == "person":
        shaped("pelvis", "capsule", (0, 0.51, 0), (0.66, 0.13, 0.72))
        shaped("chest", "capsule", (0, 0.16, 0), (0.88, 0.26, 0.9), "pelvis")
        shaped("neck", "cylinder", (0, 0.155, 0), (0.22, 0.064, 0.35), "chest")
        shaped("head", "sphere", (0, 0.087, 0), (0.55, 0.145, 0.77), "neck")
        shaped("face", "sphere", (0, -0.012, 0.28), (0.40, 0.10, 0.33), "head")
        for sign, side, pitch in ((-1, "left", a), (1, "right", b)):
            thigh, shin = "thigh_" + side, "shin_" + side
            shaped(thigh, "capsule", (sign * 0.19, -0.115, 0), (0.34, 0.24, 0.60), "pelvis")
            shaped(shin, "capsule", (0, -0.23, 0), (0.25, 0.23, 0.47), thigh)
            shaped("foot_" + side, "capsule", (0, -0.12, 0.13), (0.29, 0.066, 0.82), shin)
            # Arms hang along -Y. Rotate about the shoulder, then carry child transforms with it.
            upper, lower = "upper_arm_" + side, "forearm_" + side
            shoulder = (sign * 0.44, 0.067, 0)
            rad = -math.radians(max(-45, min(115, pitch)))
            upper_center = (
                shoulder[0] * w,
                shoulder[1] * h - 0.085 * h * math.cos(rad),
                -0.085 * h * math.sin(rad),
            )
            _add(
                p,
                upper,
                "capsule",
                upper_center,
                (w * 0.24, h * 0.18, d * 0.47),
                "chest",
                (rad, 0, 0),
            )
            shaped(lower, "capsule", (0, -0.165, 0), (0.20, 0.16, 0.38), upper)
            shaped("hand_" + side, "sphere", (0, -0.10, 0), (0.20, 0.09, 0.32), lower)
        from .subject_geometry import refine_subject
        return refine_subject({"kind":"person","size":size,"parts":p})["parts"]
    elif template == "table":
        box("top", 0, 0.95, 0, 1, 0.10, 1)
        for side in (-1, 1):
            for end in (-1, 1):
                box(
                    "leg_%s_%s" % (side, end),
                    0.43 * side,
                    0.45,
                    0.41 * end,
                    0.075,
                    0.90,
                    0.11,
                )
            box("apron_" + str(side), 0, 0.835, side * 0.40, 0.90, 0.12, 0.10)
    elif template == "cabinet":
        box("carcass", 0, 0.50, -0.045, 1, 1, 0.91)
        nx, ny = max(1, min(12, round(a))), max(1, min(12, round(b)))
        for row in range(ny):
            for col in range(nx):
                x, y = (col + 0.5) / nx - 0.5, (row + 0.5) / ny
                name = f"drawer_{row}_{col}"
                box(name, x, y, 0.44, 0.94 / nx, 0.90 / ny, 0.08)
                box("pull_" + name, 0, 0, 0.053, 0.26 / nx, 0.08 / ny, 0.045, name)
    elif template == "shelf":
        n = max(2, min(10, round(a)))
        for sign in (-1, 1):
            box("upright_" + str(sign), 0.47 * sign, 0.5, 0, 0.06, 1, 1)
        for idx in range(n):
            box("shelf_" + str(idx), 0, 0.025 + 0.95 * idx / (n - 1), 0, 0.94, 0.05, 1)
    elif template == "board":
        box("panel", 0, 0.5, -0.16, 1, 1, 0.65)
        n = max(0, min(16, round(a)))
        for i in range(n):
            box("peg_" + str(i), (i + 0.5) / n - 0.5, 0.62, 0.25, 0.032, 0.11, 0.5)
    elif template == "lamp":
        shaped("foot", "cylinder", (0, 0.045, 0), (0.88, 0.09, 0.85))
        shaped("stem", "cylinder", (0, 0.46, -0.13), (0.07, 0.77, 0.07))
        shaped("arm", "capsule", (0, 0.81, 0.05), (0.09, 0.25, 0.09), rot=(0.68, 0, 0))
        shaped("shade", "cone", (0, 0.81, 0.18), (0.85, 0.30, 0.65))
    elif template == "case":
        box("body", 0, 0.40, 0, 1, 0.80, 1)
        box("lid", 0, 0.49, 0, 0.99, 0.18, 0.99, "body")
        box("clasp", 0, 0.32, 0.51, 0.13, 0.12, 0.04, "body")
        for sign in (-1, 1):
            box(
                "hinge_" + str(sign),
                sign * 0.30,
                0.34,
                -0.49,
                0.17,
                0.08,
                0.045,
                "body",
            )
        from .subject_geometry import refine_subject
        return refine_subject({"kind":"prop","size":size,"parts":p})["parts"]
    elif template == "dial":
        _add(p, "case", "cylinder", (0, 0.5 * h, 0), (w, 0.8 * d, h), rotation=(math.pi / 2, 0, 0))
        shaped("bezel", "torus", (0, 0.5, 0.40), (0.92, 0.92, 0.16))
        box("hour_hand", 0, 0.59, 0.48, 0.034, 0.20, 0.06)
        box("minute_hand", 0.1, 0.5, 0.48, 0.24, 0.022, 0.06)
    elif template in ("door", "window"):
        for s in (-1, 1):
            box("jamb_" + str(s), s * 0.475, 0.5, 0, 0.05, 1, 1)
        box("lintel", 0, 0.975, 0, 0.90, 0.05, 1)
        box("sill", 0, 0.02, 0, 0.90, 0.04, 1)
        if template == "window":
            nx, ny = max(1, min(10, round(a))), max(1, min(10, round(b)))
            for i in range(1, nx):
                box("mullion_" + str(i), i / nx - 0.5, 0.5, 0, 0.025, 0.92, 0.60)
            for i in range(1, ny):
                box("transom_" + str(i), 0, i / ny, 0, 0.90, 0.03, 0.60)
        else:
            angle = math.radians(max(-175, min(175, a)))
            leaf_w = 0.90 * w
            pivot = -0.45 * w
            _add(
                p,
                "leaf",
                "box",
                (
                    pivot + math.cos(angle) * leaf_w / 2,
                    0.49 * h,
                    -math.sin(angle) * leaf_w / 2,
                ),
                (leaf_w, 0.91 * h, 0.44 * d),
                rotation=(0, angle, 0),
            )
            _add(
                p,
                "handle",
                "sphere",
                (0.36 * w, 0, 0.38 * d),
                (0.045 * w, 0.045 * h, 0.42 * d),
                "leaf",
            )
    if template in ("table", "cabinet", "lamp", "door", "window"):
        from .environment_detail import refine_environment
        return refine_environment({"parts": p})["parts"]
    return p


def _shell(scene, bounds, doors, indoor, *, granularity="medium"):
    x, y, z, w, h, d = bounds
    p = []
    t = min(0.12, 0.04 * min(w, h, d))
    _add(p, "floor", "box", (0, -t / 2, 0), (w, t, d))
    groups = []
    if indoor:
        _add(p, "ceiling", "box", (0, h + t / 2, 0), (w, t, d))
        cuts = [[] for _ in range(4)]
        for e in doors:
            ex, ey, ez = e["position"]
            ew, eh, ed = e["size"]
            sides = [
                abs(ez - (z - d / 2)),
                abs(ez - (z + d / 2)),
                abs(ex - (x - w / 2)),
                abs(ex - (x + w / 2)),
            ]
            side = min(range(4), key=sides.__getitem__)
            if sides[side] > max(0.5, ed * 2):
                continue
            # Both frame and opening lie in the same wall plane.
            if side < 2:
                if e["scene_id"] == scene:
                    e["position"][2] = z + (-1 if side == 0 else 1) * d / 2
                    e["yaw"] = 0 if side == 0 else math.pi
                u = ex - x
            else:
                if e["scene_id"] == scene:
                    e["position"][0] = x + (-1 if side == 2 else 1) * w / 2
                    e["yaw"] = math.pi / 2 if side == 2 else -math.pi / 2
                u = ez - z
            cuts[side].append((u - ew / 2, u + ew / 2, max(0, ey - y), min(h, ey - y + eh)))
        for side, openings in enumerate(cuts):
            length = w if side < 2 else d
            clamp = lambda u: max(-length / 2, min(length / 2, u))
            breaks = sorted(
                {
                    -length / 2,
                    length / 2,
                    *[clamp(v) for opening in openings for v in opening[:2]],
                }
            )
            group = []
            for lo, hi in zip(breaks, breaks[1:]):
                mid = (lo + hi) / 2
                holes = sorted((bottom, top) for l, r, bottom, top in openings if l < mid < r and bottom < top)
                cursor = 0.0
                for bottom, top in [*holes, (h, h)]:
                    if bottom > cursor + 0.0001:
                        name = f"wall_{side}_{len(group)}"
                        cy = (cursor + bottom) / 2
                        depth = bottom - cursor
                        if side < 2:
                            pos = (mid, cy, (-1 if side == 0 else 1) * d / 2)
                            dims = (hi - lo, depth, t)
                        else:
                            pos = ((-1 if side == 2 else 1) * w / 2, cy, mid)
                            dims = (t, depth, hi - lo)
                        _add(p, name, "box", pos, dims)
                        group.append(name)
                    cursor = max(cursor, top)
            _require(group, "A wall aperture cannot replace the entire side.")
            groups.append(group)
    eid = scene + "_shell"
    ref = lambda key: {"entity_id": eid, "part_id": key}
    enc = (
        {
            "floor": [ref("floor")],
            "ceiling": [ref("ceiling")],
            "walls": [list(map(ref, g)) for g in groups],
        }
        if indoor
        else None
    )
    entity = {
        "id": eid,
        "kind": "architecture",
        "scene_id": scene,
        "label": "Estimated " + ("room enclosure" if indoor else "ground"),
        "structure_type": "room_enclosure" if indoor else "terrain",
        "granularity": granularity,
        "position": [x, y, z],
        "yaw": 0,
        "size": [w, h, d],
        "parts": p,
    }
    return entity, enc


def _numbers(row, count, where):
    _require(
        len(row) == count and all(type(x) in (int, float) and math.isfinite(x) for x in row),
        where,
    )
    return list(row)


def _wheel_cylinder(pid, size):
    """Decode an unmistakably axis-aligned tire bounding box into Three.js's Y-axis cylinder."""
    x, y, z = size
    name = pid.casefold()
    if any(label in name for label in ("wheel", "tire", "tyre", "车轮", "轮胎", "前轮", "后轮")):
        if x < 0.55 * y and math.isclose(y, z, rel_tol=0.03):
            return [y, x, z], [0, 0, math.pi / 2]
        if z < 0.55 * y and math.isclose(x, y, rel_tol=0.03):
            return [x, z, y], [math.pi / 2, 0, 0]
    return size, [0, 0, 0]


def expand(answer, context):
    """Compile only the measured inventory; source citations survive into the persistent world."""
    from .structure_geometry import normalize_granularity, refine_structures

    try:
        granularity = normalize_granularity(context.get("granularity", "medium"))
    except ValueError as exc:
        raise InvalidModelData(str(exc)) from exc
    allowed = set(context["evidence"]["sampled_frames"])
    scenes = {s["scene_id"] for s in context["plan"]["shots"]}
    registry = {e["id"]: e for e in context.get("identities", [])}

    def frame(f):
        _require(type(f) is int and f in allowed, "Cite a displayed frame.")
        return f

    scene_defs = {}
    for r in answer["scenes"]:
        _require(len(r) == 10, "Scene row requires 10 columns.")
        sid, kind, description, citation, *bounds = r
        _require(
            sid in scenes and sid not in scene_defs and kind in ("in", "out"),
            "Unknown or duplicate scene.",
        )
        _numbers(bounds, 6, "Use numeric bounds.")
        _require(min(bounds[3:]) > 0, "Use positive scene dimensions.")
        scene_defs[sid] = (kind, description, frame(citation), bounds)
    _require(scene_defs, "No observed scene.")
    entities = {}
    notes = {}
    frames = {}
    kinds = {}
    reserved = {sid + "_shell" for sid in scene_defs}
    for r in answer["entities"]:
        _require(len(r) == 16, "Entity row requires 16 columns.")
        eid, scene, kind, template, label, color, x, y, z, w, h, d, yaw, f, a, b = r
        _require(
            isinstance(eid, str)
            and eid
            and eid not in reserved
            and eid not in entities
            and scene in scene_defs,
            "Use unique object IDs and declared scenes.",
        )
        _require(
            kind in ("person", "prop", "architecture")
            and template in TYPES
            and isinstance(label, str)
            and isinstance(color, str),
            "Unknown identity or geometric type.",
        )
        _numbers(
            [x, y, z, w, h, d, yaw, a, b],
            9,
            "Use numeric entity pose, size and parameters.",
        )
        _require(min(w, h, d) > 0, "Use positive entity dimensions.")
        subject = registry.get(eid, {})
        stype = (
            "custom_structure"
            if template == "structure"
            else (None if template == "custom" else ("humanoid" if template == "person" else template))
        )
        entities[eid] = {
            "id": eid,
            "scene_id": scene,
            "label": label,
            "kind": subject.get("kind", kind),
            **({"structure_type": stype} if stype else {}),
            "granularity": granularity,
            "position": [x, y, z],
            "size": [w, h, d],
            "yaw": math.radians(yaw),
            "parts": _furniture(template, [w, h, d], a, b),
        }
        frames[eid] = frame(f)
        notes[eid] = f"{label}; estimated dimensions in meters from the observed frame."
        kinds[eid] = template
    for r in answer["parts"]:
        _require(len(r) in (10, 13), "Custom part must have 10 or 13 columns.")
        eid, pid, parent, shape, *numbers = r
        _require(eid in entities, f"Part {pid!r} has undeclared owner {eid!r}; use an E row ID.")
        _require(isinstance(pid, str) and pid, f"Empty part ID on entity {eid!r}.")
        try:
            shape = part_shape(shape)
        except InvalidModelData as exc:
            raise InvalidModelData(f"Part {eid}.{pid}: unsupported shape {shape!r}. {exc}") from exc
        _numbers(numbers, len(numbers), f"Part {eid}.{pid} requires numeric transforms.")
        size = numbers[3:6]
        _require(min(size) > 0, f"Part {eid}.{pid} needs positive W H D.")
        rotation = [math.radians(a) for a in numbers[6:9]] if len(numbers) > 6 else [0, 0, 0]
        if shape == "cylinder" and len(numbers) == 6:
            size, rotation = _wheel_cylinder(pid, size)
        _add(entities[eid]["parts"], pid, shape, numbers[:3], size, parent or None, rotation)
        if shape == "cylinder" and len(numbers) == 9 and any(
                name in pid.lower() for name in ("wheel", "tyre", "tire", "车轮", "轮胎", "前轮", "后轮")):
            entities[eid]["parts"][-1]["authored_axis"] = True
    _require(
        entities and all(e["parts"] for e in entities.values()),
        "Every observed object needs geometry.",
    )
    # A measured single box at floor level can be a structural support even
    # when the visual inventory used the general-purpose custom form.
    slabs = set()
    for contact in answer["on"]:
        _require(len(contact) == 2, "Unknown observed support.")
        base = contact[1]
        obj = entities.get(base)
        if not obj or kinds[base] != "custom" or len(obj["parts"]) != 1:
            continue
        part = obj["parts"][0]
        w, h, d = obj["size"]
        floor_y = scene_defs[obj["scene_id"]][3][1]
        if (part["shape"] == "box" and not part["parent_id"] and not any(part["rotation"])
                and all(math.isclose(x, y, abs_tol=.01) for x, y in zip(part["size"], obj["size"]))
                and all(abs(x-y) <= .01 for x, y in zip(part["position"], [0, h/2, 0]))
                and min(w, d) >= 3*h and abs(obj["position"][1] + h - floor_y) <= .05):
            slabs.add(base)
            if base not in registry:
                obj.update(kind="architecture")
    # Both built-in and arbitrary observed body/lid pairs can carry a real hinge. Subject-specific
    # geometry is added after custom parts have been decoded so their measured transforms are retained.
    from .subject_geometry import _basis, _rotate, refine_subjects
    detailed = refine_subjects({"entities": list(entities.values()), "granularity": granularity}, granularity=granularity)
    entities = {e["id"]: e for e in detailed["entities"]}

    from .visual_verdict import _seat_prop

    def _support_surfaces(surface):
        """Return world-space horizontal top faces (top_y, cx, cz, hx, hz, is_floor) on surface."""
        by_pid = {p["id"]: p for p in surface.get("parts", ())}
        cache = {}

        def world_pose(pid):
            if pid in cache:
                return cache[pid]
            p = by_pid[pid]
            if p.get("parent_id") and p["parent_id"] in by_pid:
                ppos, pmat = world_pose(p["parent_id"])
            else:
                ppos = tuple(surface["position"])
                pmat = _basis((0.0, float(surface.get("yaw", 0.0)), 0.0))
            pos = [a + b for a, b in zip(ppos, _rotate(pmat, p["position"]))]
            local_mat = _basis(p.get("rotation", (0.0, 0.0, 0.0)))
            mat = [
                [sum(pmat[r][k] * local_mat[k][c] for k in range(3)) for c in range(3)]
                for r in range(3)
            ]
            cache[pid] = (pos, mat)
            return pos, mat

        faces = []
        for p in surface.get("parts", ()):
            shape = p.get("shape")
            if shape not in ("box", "cylinder", "dome", "capsule", "sphere"):
                continue
            pos, mat = world_pose(p["id"])
            # Local +Y axis in world space
            up_y = mat[1][1]
            if up_y < 0.85:
                continue
            sx, sy, sz = p["size"]
            hx = 0.5 * (abs(mat[0][0]) * sx + abs(mat[0][2]) * sz)
            hz = 0.5 * (abs(mat[2][0]) * sx + abs(mat[2][2]) * sz)
            top_y = pos[1] + 0.5 * sy * up_y
            is_floor = p["id"] == "floor" and (
                surface.get("structure_type") in ("terrain", "room_enclosure")
                or kinds.get(surface["id"]) == "terrain"
            )
            faces.append((top_y, pos[0], pos[2], hx, hz, is_floor))
        return faces

    floors = {sid + "_shell": bounds for sid, (_, _, _, bounds) in scene_defs.items()}
    supports = {}
    for top, base in answer["on"]:
        if base in scene_defs and base not in entities:
            base += "_shell"
        _require(top in entities and (base in entities or base in floors), "Unknown observed support.")
        if base in floors:
            _require(top not in supports and base == entities[top]["scene_id"] + "_shell",
                     "An object must have a unique support in its own scene.")
            supports[top] = base
            continue
        _require(
            top != base and top not in supports
            and (entities[top]["scene_id"] == entities[base]["scene_id"]
                 or base in slabs
                 or entities[base]["kind"] == "architecture"),
            "An object must have a unique support in its own scene.",
        )
        _require(entities[base]["kind"] != "person", "Use on for a solid horizontal top.")
        supports[top] = base
    while supports:
        ready = [key for key, base in supports.items() if base not in supports]
        _require(ready, "Cyclic contact stack.")
        for key in ready:
            obj = entities[key]
            base = supports.pop(key)
            if base in floors:
                x, y, z, width, _, depth = floors[base]
                px, py, pz = obj["position"]
                overhang = max(0, abs(px - x) - width / 2, abs(pz - z) - depth / 2)
                gap = abs(py - y)
                if max(overhang, gap) <= .05:
                    obj["position"][1] = y
                    notes[key] += f" Supported by {base}.floor at y={y:g} m."
                else:
                    notes[key] += (f" Kept observed pose for {key}: proposed {base}.floor contact has "
                                   f"{gap:.2f} m vertical separation and {overhang:.2f} m horizontal overhang.")
            elif kinds[base] in ("table", "cabinet", "case"):
                obj["position"] = _seat_prop(obj, obj, entities[base])
            else:
                surface = entities[base]
                dx = obj["position"][0] - surface["position"][0]
                dz = obj["position"][2] - surface["position"][2]
                c, s = math.cos(surface["yaw"]), math.sin(surface["yaw"])
                lx, lz = c * dx - s * dz, s * dx + c * dz
                in_footprint = (
                    abs(lx) <= surface["size"][0] / 2 + 0.10
                    and abs(lz) <= surface["size"][2] / 2 + 0.10
                )
                py = obj["position"][1]
                surface_top = surface["position"][1] + surface["size"][1]
                faces = _support_surfaces(surface)
                floor_faces = [f for f in faces if f[5]]
                part_hits = [
                    (abs(py - top_y), top_y)
                    for top_y, cx, cz, hx, hz, _ in faces
                    if abs(py - top_y) <= 0.15
                    and (
                        (abs(obj["position"][0] - cx) <= hx + 0.12 and abs(obj["position"][2] - cz) <= hz + 0.12)
                        or in_footprint
                    )
                ]
                if part_hits:
                    snap_y = min(part_hits, key=lambda item: item[0])[1]
                    obj["position"][1] = snap_y
                    notes[key] += f" Supported by {base} surface at y={snap_y:g} m."
                elif floor_faces and in_footprint and abs(py - floor_faces[0][0]) <= 0.25:
                    snap_y = floor_faces[0][0]
                    obj["position"][1] = snap_y
                    notes[key] += f" Supported by {base}.floor at y={snap_y:g} m."
                elif in_footprint and abs(py - surface_top) <= 0.25:
                    obj["position"][1] = surface_top
                    notes[key] += f" Supported by {base} at y={surface_top:g} m."
                elif base in slabs and in_footprint:
                    obj["position"][1] = surface_top
                else:
                    notes[key] += f" Kept observed pose for {key} on {base} at y={py:g} m."
    shared = {name: set() for name in scene_defs}
    for link in answer["links"]:
        _require(len(link) == 5, "Links require five columns.")
        _, start, end, opening, _ = link
        _require(
            start in shared and end in shared and opening in entities,
            "Unknown linked scene/opening.",
        )
        shared[start].add(opening)
        shared[end].add(opening)
    scene_updates = []
    for sid, (kind, description, f, bounds) in scene_defs.items():
        doors = [
            e
            for k, e in entities.items()
            if (e["scene_id"] == sid or k in shared[sid]) and kinds.get(k) in ("door", "window")
        ]
        shell, enclosure = _shell(sid, bounds, doors, kind == "in", granularity=granularity)
        scene_updates.append(
            {
                "scene": {
                    "id": sid,
                    "description": description,
                    "enclosure": enclosure,
                },
                "evidence_frame": f,
            }
        )
        entities[shell["id"]] = shell
        notes[shell["id"]] = "Extent estimated from visible boundaries."
        frames[shell["id"]] = f
    links = []
    for row in answer["links"]:
        _require(len(row) == 5, "Links require ID, two scenes, opening ID and evidence.")
        name, start, end, opening, f = row
        _require(
            start in scene_defs and end in scene_defs and start != end and opening in entities,
            "Unknown linked scene/opening.",
        )
        door = entities[opening]
        links.append(
            {
                "evidence_frame": frame(f),
                "connection": {
                    "id": name,
                    "kind": "passage",
                    "from_scene": start,
                    "to_scene": end,
                    "anchor_entity_id": opening,
                    "position": door["position"],
                    "description": door["label"],
                },
            }
        )
    refs = []
    for row in answer["refs"]:
        _require(
            len(row) in (3, 7),
            "Refs require ID, frame, view and optional normalized crop.",
        )
        eid, f, view, *bbox = row
        _require(eid in scene_defs or eid in entities, "Unknown reference ID.")
        if bbox:
            _numbers(bbox, 4, "Use normalized bounding box.")
        refs.append(
            {
                "kind": "scene" if eid in scene_defs else "identity",
                "id": eid,
                "frame": frame(f),
                "view": view,
                "reason": view,
                "bbox": bbox or None,
            }
        )
    environment = refine_structures(
        {
            "scenes": [row["scene"] for row in scene_updates],
            "entities": list(entities.values()),
            "granularity": granularity,
        },
        granularity=granularity,
        shots=context["plan"]["shots"],
    )
    entities = {e["id"]: e for e in environment["entities"]}
    issues = []
    for row in answer["issues"]:
        _require(
            len(row) == 3 and row[1] in ("minor", "material"),
            "Use frame, severity, observed issue.",
        )
        issues.append(
            {
                "frame": frame(row[0]),
                "severity": row[1],
                "description": row[2],
                "retry_kind": "none",
            }
        )
    return assert_pure_geometry_payload(
        {
            "observations": answer["state"],
            "observed_cuts": answer["cuts"],
            "issues": issues,
            "scene_updates": scene_updates,
            "connection_updates": links,
            "reference_candidates": refs,
            "entity_updates": [
                {
                    "entity": entity,
                    "evidence_frame": frames[eid],
                    "state_note": (
                        notes[eid] + " " + answer["state"]
                        if entity["kind"] == "person" or eid in registry
                        else notes[eid]
                    ),
                }
                for eid, entity in entities.items()
            ],
        },
        label="bootstrap_agent.expand",
    )


def _registered_ids(answer, context):
    """Resolve unambiguous case-only ID variants before applying the identity library and camera references."""
    registry = context.get("identities", [])
    known = {e["id"] for e in registry} | {s["scene_id"] for s in context["plan"]["shots"]}
    aliases = {}

    def slug(name):
        return re.sub(r"[\s_-]+", "_", name.casefold()).strip("_")

    def alias(name, target):
        key = slug(name)
        if key:
            aliases.setdefault(key, set()).add(target)

    for name in known:
        alias(name, name)
    for identity in registry:
        alias(identity.get("prompt_name") or "", identity["id"])

    def exact(name):
        matches = aliases.get(slug(name), set())
        return name if name in known or len(matches) != 1 else next(iter(matches))

    # Part owners, contacts and camera subjects sometimes use a case/punctuation variation of an
    # observed landmark which has no separate identity card. Choose only unambiguous aliases.
    for row in answer["entities"]:
        target = exact(row[0])
        alias(row[0], target)
    claimed = {row[0] for row in answer["entities"]}
    for row in answer["entities"]:
        if row[2] not in claimed and row[2] != "custom":
            alias(row[2], exact(row[0]))

    for row in answer["scenes"]:
        row["id"] = exact(row["id"])
    for field, indices in (
        ("entities", (0,)),
        ("parts", (0,)),
        ("on", (0, 1)),
        ("refs", (0,)),
        ("links", (1, 2, 3)),
        ("views", (1, 10)),
    ):
        for row in answer[field]:
            for index in indices:
                if index < len(row):
                    if field == "views" and index == 10:
                        who, separator, side = row[index].partition(":")
                        row[index] = exact(who) + separator + side
                    else:
                        row[index] = exact(row[index])
    required = {eid for shot in context["plan"]["shots"] for eid in shot.get("identity_ids", [])}
    return _observed_scenes(answer, {s["scene_id"] for s in context["plan"]["shots"]}, required)


def _observed_scenes(answer, permitted, required=()):
    """Retain a filmed doorway without introducing a guessed region on its far side."""
    declared = answer["scenes"]
    # A single planned location and a single independently described one have an unambiguous slot.
    # A declared scene with an additional room is never resolved by guessing their order.
    if len(permitted) == len(declared) == 1 and declared[0]["id"] not in permitted:
        alias = declared[0]["id"]
        actual = next(iter(permitted))
        declared[0]["id"] = actual
        for view in answer["views"]:
            if view[1] in (alias, alias + "_shell"):
                view[1] = actual + "_shell"
        for ref in answer["refs"]:
            if ref[0] == alias:
                ref[0] = actual
        for contact in answer["on"]:
            if contact[1] == alias + "_shell" or (contact[1] == alias and
                    not any(e[0] == alias for e in answer["entities"])):
                contact[1] = actual + "_shell"
        for link in answer["links"]:
            link[1:3] = [actual if sid == alias else sid for sid in link[1:3]]
    retained, index_by_id, slots, unused = [], {}, {}, set()
    main_slots = {i for i, scene in enumerate(declared) if scene["id"] in permitted}
    main_objects = {row[0] for row in answer["entities"] if row[1] in main_slots}
    aimed = {row[1] for row in answer["views"]}
    aimed.update(row[10].partition(":")[0] for row in answer["views"] if len(row) == 11)
    excluded = set()
    for i, scene in enumerate(declared):
        sid = scene["id"]
        if sid not in permitted:
            # A visible doorway can look into a second space without the camera entering it.
            # Keep the doorway in its observed scene. Never reassign a filmed subject to another room.
            other = {r[0] for r in answer["entities"] if r[1] == i} - main_objects
            _require(main_slots and sid not in aimed and not (other & (aimed | set(required))),
                     f"Observed area {sid} requires one of the shot scene IDs {sorted(permitted)}.")
            unused.add(sid)
            excluded.update(other)
        elif sid not in index_by_id:
            slots[i] = index_by_id[sid] = len(retained)
            retained.append(scene)
        else:
            canonical = retained[index_by_id[sid]]
            _require(
                all(scene[k] == canonical[k] for k in ("interior", "bounds")),
                f"One scene ID {sid} has conflicting geometry.",
            )
            slots[i] = index_by_id[sid]
    if unused:
        answer.setdefault("recovery", []).append("Excluded adjacent regions outside the filmed shot: " + ", ".join(sorted(unused)))
        answer["entities"] = [r for r in answer["entities"] if r[1] in slots or r[1] not in range(len(declared))]
        answer["parts"] = [r for r in answer["parts"] if r[0] not in excluded]
        answer["on"] = [r for r in answer["on"] if not excluded.intersection(r)]
        answer["refs"] = [r for r in answer["refs"] if r[0] not in unused | excluded]
    for entity in answer["entities"]:
        _require(entity[1] in slots, "Use a scene index belonging to an observed shot.")
        entity[1] = slots[entity[1]]
    answer["scenes"] = retained
    answer["links"] = [r for r in answer["links"] if not unused.intersection(r[1:3]) and r[3] not in excluded]
    return answer


def reconstruct(agent, context, images):
    """Return the standard first-clip review from the native one-shot Responses client."""
    with TemporaryDirectory(prefix="white-model-build-") as destination:
        compact, sheets = _build_evidence(context, images, Path(destination))
        # Archive formats which predate extraction still carry correctly indexed original panels.
        evidence = compact["evidence"]
        # Each scene needs one absolute coordinate basis. Further planned angles can be superseded
        # by the film; its observed cut and camera are measured below.
        shot_rows, anchored = [], set()
        for shot in context["plan"]["shots"]:
            sid = shot["scene_id"]
            row = [shot["start_frame"], sid]
            if sid not in anchored:
                camera = shot["camera"][0]
                row.extend([camera["position"], camera["target"]])
                anchored.add(sid)
            shot_rows.append(row)
        involved = {subject for shot in context["plan"]["shots"] for subject in shot.get("identity_ids", [])}
        data = {
            "shots": shot_rows,
            "cut_candidates": evidence.get("detected_cut_candidates", []),
        }
        registered = [
            [
                e["id"],
                e["kind"],
                e.get("prompt_name") or e.get("label") or e["id"],
            ]
            for e in context.get("identities", [])
            if not involved or e["id"] in involved
        ]
        data["available_forms"] = available_forms(
            context["plan"]["prompt"] + " " + " ".join(" ".join(row[:3]) for row in registered),
            [e for e in context.get("identities", []) if e["id"] in involved])
        if registered:
            data["identities"] = registered
        instructions = (Path(__file__).with_name("instructions") / "bootstrap.md").read_text()
        instructions += ("\nOutput S for filmed shot IDs from shots, detailed E rows (one E per entity on its "
                         "primary/latest clear frame), rich P anatomy & architectural structure parts, "
                         "T support contacts, V camera rows, R appearance/scene descriptions, and Z.\n"
                         "Precision goals: for complex articulated props (`custom`, e.g., skeletons, machinery, statues), "
                         "emit 40–120 P parts (up to 256 max) modeling true hollow/open silhouette parts rather than coarse bounding blocks. "
                         "For richly structured halls/atriums/interiors (`structure`, neutral stone architecture), emit modular architectural entities "
                         "with 40–140 total P parts covering floor slab, left/right colonnades (bases, cylinders, capitals, arch_spans, entablatures, mezzanines), "
                         "rear gallery arcades, and vaulted skylight ribs (use interiorFlag=0 when sunlit glass skylight illuminates the floor!).\n"
                         "Shot coordinates in input are meters; cite integer frame numbers from image labels (e.g., 0 or 12; never 'H3 f12').\n")
        request = instructions + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        from .bootstrap_recovery import observed_review, request_or_replay
        review, answer = request_or_replay(agent, request, schema(), sheets, compact,
                                           lambda response: observed_review(response, compact))
        from .shape_feedback import refine_uncertain_subject
        custom = [row[0] for row in answer["entities"] if row[2] == "custom"]
        if not custom:
            return review
        workdir = Path(context["_validation_log"]).parent if context.get("_validation_log") else Path(destination)
        return refine_uncertain_subject(agent, review, {**compact, "custom_shape_ids": custom}, images, workdir)


def _build_evidence(context, images, folder):
    """Time-ordered overview plus one larger sheet for estimating visible construction."""
    from PIL import Image, ImageDraw

    evidence = context["evidence"]
    paths = [Path(p) for p in images]
    panels = evidence.get("panels", [])
    if not panels or [p.name for p in paths[: len(panels)]] != panels or not evidence.get("fps"):
        return context, images
    frames = _review_frames(evidence, context["plan"], "lean", False)
    tiles = [(f"H3 f{f}", paths[0].parent / "output" / f"{f:04d}.png") for f in frames]
    if not all(p.is_file() for _, p in tiles):
        return context, images
    extras = paths[len(panels) :]
    tiles.extend((f"Ref {i + 1}", p) for i, p in enumerate(extras))
    sheets = []
    for start in range(0, len(tiles), 9):
        group = tiles[start : start + 9]
        canvas = Image.new("RGB", (1920, 388 * math.ceil(len(group) / 3)), "#171718")
        draw = ImageDraw.Draw(canvas)
        for index, (name, path) in enumerate(group):
            x, y = (index % 3) * 640, (index // 3) * 388
            with Image.open(path) as original:
                original.thumbnail((636, 358), Image.Resampling.LANCZOS)
                canvas.paste(original, (x + (640 - original.width) // 2, y + 26))
            draw.text((x + 6, y + 6), name, fill="white")
        target = folder / f"first-{len(sheets) + 1}.jpg"
        canvas.save(target, quality=92)
        sheets.append(target)
    # Give key views full pixels plus attach native keyframes and opening still for fine photogrammetry.
    cuts = evidence.get("detected_cut_candidates") or [
        shot["start_frame"] for shot in context["plan"]["shots"][1:]
    ]
    bounds = [0, *sorted({c for c in cuts if 0 < c < evidence["frame_count"]}), evidence["frame_count"]]
    intervals = list(zip(bounds, bounds[1:]))
    views = intervals if len(intervals) <= 2 else [intervals[0], intervals[-1]]
    details = []
    for start, end in views:
        samples = [f for f in frames if start <= f < end]
        if samples:
            targets = [start, (start + end - 1) / 2, end - 1] if len(views) == 1 else [(start + end - 1) / 2]
            details.extend(sorted({min(samples, key=lambda f: abs(f - t)) for t in targets}))
    if details:
        canvas = Image.new("RGB", (1280, 748 * len(details)), "#171718")
        draw = ImageDraw.Draw(canvas)
        for index, frame in enumerate(details):
            y = index * 748
            with Image.open(paths[0].parent / "output" / f"{frame:04d}.png") as original:
                original.thumbnail((1276, 718), Image.Resampling.LANCZOS)
                canvas.paste(original, ((1280 - original.width) // 2, y + 26))
            draw.text((6, y + 6), f"H3 detail f{frame}", fill="white")
        target = folder / "first-detail.jpg"
        canvas.save(target, quality=93)
        sheets.append(target)
    # Attach native-res keyframe stills and opening image (if present) directly for pro visual inspection.
    out_dir = paths[0].parent / "output"
    native_frames = [details[0], details[len(details) // 2], details[-1]] if details else [frames[0], frames[-1]]
    for nf in dict.fromkeys(native_frames):
        np_path = out_dir / f"{nf:04d}.png"
        if np_path.is_file():
            sheets.append(np_path)
    for ep in extras:
        if Path(ep).is_file() and Path(ep) not in sheets:
            sheets.append(Path(ep))
    return {**context, "evidence": {**evidence, "sampled_frames": frames}}, sheets


def _camera_plan(answer, review, evidence):
    objects = {u["entity"]["id"]: u["entity"] for u in review["entity_updates"]}
    indoors = {u["scene"]["id"] for u in review["scene_updates"] if u["scene"].get("enclosure")}
    cuts = review["observed_cuts"]
    _require(
        cuts == sorted(set(cuts)) and all(0 < c < evidence["frame_count"] for c in cuts),
        "Invalid actual cuts.",
    )
    starts = [0, *cuts]
    shots = []
    for row in answer["views"]:
        _require(len(row) in (7, 10, 11), "Supply a camera aim, offset, FOV and screen framing.")
        f, aim, height, dx, dy, dz, fov, *framing = row
        _require(
            type(f) is int and f in evidence["sampled_frames"] and aim in objects,
            "Use known camera aim and shown frame.",
        )
        _numbers([height, dx, dy, dz, fov], 5, "Use numeric camera pose.")
        _require(
            8 <= fov <= 130 and math.hypot(dx, dy, dz) > 0,
            "Use distinct camera and target.",
        )
        obj = objects[aim]
        foreground = None
        shoulder_side = None
        if len(framing) == 4:
            who, _, shoulder_side = framing.pop().partition(":")
            foreground = objects.get(who)
            _require(
                foreground and foreground["kind"] == "person" and foreground["scene_id"] == obj["scene_id"],
                "Use a known foreground person in the same scene.",
            )
        x, y, z = obj["position"]
        target = [x, y + height * obj["size"][1], z]
        aim_point = target
        position = [v + n / 100 for v, n in zip(target, [dx, dy, dz])]
        if framing:
            _numbers(framing, 3, "Invalid screen measurements.")
            _require(
                0 < framing[0] <= 100 and all(0 <= v <= 100 for v in framing[1:]),
                "Screen measurements must be percentages.",
            )
            next_cut = next((c for c in cuts if c > f), evidence["frame_count"])
            head_anchors = []
            for ref in review["reference_candidates"]:
                candidate = objects.get(ref["id"])
                if not (
                    ref["bbox"] and candidate and candidate["kind"] == "person" and f <= ref["frame"] < next_cut
                ):
                    continue
                left, top, wbox, hbox = ref["bbox"]
                # An uncropped head is a reliable height landmark even when the legs are hidden by furniture.
                if 0.01 < top < 0.83 and 0 < left and left + wbox < 0.999:
                    px, py, pz = candidate["position"]
                    head_anchors.append(
                        ([px, py + candidate["size"][1] * 0.97, pz], left + wbox / 2, top + 0.015)
                    )
            position, target = _fit_view(obj, target, [dx, dy, dz], fov, framing, head_anchors)
        if foreground:
            position, target, fov = _shoulder_view(
                obj, foreground, aim_point, [dx, dy, dz], framing, shoulder_side
            )
        if obj["scene_id"] in indoors:
            shell = objects[obj["scene_id"] + "_shell"]
            position, target, fov = _inside_view(shell, aim_point, position, target, fov)
        else:
            shell = objects.get(obj["scene_id"] + "_shell")
            if shell and position[1] < shell["position"][1] + 0.45:
                position = [position[0], shell["position"][1] + 0.45, position[2]]
        key = {"frame": f, "position": position, "target": target, "fov": fov}
        if f in starts:
            shots.append(
                {
                    "start_frame": f,
                    "scene_id": obj["scene_id"],
                    "description": "Observed shot",
                    "tracks": [],
                    "camera": [key],
                }
            )
        else:
            _require(
                shots and shots[-1]["camera"][-1]["frame"] < f,
                "Order observed camera keys by frame.",
            )
            shots[-1]["camera"].append(key)
    _require(
        [s["start_frame"] for s in shots] == starts,
        "Supply an observed view at zero and at each actual cut.",
    )
    for shot in shots:
        shot["identity_ids"] = [
            k
            for k, obj in objects.items()
            if obj["kind"] in ("person", "prop") and obj["scene_id"] == shot["scene_id"]
        ]
    return {
        "duration": math.ceil(evidence["frame_count"] / FPS),
        "frame_count": evidence["frame_count"],
        "shots": shots,
    }


def _shoulder_view(obj, person, aim, direction, framing, shoulder_side):
    """Position the lens behind the identified actor; film box width determines the lens."""
    px, py, pz = person["position"]
    w, h, d = person["size"]
    sx, _, sz = direction
    vx, vz = px - aim[0], pz - aim[2]
    reach = math.hypot(vx, vz)
    if reach < 0.01:
        vx, vz = sx, sz
        reach = math.hypot(vx, vz) or 1
    vx, vz = vx / reach, vz / reach
    if sx * vx + sz * vz < 0:
        sx, sz = -sx, -sz
    inferred = 1 if vx * sz - vz * sx >= 0 else -1
    side = {"R": 1, "RIGHT": 1, "L": -1, "LEFT": -1}.get((shoulder_side or "").upper(), inferred)
    # Offset past one shoulder so the torso can occupy the edge without obscuring the aim.
    lateral = max(0.12, 0.60 * w)
    eye = [px + vx * d * 0.63 - side * vz * lateral, py + h * 1.05, pz + vz * d * 0.63 + side * vx * lateral]
    offset = [p - a for p, a in zip(eye, aim)]
    horizontal = math.hypot(offset[0], offset[2]) or 1
    rx, rz = offset[2] / horizontal, -offset[0] / horizontal
    ow, oh, od = obj["size"]
    c, s = math.cos(obj["yaw"]), math.sin(obj["yaw"])
    width = ow * abs(rx * c - rz * s) + od * abs(rx * s + rz * c)
    distance = math.hypot(*offset)
    tangent = width / (max(0.1, distance - max(ow, oh, od) * 0.30) * 2 * (16 / 9) * framing[0] / 100)
    fov = max(15, min(85, math.degrees(2 * math.atan(tangent))))
    _, target = _fit_view(obj, aim, offset, fov, framing)
    return eye, target, fov


def _inside_view(shell, anchor, position, target, fov):
    """Dolly the eye inside a closed room, widening the lens to retain scale at the anchor."""
    x, y, z = shell["position"]
    w, h, d = shell["size"]
    low = [x - w / 2, y, z - d / 2]
    high = [x + w / 2, y + h, z + d / 2]
    padding = min(0.14, min(w, h, d) * 0.07)
    # An object against a wall can be closer to its plane than the near clip.
    anchor = [max(lo + padding, min(hi - padding, p)) for p, lo, hi in zip(anchor, low, high)]
    ratio = 1.0
    for origin, eye, lo, hi in zip(anchor, position, low, high):
        if eye < lo + padding:
            ratio = min(ratio, (lo + padding - origin) / (eye - origin))
        elif eye > hi - padding:
            ratio = min(ratio, (hi - padding - origin) / (eye - origin))
    if ratio >= 1:
        return position, target, fov
    eye = [a + ratio * (b - a) for a, b in zip(anchor, position)]
    look = [p + t - o for p, t, o in zip(eye, target, position)]
    angle = min(125, math.degrees(2 * math.atan(math.tan(math.radians(fov) / 2) / max(ratio, 0.05))))
    return eye, look, angle


def _fit_view(obj, point, offset, fov, framing, anchors=()):
    """Fit the projected bounding box to the measured on-screen width and anchor location."""
    length = math.hypot(*offset)
    back = [v / length for v in offset]
    horizontal = math.hypot(back[0], back[2])
    right = [back[2] / horizontal, 0, -back[0] / horizontal] if horizontal > 1.0e-6 else [1, 0, 0]
    up = [
        back[1] * right[2],
        back[2] * right[0] - back[0] * right[2],
        -back[1] * right[0],
    ]
    w, h, d = obj["size"]
    c, s = math.cos(obj["yaw"]), math.sin(obj["yaw"])
    width = w * abs(right[0] * c - right[2] * s) + d * abs(right[0] * s + right[2] * c)
    depth = w * abs(back[0] * c - back[2] * s) + d * abs(back[0] * s + back[2] * c) + h * abs(back[1])
    tangent = math.tan(math.radians(fov) / 2)
    width_fraction, u, v = [n / 100 for n in framing]
    distance = max(0.05, width / (2 * tangent * (16 / 9) * width_fraction) + depth / 2)
    if len(anchors) >= 2:
        # With orientation fixed, image point correspondences are linear in camera translation.
        # The projections of independently visible heads stabilize a wide shot under partial occlusion.
        def dot(a, b):
            return sum(v * w for v, w in zip(a, b))

        pairs = []
        for p, sx, sy in [(point, u, v), *anchors]:
            rx, uy = (sx - 0.5) * 2 * tangent * (16 / 9), (0.5 - sy) * 2 * tangent
            pb = dot(p, back)
            pairs.append((rx, uy, dot(p, right) + rx * pb, dot(p, up) + uy * pb))
        mean = [sum(column) / len(pairs) for column in zip(*pairs)]
        differences = [[a - b for a, b in zip(pair, mean)] for pair in pairs]
        spread = sum(x * x + y * y for x, y, _, _ in differences)
        if spread > 0.005:
            cam_b = sum(x * cx + y * cy for x, y, cx, cy in differences) / spread
            cam_r, cam_u = mean[2] - mean[0] * cam_b, mean[3] - mean[1] * cam_b
            if cam_b > max(dot(p, back) for p, _, _ in [(point, u, v), *anchors]) + 0.1:
                position = [r * cam_r + q * cam_u + b * cam_b for r, q, b in zip(right, up, back)]
                return position, [p - b for p, b in zip(position, back)]
    shift_r = (0.5 - u) * 2 * distance * tangent * (16 / 9)
    shift_u = (v - 0.5) * 2 * distance * tangent
    center = [p + shift_r * r + shift_u * q for p, r, q in zip(point, right, up)]
    return [p + distance * b for p, b in zip(center, back)], center


def _inventory(answer, context):
    """Decode centimeter measurements and registered identities once for the full world."""
    registry = {e["id"]: e for e in context.get("identities", [])}
    scene_desc_by_id = {}
    for ref in answer.get("refs", ()):
        if len(ref) == 3 and isinstance(ref[0], str) and isinstance(ref[2], str) and ref[2].strip():
            scene_desc_by_id.setdefault(ref[0], ref[2].strip())
    scenes = []
    for r in answer["scenes"]:
        bounds = [v / 100 for v in _numbers(r["bounds"], 6, "Use centimeters for scene bounds.")]
        desc = scene_desc_by_id.get(r["id"]) or f"{r['id']}; outer bounds estimated from visible landmarks."
        scenes.append(
            [
                r["id"],
                "in" if r["interior"] else "out",
                desc,
                r["frame"],
                *bounds,
            ]
        )
    rows, objects = [], {}
    coerced_people = set()
    for row in answer["entities"]:
        _require(len(row) in (11, 12, 13), "Asset row must have 11 values plus optional a,b.")
        eid, idx, template, f, *values = row
        _require(
            type(idx) is int and 0 <= idx < len(scenes) and isinstance(eid, str),
            "Invalid scene index or identity.",
        )
        _require(template in TYPES, "Unknown asset template.")
        x, y, z, w, h, d, yaw, *params = _numbers(
            values, len(values), "Asset position and dimensions must be centimeters."
        )
        # The person rig is authored upright. Some visual replies give standing height first.
        if template == "person" and w > 110 and w > 2 * max(h, d) and 0.55 * d < h < 2.2 * d:
            w, h = h, w
        a, b = (params + [0, 0])[:2]
        entry = registry.get(eid, {})
        kind = entry.get(
            "kind",
            "person"
            if template == "person"
            else "prop"
            if template in ("custom", "lamp", "case", "dial", "car", "truck", "boat")
            else "architecture",
        )
        if kind == "person" and template != "person":
            template = "person"
            coerced_people.add(eid)
        _require(
            kind != "person" or template == "person",
            "Every observed person uses one whole figure.",
        )
        color = ""
        name = entry.get("prompt_name") or eid.replace("_", " ").replace("-", " ").title()
        obj = [
            eid,
            scenes[idx][0],
            kind,
            template,
            name,
            color,
            x / 100,
            y / 100,
            z / 100,
            w / 100,
            h / 100,
            d / 100,
            yaw,
            f,
            a,
            b,
        ]
        previous = objects.get(eid)
        if previous:
            _require(previous[1:4] == obj[1:4], "Conflicting scene or asset type for one ID.")
            if previous[13] <= f:
                rows[rows.index(previous)] = obj
            else:
                continue
        else:
            rows.append(obj)
        objects[eid] = obj
    parts = []
    for row in answer["parts"]:
        if row[0] in coerced_people:
            continue
        _require(len(row) in (10, 13), "Invalid custom part width.")
        parts.append(
            [
                *row[:4],
                *[v / 100 for v in _numbers(row[4:10], 6, "Use centimeters for part data.")],
                *row[10:],
            ]
        )
    return {**answer, "scenes": scenes, "entities": rows, "parts": parts}
