"""Extend an established editable world from compact metric set measurements."""

import copy
import json
import math
from pathlib import Path

from .bootstrap_agent import TYPES, _add, _furniture, _shell, _wheel_cylinder, part_shape, available_forms
from .pipeline import InvalidModelData, assert_pure_geometry_payload, overlay, valid_world
from .rebuild_delta import _blocked, _blocking_boxes
from .structure_geometry import normalize_granularity, refine_structures


def _require(ok, message):
    if not ok:
        raise InvalidModelData("Set extension: " + message)


def _numbers(row, n):
    _require(
        len(row) == n and all(type(x) in (float, int) and math.isfinite(x) for x in row),
        "Expected finite metric coordinates.",
    )
    return list(row)


def _floor(world, sid):
    candidates = []
    for e in world["entities"]:
        if e["scene_id"] != sid or e["kind"] != "architecture" or abs(e["yaw"]) > 0.001:
            continue
        for p in e["parts"]:
            if (
                p["shape"] != "box"
                or p["parent_id"]
                or any(abs(t) > 0.001 for t in p["rotation"])
                or min(p["size"][0], p["size"][2]) < max(1.5, 7 * p["size"][1])
            ):
                continue
            pos = [i + j for i, j in zip(e["position"], p["position"])]
            candidates.append((p["size"][0] * p["size"][2], e, p, pos))
    if candidates:
        _, e, p, pos = max(candidates, key=lambda c: c[0])
        return e, p, [pos[0], pos[1] + p["size"][1] / 2, pos[2], p["size"][0], e["size"][1], p["size"][2]]


def _schema(scene_ids):
    st, num = {"type": "string"}, {"type": "number"}
    row = {"type": "array", "items": {"anyOf": [st, num]}}
    arr = lambda item: {"type": "array", "items": item}
    region = {
        "id": {"type": "string", "enum": sorted(scene_ids)},
        "kind": {"type": "string", "enum": ["room", "ground", "arcade"]},
        **{k: num for k in ("x_cm", "floor_y_cm", "z_cm", "width_cm", "height_cm", "depth_cm")},
    }
    props = {
        "regions": arr(
            {
                "type": "object",
                "properties": region,
                "required": list(region),
                "additionalProperties": False,
            }
        ),
        "links": arr(row),
        "openings": arr(st),
        "assets": arr(row),
        "parts": arr(row),
        "description": st,
    }
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _asset(eid, sid, kind, dims, position, yaw, parts, entry=None, *, structure_type=None, granularity=None):
    entry = entry or {}
    obj = {
        "id": eid,
        "scene_id": sid,
        "kind": kind,
        "label": entry.get("prompt_name") or eid.replace("_", " "),
        "position": position,
        "size": dims,
        "yaw": yaw,
        "parts": parts,
    }
    if structure_type:
        obj["structure_type"] = structure_type
    if granularity:
        obj["granularity"] = granularity
    return obj


def _wall_side(bounds, position):
    x, _, z, w, _, d = bounds
    return min(
        ("x-", "x+", "z-", "z+"),
        key=lambda s: abs(
            position[0 if s[0] == "x" else 2]
            - ((x if s[0] == "x" else z) + (-1 if s[1] == "-" else 1) * (w if s[0] == "x" else d) / 2)
        ),
    )


def _snap(bounds, side, position, preserve_opposite):
    """Move the boundary to the actual threshold, preserving a measured floor's opposite boundary."""
    axis, span = (0, 3) if side[0] == "x" else (2, 5)
    sign = -1 if side[1] == "-" else 1
    old = bounds[axis] - sign * bounds[span] / 2
    if preserve_opposite:
        _require(sign * (position[axis] - old) > 0.25, "Passage lies outside the old room.")
        bounds[axis] = (position[axis] + old) / 2
        bounds[span] = abs(position[axis] - old)
    else:
        bounds[axis] = position[axis] - sign * bounds[span] / 2
        other = 2 - axis
        half = bounds[5 if other == 2 else 3] / 2
        bounds[other] = min(position[other] + half - 0.5, max(position[other] - half + 0.5, bounds[other]))
        bounds[1] = position[1]


def _opened(door):
    """Open only the editable leaf group around its hinge and retain the fixed frame and detail."""
    part = next(
        (p for p in door["parts"] if p["id"].lower() in ("leaf", "door_leaf", "door_panel", "panel")), None
    )
    if not part or abs(math.sin(part["rotation"][1])) > 0.80:
        return None
    _require(not part["parent_id"], "Cannot infer the local hinge of a nested door leaf.")
    leaf = copy.deepcopy(part)
    half = leaf["size"][0] / 2
    old = leaf["rotation"][1]
    angle = math.copysign(math.pi / 2, old or 1)
    leaf["position"][0] += half * (math.cos(angle) - math.cos(old))
    leaf["position"][2] -= half * (math.sin(angle) - math.sin(old))
    leaf["rotation"][1] = angle
    return {**door, "parts": [leaf]}


def _arcade(shell, exterior_side, *, granularity="medium"):
    w, h, d = shell["size"]
    across = 0 if exterior_side[0] == "x" else 2
    length = d if across == 0 else w
    n = min(24, max(3, math.ceil(length / 2.3) + 1))
    sign = -1 if exterior_side[1] == "-" else 1
    t = min(0.26, 0.08 * min(w, d))
    _add(shell["parts"], "eaves", "box", (0, h, 0), (w + 0.18, 0.14, d + 0.18))
    for i in range(n):
        xyz = [0, h / 2, 0]
        xyz[across] = sign * ((w if across == 0 else d) / 2 - t / 2)
        xyz[2 - across] = (i / (n - 1) - 0.5) * (length - t)
        _add(shell["parts"], f"outer_pillar_{i + 1}", "box", xyz, (t, h, t))
    shell["structure_type"] = "arcade"
    shell["granularity"] = normalize_granularity(granularity)
    from .environment_detail import refine_environment
    shell["parts"] = refine_environment(shell, granularity=shell["granularity"])["parts"]


def _subtract(rect, cover):
    left, bottom, right, top = rect
    x0, y0, x1, y1 = max(left, cover[0]), max(bottom, cover[1]), min(right, cover[2]), min(top, cover[3])
    if x1 - x0 < 0.001 or y1 - y0 < 0.001:
        return [rect]
    pieces = [(left, bottom, x0, top), (x1, bottom, right, top), (x0, bottom, x1, y0), (x0, y1, x1, top)]
    return [r for r in pieces if r[2] - r[0] > 0.001 and r[3] - r[1] > 0.001]


def _retain_walls(shell, enclosure, previous):
    """Complete an observed partial shell with infill only, retaining old mapped masonry."""
    if not enclosure or not previous:
        return
    old, _, _ = previous
    parts = {p["id"]: p for p in shell["parts"]}
    used = set()
    for face in enclosure["walls"]:
        original = face[:]
        face.clear()
        for ref in original:
            part = parts.pop(ref["part_id"])
            axis = 0 if part["size"][0] > part["size"][2] else 2
            normal = 2 - axis
            center = [i + j for i, j in zip(shell["position"], part["position"])]

            def rect(c, s, axis=axis):
                return (c[axis] - s[axis] / 2, c[1] - s[1] / 2, c[axis] + s[axis] / 2, c[1] + s[1] / 2)

            fragments = [rect(center, part["size"])]
            for other in old["parts"]:
                os = other["size"]
                if (
                    other["shape"] != "box"
                    or other["parent_id"]
                    or any(abs(v) > 0.001 for v in other["rotation"])
                    or os[normal] > 0.35
                    or os[normal] >= os[axis]
                    or other["id"] == previous[1]["id"]
                ):
                    continue
                oc = [i + j for i, j in zip(old["position"], other["position"])]
                if abs(oc[normal] - center[normal]) > 0.5 * (os[normal] + part["size"][normal]) + 0.025:
                    continue
                remainder = [piece for original in fragments for piece in _subtract(original, rect(oc, os))]
                if remainder != fragments and other["id"] not in used:
                    face.append({"entity_id": old["id"], "part_id": other["id"]})
                    used.add(other["id"])
                fragments = remainder
            for n, (u0, v0, u1, v1) in enumerate(fragments):
                clone = copy.deepcopy(part)
                if n:
                    clone["id"] += f"_infill_{n}"
                clone["position"][axis] = (u0 + u1) / 2 - shell["position"][axis]
                clone["position"][1] = (v0 + v1) / 2 - shell["position"][1]
                clone["size"][axis], clone["size"][1] = u1 - u0, v1 - v0
                parts[clone["id"]] = clone
                face.append({"entity_id": shell["id"], "part_id": clone["id"]})
    shell["parts"] = list(parts.values())


def _cut_known_wall(world, setup, link):
    """Cut an established rectangular wall when a new passage joins a previously closed room."""
    anchor = next(e for e in world["entities"] if e["id"] == link["anchor_entity_id"])
    by_id = {e["id"]: e for e in world["entities"]}
    y = anchor["position"][1]
    width, height, _ = anchor["size"]
    for scene in world["scenes"]:
        enc = scene.get("enclosure")
        if scene["id"] not in (link["from_scene"], link["to_scene"]) or not enc:
            continue
        changed = copy.deepcopy(scene)
        dirty = False
        for side in changed["enclosure"]["walls"]:
            for ref in side[:]:
                owner = by_id[ref["entity_id"]]
                part = next(p for p in owner["parts"] if p["id"] == ref["part_id"])
                if (
                    abs(owner["yaw"]) > 0.001
                    or part["shape"] != "box"
                    or part["parent_id"]
                    or any(abs(v) > 0.001 for v in part["rotation"])
                    or any(child["parent_id"] == part["id"] for child in owner["parts"])
                ):
                    continue
                c = [a + b for a, b in zip(owner["position"], part["position"])]
                dims = part["size"]
                axis = 0 if dims[0] > dims[2] else 2
                n = 2 - axis
                if dims[n] > 0.40 or abs(anchor["position"][n] - c[n]) > 0.25 + dims[n] / 2:
                    continue
                tangent = anchor["position"][axis]
                rect = (
                    c[axis] - dims[axis] / 2,
                    c[1] - dims[1] / 2,
                    c[axis] + dims[axis] / 2,
                    c[1] + dims[1] / 2,
                )
                remainders = _subtract(rect, (tangent - width / 2, y, tangent + width / 2, y + height))
                if remainders == [rect]:
                    continue
                # An entire existing part cannot be removed by an additive overlay.
                if not remainders:
                    continue
                pieces = []
                for i, (u0, v0, u1, v1) in enumerate(remainders):
                    clone = copy.deepcopy(part)
                    if i:
                        clone["id"] += "_opening_" + str(i)
                        side.append({"entity_id": owner["id"], "part_id": clone["id"]})
                    clone["position"][axis] = (u0 + u1) / 2 - owner["position"][axis]
                    clone["position"][1] = (v0 + v1) / 2 - owner["position"][1]
                    clone["size"][axis], clone["size"][1] = u1 - u0, v1 - v0
                    pieces.append(clone)
                setup["entities"].append({**owner, "parts": pieces})
                dirty = True
        if dirty:
            setup["scenes"].append(changed)


def _open_ray(world, link):
    anchor = next(e for e in world["entities"] if e["id"] == link["anchor_entity_id"])
    scenes = {link["from_scene"], link["to_scene"]}
    boxes = _blocking_boxes(e for e in world["entities"] if e["scene_id"] in scenes)
    cx, y, cz = anchor["position"]
    cs, sn = math.cos(anchor["yaw"]), math.sin(anchor["yaw"])
    for lateral in (-0.19, 0, 0.19):
        for h in (0.32, 0.92, 1.60):
            x, z = cx + cs * lateral, cz - sn * lateral
            if _blocked(
                [x - sn * 0.28, y + h, z - cs * 0.28], [x + sn * 0.28, y + h, z + cs * 0.28], boxes
            ):
                return False
    return True


def _shared_exteriors(world, shots=()):
    """Find common viewing space at open boundaries without declaring a walkable passage."""
    groups = {scene["id"]: {scene["id"]} for scene in world["scenes"]}
    subjects = {e["id"]: e["scene_id"] for e in world["entities"] if e["kind"] in ("person", "prop")}
    shared_cast = {frozenset((shot["scene_id"], subjects[eid])) for shot in shots
                   for eid in shot.get("identity_ids", []) if eid in subjects}

    def join(left, right):
        members = groups[left] | groups[right]
        for member in members:
            groups[member] = members

    for link in world.get("connections", ()):
        join(link["from_scene"], link["to_scene"])
    floors = []
    links = []
    for scene in world["scenes"]:
        if scene.get("enclosure", True) is not None:
            continue
        sid = scene["id"]
        measured = _floor(world, sid)
        if not measured:
            continue
        x, y, z, w, _, d = measured[2]
        bounds = (x-w/2, x+w/2, z-d/2, z+d/2, y)
        for other, prior in floors:
            if other in groups[sid] or abs(prior[4] - y) > .6:
                continue
            x0, x1 = max(bounds[0], prior[0]), min(bounds[1], prior[1])
            z0, z1 = max(bounds[2], prior[2]), min(bounds[3], prior[3])
            spans = [x1-x0, z1-z0]
            gap = -min(spans)
            if max(spans) < .5 or gap > .6:
                continue
            point = [(x0+x1)/2, max(y, prior[4]), (z0+z1)/2]
            description = "Open regions meet at their modeled ground footprints."
            if gap > .011:
                if frozenset((sid, other)) not in shared_cast:
                    continue
                # A shot sees a subject across a narrow gap. Check the eye-level line through
                # the nearest edges and retain both footprints and any barriers exactly as built.
                start = [point[0], point[1] + 1.55, point[2]]
                end = start[:]
                axis = 0 if spans[0] < spans[1] else 2
                start[axis] -= gap / 2 + .3
                end[axis] += gap / 2 + .3
                boxes = _blocking_boxes((e for e in world["entities"] if e["scene_id"] in (sid, other)),
                                        kinds=("architecture", "prop"))
                if _blocked(start, end, boxes):
                    continue
                description = f"Shared sightline across a {gap:.2f} m gap between open edges."
            links.append({"id": f"{other}__{sid}", "from_scene": other, "to_scene": sid,
                          "kind": "shared_exterior", "anchor_entity_id": None,
                          "position": point, "description": description})
            join(other, sid)
        floors.append((sid,bounds))
    return links


def _compile(draft, context):
    assert_pure_geometry_payload(draft, label="extend-world draft")
    world = context["world"]
    try:
        granularity = normalize_granularity(context.get("granularity") or world.get("granularity") or "medium")
    except ValueError as exc:
        raise InvalidModelData(str(exc)) from exc
    known = {e["id"]: e for e in world["entities"]}
    existing = {s["id"]: s for s in world["scenes"]}
    registry = {e["id"]: e for e in context.get("identities", ())}
    setup = {"scenes": [], "entities": [], "connections": []}
    regions = {}
    floors = {}
    for row in draft["regions"]:
        sid, typ = row["id"], row["kind"]
        vals = [row[k] for k in ("x_cm", "floor_y_cm", "z_cm", "width_cm", "height_cm", "depth_cm")]
        if sid in existing and "enclosure" in existing[sid]:
            continue
        bounds = [x / 100 for x in _numbers(vals, 6)]
        if typ == "ground" and bounds[4] == 0:
            bounds[4] = 0.3  # A surface has no visible roof height.
        floors[sid] = _floor(world, sid)
        if floors[sid]:
            bounds = floors[sid][2][:]
        _require(
            min(bounds[3:]) > 0.25, f"Region {sid} needs positive centimeter dimensions, got {vals[3:]}."
        )
        _require(sid not in regions, f"Duplicate region {sid}.")
        regions[sid] = (typ, bounds)
    for sid in {s["scene_id"] for s in context["segment"]["shots"]} | set(existing):
        _require(sid in regions or sid in existing and "enclosure" in existing[sid], "Missing room " + sid)
    apertures = {eid: known[eid] for eid in draft["openings"] if eid in known}
    for eid, e in known.items():
        if e["kind"] == "architecture" and ("window" in eid.lower() or "窗" in eid):
            apertures[eid] = e
    required_landmarks = {m["id"] for m in context.get("missing_landmarks", ())}
    for r in draft["assets"]:
        _require(len(r) == 12, "Invalid asset row.")
        eid, sid, t, *values = r
        if eid in known and known[eid]["parts"]:
            continue
        _require(t in TYPES, f"Unsupported asset form {t!r}.")
        x, y, z, w, h, d, yaw, a, b = _numbers(values, 9)
        dims = [v / 100 for v in (w, h, d)]
        position, orientation = [x / 100, y / 100, z / 100], math.radians(yaw)
        if eid in known:
            seed = known[eid]
            dims, position, orientation, sid = seed["size"], seed["position"], seed["yaw"], seed["scene_id"]
        _require(min(dims) > 0, "An asset needs positive dimensions.")
        reg = registry.get(eid, {})
        kind = reg.get(
            "kind",
            "person"
            if t == "person"
            else "architecture"
            if t in ("table", "cabinet", "shelf", "board", "window", "door", "building", "bridge", "stairs", "terrain")
            else "prop",
        )
        if eid in required_landmarks and not reg:
            kind = "architecture"
        stype = "humanoid" if t == "person" else (t if t != "custom" else None)
        obj = _asset(
            eid,
            sid,
            kind,
            dims,
            position,
            orientation,
            _furniture(t, dims, a, b),
            reg,
            structure_type=stype,
            granularity=granularity,
        )
        for p in (p for p in draft["parts"] if p and p[0] == eid):
            _require(len(p) in (10, 13), "Invalid editable part.")
            _require(isinstance(p[1], str) and p[1] and isinstance(p[2], str), "Invalid editable part IDs.")
            shape = part_shape(p[3])
            coords = [v / 100 for v in _numbers(p[4:10], 6)]
            _require(min(coords[3:]) > 0, "Part needs positive dimensions.")
            size = coords[3:]
            rotation = [math.radians(ang) for ang in _numbers(p[10:13], 3)] if len(p) == 13 else [0, 0, 0]
            if shape == "cylinder" and len(p) == 10:
                size, rotation = _wheel_cylinder(p[1], size)
            _add(obj["parts"], p[1], shape, coords[:3], size, p[2] or None, rotation)
            if shape == "cylinder" and len(p) == 13 and any(
                    name in p[1].lower() for name in ("wheel", "tyre", "tire", "车轮", "轮胎", "前轮", "后轮")):
                obj["parts"][-1]["authored_axis"] = True
        setup["entities"].append(obj)
        if t in ("window", "door"):
            apertures[eid] = obj
    valid_link_scenes = set(regions) | set(existing)
    known_links = {frozenset((l["from_scene"], l["to_scene"])) for l in world.get("connections", ())}
    outside = {}
    for row in draft["links"]:
        _require(len(row) == 5, "Invalid connection row.")
        a, b, aid, side, fraction = row
        _require(
            a in valid_link_scenes and b in valid_link_scenes and a != b,
            "Links must connect two distinct modeled scenes in regions.",
        )
        pair = frozenset((a, b))
        if pair in known_links:
            continue
        known_links.add(pair)
        link = {
            "id": f"{a}__{b}",
            "from_scene": a,
            "to_scene": b,
            "kind": "offscreen_route",
            "position": None,
            "anchor_entity_id": None,
            "description": "Separate locations linked by the story.",
        }
        if side != "remote":
            _require(side in ("x-", "x+", "z-", "z+") and aid, "Invalid passage side or anchor.")
            fb = regions[a][1] if a in regions else (_floor(world, a) or [None, None, None])[2]
            _require(fb is not None, "A traversed scene needs a measured floor.")
            if aid not in known:
                same_wall = [
                    e
                    for e in known.values()
                    if e["scene_id"] == a
                    and e["kind"] == "architecture"
                    and ("door" in e["id"].lower() or "门" in e["id"])
                    and any(p["id"].lower() in ("leaf", "door_leaf", "door_panel") for p in e["parts"])
                    and _wall_side(fb, e["position"]) == side
                ]
                if len(same_wall) == 1:
                    aid = same_wall[0]["id"]
            if aid in known:
                anchor = known[aid]
                _require(
                    anchor["kind"] == "architecture" and anchor["scene_id"] in pair,
                    "Invalid existing door.",
                )
                side = _wall_side(fb, anchor["position"])
                adjustment = _opened(anchor)
                if adjustment:
                    setup["entities"].append(adjustment)
            else:
                _require(
                    type(fraction) in (float, int) and 0 <= fraction <= 1,
                    "Position the new doorway along its wall.",
                )
                axis = 0 if side[0] == "x" else 2
                pos = fb[:3]
                pos[axis] += (-1 if side[1] == "-" else 1) * fb[3 if axis == 0 else 5] / 2
                pos[2 - axis] += (fraction - 0.5) * max(0, fb[5 if axis == 0 else 3] - 1.1)
                dims = [0.94, 2.15, 0.15]
                anchor = _asset(
                    aid,
                    a,
                    "architecture",
                    dims,
                    pos,
                    math.pi / 2 if axis == 0 else 0,
                    _furniture("door", dims, 90, 0),
                )
                setup["entities"].append(anchor)
            link.update(
                kind="passage",
                position=anchor["position"],
                anchor_entity_id=aid,
                description="Shared traversable doorway.",
            )
            apertures[aid] = anchor
            if a in regions:
                _snap(regions[a][1], side, anchor["position"], bool(floors[a]))
                outside[a] = ("x" if side[0] == "x" else "z") + ("+" if side[1] == "-" else "-")
            if b in regions:
                reverse = side[0] + ("+" if side[1] == "-" else "-")
                _snap(regions[b][1], reverse, anchor["position"], bool(floors[b]))
                outside[b] = side
        setup["connections"].append(link)
    for sid, (typ, bounds) in regions.items():
        adjacent = {
            k
            for l in setup["connections"]
            if sid in (l["from_scene"], l["to_scene"])
            for k in [l["anchor_entity_id"]]
            if k
        }
        doors = [
            copy.deepcopy(e) for e in apertures.values() if e["scene_id"] == sid or e["id"] in adjacent
        ]
        shell, enc = _shell(sid, bounds, doors, typ == "room", granularity=granularity)
        shell["id"] = sid + "_extension_shell"
        if enc:
            for face in (enc["floor"], enc["ceiling"], *enc["walls"]):
                for ref in face:
                    ref["entity_id"] = shell["id"]
        if floors[sid]:
            _retain_walls(shell, enc, floors[sid])
            prev, p, _ = floors[sid]
            shell["parts"] = [part for part in shell["parts"] if part["id"] != "floor"]
            if enc:
                enc["floor"] = [{"entity_id": prev["id"], "part_id": p["id"]}]
        if typ == "arcade":
            _arcade(shell, outside.get(sid, "x+" if bounds[5] > bounds[3] else "z+"), granularity=granularity)
        if shell["parts"]:
            setup["entities"].append(shell)
        setup["scenes"].append(
            {
                "id": sid,
                "description": existing.get(sid, {}).get("description") or draft["description"],
                "enclosure": enc,
            }
        )
    all_scenes = list({s["id"]: s for s in [*world.get("scenes", ()), *setup["scenes"]]}.values())
    all_connections = [*world.get("connections", ()), *setup["connections"]]
    refined_setup = refine_structures(
        {"scenes": all_scenes, "entities": setup["entities"], "connections": all_connections, "granularity": granularity},
        granularity=granularity,
        shots=context["segment"]["shots"],
    )
    setup = {**setup, "entities": refined_setup["entities"]}
    combined = overlay(world, setup, identities=context.get("identities", ()))
    exterior_links = _shared_exteriors(combined, context["segment"]["shots"])
    setup["connections"].extend(exterior_links)
    combined["connections"].extend(exterior_links)
    combined = valid_world(combined, connected=True)
    modeled = {e["id"]: e for e in combined["entities"]}
    for mark in context.get("missing_landmarks", ()):
        obj = modeled.get(mark["id"])
        _require(
            obj and obj["scene_id"] == mark["scene_id"] and obj["parts"],
            "Build required landmark " + mark["id"] + " in " + mark["scene_id"] + ".",
        )
    for link in setup["connections"]:
        if link["kind"] == "passage":
            if not _open_ray(combined, link):
                _cut_known_wall(combined, setup, link)
                combined = valid_world(
                    overlay(world, setup, identities=context.get("identities", ())), connected=True
                )
    return setup


def extend(agent, context, images, request=""):
    world = context["world"]
    openings = []
    known = {e["id"] for e in world["entities"] if e["parts"]}
    for e in world["entities"]:
        if e["kind"] != "architecture":
            continue
        w, h, d = e["size"]
        if (max(w, d) > 0.55 and min(w, d) < 0.3 and h > 1.0) or any(
            v in e["id"].lower() for v in ("door", "window", "portal", "门", "窗")
        ):
            openings.append([e["id"], e["scene_id"], *[round(n * 100) for n in e["position"] + e["size"]]])
    regions = []
    for s in world["scenes"]:
        measured = _floor(world, s["id"])
        regions.append(
            [
                s["id"],
                "known" if "enclosure" in s else "complete the shell",
                [round(v * 100) for v in measured[2]] if measured else [],
            ]
        )
    payload = {
        "shots": [[s["scene_id"], s["description"]] for s in context["segment"]["shots"]],
        "regions_xyzWHD": regions,
        "openings_xyzWHD": openings,
        "already_built": sorted(known - {e[0] for e in openings}),
    }
    if world.get("connections"):
        payload["links"] = [
            [l["from_scene"], l["to_scene"], l["anchor_entity_id"]] for l in world["connections"]
        ]
    scripted = {eid for shot in context["segment"]["shots"] for eid in shot.get("identity_ids", ())}
    missing = [
        [e["id"], e["kind"], e.get("prompt_name") or e.get("label") or e["id"]]
        for e in context.get("identities", ())
        if e["id"] not in known and (not scripted or e["id"] in scripted)
    ]
    if context.get("missing_landmarks"):
        payload["required_new_landmarks"] = [
            [m["id"], m["scene_id"], m["description"]] for m in context["missing_landmarks"]
        ]
    payload["available_forms"] = available_forms(
        context.get("story", "") + " " +
        " ".join(s["description"] for s in context["segment"]["shots"]) + " " +
        " ".join(str(value) for row in missing for value in row), context.get("identities", ()))
    if context.get("story"):
        payload["full_story"] = " ".join(str(context["story"]).split())
    if missing:
        payload["registered"] = missing
    if request or context.get("validation_error"):
        payload["repair"] = request or context["validation_error"]
    instructions = (Path(__file__).with_name("instructions") / "build.md").read_text()
    allowed = {s["id"] for s in world["scenes"]} | {s["scene_id"] for s in context["segment"]["shots"]}
    schema = _schema(allowed)
    # Resume a complete measurement made before the setup description was added to this request.
    if context.get("_geometry_checkpoint") and hasattr(agent, "metrics_path"):
        from . import model_budget
        folder = model_budget.directory(agent)
        if (folder / "model-responses").is_dir():
            previous = instructions + "\n" + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            key = model_budget.request_key("extend-world", previous, schema, images[:1], "low", [])
            saved = model_budget.replay(folder, "extend-world", key)
            if saved is not None:
                try:
                    return _compile(saved, context)
                except InvalidModelData:
                    pass
    # Story planning stores the setting and spatial relationships before the individual shot text.
    setting = context["segment"].get("prompt", "")
    for _, description in payload["shots"]:
        setting = setting.replace(description, "")
    if setting.strip():
        payload["scripted_setting"] = " ".join(setting.split())
    views = [[r.get("target_id"), r.get("frame"), r["view"]] for r in context.get("reference_candidates", ())
             if r.get("target_id") and r.get("view")]
    if views:
        payload["observed_views"] = views
    anchors = [[e["id"], e["scene_id"], *[round(v*100) for v in e["position"] + e["size"]]]
               for e in world["entities"] if e["id"] in scripted and e["kind"] != "person"]
    if anchors:
        payload["existing_subjects_xyzWHD"] = anchors
    opening_ids = {row[0] for row in openings}
    landmarks = [
        [e["id"], e["scene_id"], *[round(v * 100) for v in e["position"] + e["size"]]]
        for e in world["entities"]
        if e["kind"] != "person"
        and e["id"] not in scripted
        and e["id"] not in opening_ids
        and not e["id"].endswith("_shell")
    ]
    if landmarks:
        payload["existing_landmarks_xyzWHD"] = landmarks
    prompt = instructions + "\n" + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return _compile(agent._request("extend-world", prompt, schema, images[:1], "low"), context)
