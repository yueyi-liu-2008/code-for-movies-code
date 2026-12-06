"""Reconcile a staged carrier's load surface with an independently modeled acting floor."""

import copy
import math

from .block_agent import _sample
from .extend_agent import _floor


def _local(point, origin, yaw):
    x, y, z = [a - b for a, b in zip(point, origin)]
    c, s = math.cos(yaw), math.sin(yaw)
    return [c*x - s*z, y, s*x + c*z]


def _flat(part):
    return not part["parent_id"] and not any(abs(r) > .001 for r in part["rotation"])


def _on_floor(position, floor):
    x, y, z, width, _, depth = floor
    return (abs(position[1]-y) < .12 and abs(position[0]-x) <= width/2+.02
            and abs(position[2]-z) <= depth/2+.02)


def _surface(entity, feet, height):
    """A wide solid crossing a person's body, with an actual near-horizontal cap beneath their XZ."""
    candidates = []
    for part in entity["parts"]:
        if not _flat(part):
            continue
        w, h, d = part["size"]
        if min(w, d) < 1.3*height or h < .15*height:
            continue
        x, y, z = part["position"]
        dx, dz = (feet[0]-x)/w, (feet[2]-z)/d
        shape = part["shape"]
        if isinstance(shape, dict) and "profile" in shape:
            rim, rx, rz, shift = shape["profile"][-1]
            if min(rx, rz) <= 0 or (dx/rx)**2 + ((dz-shift)/rz)**2 >= .99:
                continue
            top = y+h*rim
        elif shape == "box" and abs(dx) < .499 and abs(dz) < .499:
            top = y+.5*h
        else:
            continue
        drop = top-feet[1]
        if y-.5*h <= feet[1]+.10 and .18*height < drop <= 1.2*height:
            candidates.append((w*d, part["id"], drop))
    return max(candidates, default=None)


def _clear_side(entity, actors, floor, overhead, padding):
    """Make a real opening in a long side wall intersecting the acting area; keep its ends and lintel."""
    adjusted = []
    parts = []
    parents = {p["parent_id"] for p in entity["parts"]}
    existing = {p["id"] for p in entity["parts"]}
    for part in entity["parts"]:
        pos, size = part["position"], part["size"]
        axis = 0 if size[0] >= size[2] else 2
        across = 2-axis
        y0, y1 = pos[1]-size[1]/2, pos[1]+size[1]/2
        low, high = pos[axis]-size[axis]/2, pos[axis]+size[axis]/2
        overlaps = [p for p in actors if abs(p[across]-pos[across]) <= size[across]/2+.15
                    and low < p[axis] < high]
        if (not overlaps or not _flat(part) or part["shape"] != "box" or part["id"] in parents
                or size[axis] < max(3., 3*size[across]) or y1 <= floor+.18 or y0 >= overhead
                or y0 < floor-.3):
            parts.append(part)
            continue
        near = max(low, min(p[axis] for p in overlaps)-padding)
        far = min(high, max(p[axis] for p in overlaps)+padding)
        # A free-standing, short obstacle cannot be decoded as the side of a supporting structure.
        if far-near > size[axis]*.75:
            parts.append(part)
            continue
        pieces = [(low, near, y0, y1), (far, high, y0, y1),
                  (near, far, y0, max(y0, floor)), (near, far, min(y1, overhead), y1)]
        pieces = sorted((a for a in pieces if a[1]-a[0] > .03 and a[3]-a[2] > .03),
                        key=lambda a: (a[1]-a[0])*(a[3]-a[2]), reverse=True)
        for i, (a, b, bottom, top) in enumerate(pieces):
            item = copy.deepcopy(part)
            if i:
                suffix = i
                while f"{part['id']}_opening_{suffix}" in existing:
                    suffix += 1
                item["id"] = f"{part['id']}_opening_{suffix}"
                existing.add(item["id"])
            item["position"][axis], item["size"][axis] = (a+b)/2, b-a
            item["position"][1], item["size"][1] = (bottom+top)/2, top-bottom
            parts.append(item)
        adjusted.append({"part": part["id"], "span_local_m": [near, far],
                         "clear_above_local_y_m": overhead})
    by_id = {item["id"]: item for item in parts}
    entity["parts"] = [by_id.pop(p["id"]) for p in entity["parts"] if p["id"] in by_id]
    entity["parts"].extend(by_id.values())
    return adjusted


def repair_geometry(staging, plan, *, iteration=0):
    """Copy and repair physically intersecting geometry. Never move the action, rail, or camera."""
    work, result = copy.deepcopy(staging), copy.deepcopy(plan)
    entities = {e["id"]: e for e in work["entities"]}
    done, notes = set(), []
    for shot in result["shots"]:
        sid = shot["scene_id"]
        adjacent = {edge["from_scene"] if edge["to_scene"]==sid else edge["to_scene"]
                    for edge in work.get("connections", ())
                    if edge["kind"] in {"shared_exterior", "passage"} and sid in (edge["from_scene"],edge["to_scene"])}
        measured = _floor(work, sid)
        if not adjacent or not measured:
            continue
        floor = measured[2]
        tracks = {t["entity_id"]: t["keys"] for t in shot["tracks"]}
        cast = set(shot.get("identity_ids", ())) | tracks.keys()
        people = [entities[i] for i in cast if i in entities and entities[i]["kind"]=="person"]
        if len(people) < 2:
            continue
        for eid, keys in tracks.items():
            carrier = entities[eid]
            if (eid in done or carrier["kind"]!="prop" or carrier["scene_id"] not in adjacent
                    or min(carrier["size"][0], carrier["size"][2]) < 3):
                continue
            origin, yaw = _sample(keys, shot["start_frame"])
            if any(math.dist(k["position"], origin) > .05 or abs(k["yaw"]-yaw) > .01 for k in keys):
                continue
            occupants = []
            for actor in people:
                poses = tracks.get(actor["id"], [actor])
                if actor["scene_id"] != sid:
                    continue
                occupants += [(actor, p["position"]) for p in poses if _on_floor(p["position"], floor)]
            collisions = [(cap, actor) for actor, pos in occupants
                          if (cap := _surface(carrier, _local(pos, origin, yaw), actor["size"][1]))]
            if not collisions:
                continue
            cap, actor = max(collisions, key=lambda pair: pair[0][0])
            _, surface_id, drop = cap
            # This is a correction to blocking height where the carrier reaches this floor.
            # Keep its measured base pose intact in other regions and clips.
            corrected_root = list(origin)
            corrected_root[1] -= drop
            for other in result["shots"]:
                if other["scene_id"] != sid:
                    continue
                for track in other["tracks"]:
                    if track["entity_id"] == eid and all(
                            math.dist(k["position"], origin) < .06 for k in track["keys"]):
                        for key in track["keys"]:
                            key["position"][1] -= drop
            local_actors = [_local(pos, corrected_root, yaw) for _, pos in occupants]
            local_floor = floor[1]-corrected_root[1]
            actor_height = max(a["size"][1] for a, _ in occupants)
            cleared = _clear_side(carrier, local_actors, local_floor, local_floor+actor_height+.42,
                                  max(actor_height, .85)*(1.05+.25*min(iteration, 3)))
            notes.append({"entity": eid, "acting_region": sid, "occupant": actor["id"],
                          "support_part": surface_id, "lowered_root_m": round(drop, 4),
                          "floor_y_m": floor[1], "side_openings": cleared})
            done.add(eid)
    if done and "setup" in result:
        updates = {e["id"]: e for e in result["setup"]["entities"]}
        for note in notes:
            if note["side_openings"]:
                updates[note["entity"]] = copy.deepcopy(entities[note["entity"]])
        result["setup"]["entities"] = list(updates.values())
    return work, result, notes
