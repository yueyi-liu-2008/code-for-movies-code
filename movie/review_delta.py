"""Confirm staged spatial changes from footage; retain authoritative meshes on the host."""

import copy

from .pipeline import InvalidModelData, assert_pure_geometry_payload


def proposed_prop(context):
    """Allow one new small, genuinely multipart prop with a submitted mesh and trajectory."""
    known = {e["id"] for e in context["world"]["entities"]}
    unmatched = set(endpoints(context["plan"])) - known
    if len(unmatched) != 1:
        return None
    eid = next(iter(unmatched))
    props = [e for e in context["plan"].get("setup", {}).get("entities", ()) if e["id"] == eid]
    if len(props) != 1:
        return None
    prop = props[0]
    if prop["kind"] == "prop" and 2 <= len(prop["parts"]) <= 8 and max(prop["size"]) <= 1.2:
        return assert_pure_geometry_payload(prop, label="Proposed prop")


def eligible(context):
    known = {e["id"] for e in context["world"]["entities"]}
    if not context.get("has_proxy") or not known or context.get("validation_error"):
        return False
    return set(endpoints(context["plan"])) <= known or proposed_prop(context) is not None


def pose_at(plan, eid, frame):
    shot = next((s for s in reversed(plan["shots"]) if s["start_frame"] <= frame), None)
    track = next((t for t in shot["tracks"] if t["entity_id"] == eid), None) if shot else None
    if not track:
        raise InvalidModelData("The displayed frame is outside the staged prop shot.")
    keys = track["keys"]
    lo = next((k for k in reversed(keys) if k["frame"] <= frame), keys[0])
    hi = next((k for k in keys if k["frame"] >= frame), keys[-1])
    t = 0 if lo["frame"] == hi["frame"] else (frame - lo["frame"]) / (hi["frame"] - lo["frame"])
    return shot["scene_id"], {
        "position": [round(a + (b - a) * t, 5) for a, b in zip(lo["position"], hi["position"])],
        "yaw": lo["yaw"] + (hi["yaw"] - lo["yaw"]) * t,
    }


def endpoints(plan):
    return {
        t["entity_id"]: (shot["scene_id"], t["keys"][-1]) for shot in plan["shots"] for t in shot["tracks"]
    }


def expand(answer, context):
    world = context["world"]
    known = {e["id"]: e for e in world["entities"]}
    ends = list(endpoints(context["plan"]).items())
    scenes = [s["id"] for s in world["scenes"]]
    visible = set(context["evidence"]["sampled_frames"])
    updates, issues, seen = [], [], set()

    def cite(frame):
        if type(frame) is not int or frame not in visible:
            raise InvalidModelData(f"Cite only displayed frames, not {frame}.")

    for row in answer["end"]:
        if len(row) not in (2, 7) or type(row[0]) is not int or not 0 <= row[0] < len(ends):
            raise InvalidModelData("Invalid pose confirmation index or row width.")
        index, frame = row[:2]
        cite(frame)
        eid, (scene, key) = ends[index]
        if eid in seen:
            raise InvalidModelData("Repeated pose confirmation.")
        seen.add(eid)
        proposal = answer.get("confirmed_prop")
        if eid not in known:
            if not proposal or proposal["entity"]["id"] != eid or proposal["frame"] != frame:
                raise InvalidModelData("A proposed prop needs explicit independent image evidence.")
            scene, key = pose_at(context["plan"], eid, frame)
        position, yaw = key["position"], key["yaw"]
        if len(row) == 7:
            if type(row[2]) is not int or not 0 <= row[2] < len(scenes):
                raise InvalidModelData("Invalid observed scene index.")
            scene, position, yaw = scenes[row[2]], row[3:6], row[6]
        if eid in known:
            entity = {**known[eid], "parts": []}
            note = answer["state"]
        else:
            entity = copy.deepcopy(proposal["entity"])
            note = proposal["note"]
        entity.update(scene_id=scene, position=position, yaw=yaw)
        updates.append({"entity": entity, "evidence_frame": frame, "state_note": note})
    moving = {eid for eid, _ in ends}
    for detail in answer["new"]:
        eid = detail["anchor"]
        cite(detail["f"])
        if eid not in known or eid in moving:
            raise InvalidModelData("New fixed details require an existing stationary anchor.")
        part_id = detail["id"]
        if not part_id or part_id in {p["id"] for p in known[eid]["parts"]} or (eid, part_id) in seen:
            raise InvalidModelData("Use detailed review to revise an existing part.")
        seen.add((eid, part_id))
        part = {
            "id": part_id,
            "parent_id": None,
            "shape": detail["shape"],
            "position": detail["xyz"],
            "rotation": [0, 0, 0],
            "size": detail["size"],
        }
        updates.append(
            {
                "entity": {**known[eid], "parts": [part]},
                "evidence_frame": detail["f"],
                "state_note": part_id,
            }
        )
    for item in answer["findings"]:
        cite(item["f"])
        kind = item["k"]
        issues.append(
            {
                "frame": item["f"],
                "description": item["fact"],
                "severity": "minor" if kind == "minor" else "material",
                "retry_kind": "none" if kind in ("minor", "material") else kind,
            }
        )
    for item in answer["refs"]:
        cite(item["frame"])
    return assert_pure_geometry_payload(
        {
            "observed_cuts": answer["cuts"],
            "issues": issues,
            "observations": answer["state"],
            "scene_updates": [],
            "connection_updates": [],
            "entity_updates": updates,
            "reference_candidates": answer["refs"],
        },
        label="review_delta.expand",
    )
