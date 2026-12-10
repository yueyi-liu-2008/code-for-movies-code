"""Drive planning, proxy rendering, H3 generation and visual feedback."""
import copy
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

from .appearance_db import (
    FORBIDDEN_WORLD_APPEARANCE_KEYS,
    build_appearance_db,
    find_forbidden_keys,
    load_run_appearance,
    normalize_legacy_world,
)
from .geometry import PROXY_VERSION, _passage_components, discard_simulation, render_proxy
from .h3 import APIError, SensitiveContentError, SubmissionUncertain
from .media import FPS, evidence, extract, inspect_video, join, save_reference
from .proxy_quality import ProxyQualityError
from .people import appearance_library, modeled_people, modeled_props, prompt_name
from .stage_contracts import (
    AGENT_ROLES,
    FORBIDDEN_RETRIEVE_GEOMETRY_KEYS,
    STAGE_CONTRACTS,
    InvalidModelData,
    assert_pure_geometry_payload,
    role_for_stage,
    validate_retrieval_output,
)

EMPTY_WORLD = {"scenes": [], "entities": []}
PROMPT_VERSION = 9
H3_MAX_PROMPT_CHARS = 7000
ARK_MAX_PROMPT_CHARS = 20000
ARK_RESERVED_CHECKPOINT_CHARS = 2800
COLORS = ("#e03460", "#338bed", "#30b771", "#e9a02b", "#ab55db",
          "#23aab0", "#df5940", "#9cb62d", "#6549e7", "#a4683e")
CRITICAL_RETRY_KINDS = {
    "major_disorder",
    "identity_mismatch",
    "world_distortion",
    "major_collision",
    "proxy_nonadherence",
    "cut_mismatch",
}
ALLOWED_STRING_SHAPES = frozenset({
    "box", "sphere", "cylinder", "capsule", "cone", "dome", "torus",
    "gable", "wedge", "hip", "arch",
    "head_form", "face_form", "jaw_form", "nose_form", "pelvis_form", "torso_form",
    "shirt_form", "apron_bib_form", "apron_skirt_form", "crown_form", "hair_side_form",
    "arm_form", "forearm_form", "palm_form", "thigh_form", "calf_form", "shoe_form",
    "coat_hem_form", "fabric_bag_form", "fabric_cuff_form", "tied_hair_form",
    "finger_group_xp", "finger_group_xn", "finger_group_zp", "finger_group_zn",
})


class PipelineError(RuntimeError):
    pass


class UnusableVideo(PipelineError):
    pass


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}-", delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def status(message):
    print(message, flush=True)


def _supports_kwarg(fn, name):
    target = getattr(fn, "side_effect", None)
    if callable(target) and not isinstance(target, type):
        fn = target
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == name or p.kind == inspect.Parameter.VAR_KEYWORD for p in params)


def _has_visual_signal(path):
    if not path:
        return False
    target = Path(path)
    if not target.is_file():
        return False
    try:
        from PIL import Image
        with Image.open(target) as img:
            extrema = img.convert("RGB").getextrema()
        return any(hi > lo for lo, hi in extrema)
    except (OSError, ValueError):
        return False


CONTINUOUS_SPLIT_REASONS = frozenset({"duration_limit", "offscreen_reentry"})


def valid_plan(result):
    if not result["segments"]:
        raise InvalidModelData("The story needs at least one generation segment.")
    identities = result.get("identities", [])
    identity_ids = {item["id"] for item in identities}
    if len(identity_ids) != len(identities) or any(
            not item[key].strip() for item in identities for key in ("id", "prompt_name", "appearance")):
        raise InvalidModelData("Use distinct identity IDs, a prompt name and an appearance for each key subject.")
    used_colors = set()
    for item in identities:
        item["color"] = identity_color(item["color"], used_colors, vivid=True)
        used_colors.add(item["color"].lower())
    previous_scene = None
    for segment in result["segments"]:
        frames = [shot["start_frame"] for shot in segment["shots"]]
        if (not 4 <= segment["duration"] <= 15 or not frames or frames[0] != 0 or
                frames != sorted(set(frames)) or
                frames[-1] >= segment["duration"] * FPS):
            raise InvalidModelData("Use 4–15 second segments with increasing cuts starting at frame zero.")
        if segment.get("trim_duration") is not None:
            trim_dur = float(segment["trim_duration"])
            trim_frames = round(trim_dur * FPS)
            if not (0 < trim_dur <= segment["duration"]) or trim_frames < 1 or frames[-1] >= trim_frames:
                raise InvalidModelData("Segment trim_duration must be positive, at most duration, and cover all shot starts.")
        transition = segment_transition(segment, first=previous_scene is None)
        if previous_scene is None and transition != "opening":
            raise InvalidModelData("The first segment must have an opening transition.")
        if previous_scene is not None and transition not in ("continue", "cut"):
            raise InvalidModelData("Later segments must continue the active shot or start with a cut.")
        if transition == "continue" and segment["shots"][0]["scene_id"] != previous_scene:
            raise InvalidModelData("A continued shot must stay in the preceding scene.")
        landmarks = segment.get("landmarks", [])
        scene_ids = {shot["scene_id"] for shot in segment["shots"]}
        if (len({item["id"] for item in landmarks}) != len(landmarks)
                or any(not item["id"].strip() or not item["description"].strip()
                       or item["scene_id"] not in scene_ids for item in landmarks)):
            raise InvalidModelData("Planned new landmarks need unique IDs, visible scenes and placement descriptions.")
        for shot in segment["shots"]:
            subjects = shot.get("identity_ids", [])
            if len(subjects) != len(set(subjects)) or set(subjects) - identity_ids:
                raise InvalidModelData("Shots must refer to distinct identities from the story plan.")
        previous_scene = segment["shots"][-1]["scene_id"]
    return result


def segment_transition(segment, first=False):
    if first:
        return segment.get("entry_transition", "opening")
    if segment.get("split_reason") in CONTINUOUS_SPLIT_REASONS:
        return "continue"
    return segment.get("entry_transition", "cut")


def identity_color(color, used, *, vivid=False):
    normalized = color.lower()
    excluded = used | {"#ffffff", "#000000"}
    if normalized not in excluded and re.fullmatch(r"#[0-9a-f]{6}", normalized):
        rgb = [int(normalized[index:index + 2], 16) for index in (1, 3, 5)]
        if not vivid or max(rgb) - min(rgb) >= 48:
            return color
    for candidate in COLORS:
        if candidate not in excluded:
            return candidate
    offset = len(excluded)
    while True:
        candidate = f"#{(0x97A7EF * offset) % (1 << 24):06x}"
        rgb = [int(candidate[index:index + 2], 16) for index in (1, 3, 5)]
        if candidate not in excluded and (not vivid or max(rgb) - min(rgb) >= 48):
            return candidate
        offset += 1


def overlay(world, setup, *, identities=(), strict_pure=True, allow_legacy=None):
    enforce_pure = (not allow_legacy) if allow_legacy is not None else bool(strict_pure)
    if enforce_pure:
        leaked = find_forbidden_keys(setup, FORBIDDEN_WORLD_APPEARANCE_KEYS)
        if leaked:
            sample = ", ".join(path for path, _ in leaked[:5])
            raise InvalidModelData(f"Geometry setup must not contain appearance keys ({sample}).")
    merged = copy.deepcopy(world)
    registered = {item["id"]: item for item in identities}
    reserved = {
        (item.get("identity_color") or item.get("color", "")).lower()
        for item in identities
        if (item.get("identity_color") or item.get("color"))
    }
    for field in ("scenes", "entities"):
        items = {item["id"]: item for item in merged[field]}
        for source in setup[field]:
            item = copy.deepcopy(source)
            previous = items.get(item["id"])
            if field == "scenes" and previous and "enclosure" in previous:
                if "enclosure" not in item or (previous["enclosure"] and item["enclosure"] is None):
                    item["enclosure"] = previous["enclosure"]
            if field == "entities":
                identity = registered.get(item["id"])
                if identity and item["kind"] != identity["kind"]:
                    raise InvalidModelData(f"Keep the registered kind for identity {item['id']}.")
                if previous:
                    if not enforce_pure and "color" in previous:
                        item["color"] = previous["color"]
                    if "structure_type" in previous and not item.get("structure_type"):
                        item["structure_type"] = previous["structure_type"]
                    if "granularity" in previous and not item.get("granularity"):
                        item["granularity"] = previous["granularity"]
                    parts = {part["id"]: part for part in previous["parts"]}
                    for part in item["parts"]:
                        if parts.get(part["id"], {}).get("authored_axis") and part["shape"] == "cylinder":
                            part.setdefault("authored_axis", True)
                    changed = {part["id"] for part in item["parts"] if part != parts.get(part["id"])}
                    parts.update((part["id"], part) for part in item["parts"])
                    item["parts"] = list(parts.values())
                    if "articulations" in previous and "articulations" not in item:
                        from .subject_geometry import reanchor_hinge
                        joints = []
                        for joint in previous["articulations"]:
                            if joint["kind"] == "hinge" and joint["part_id"] in changed:
                                joint = reanchor_hinge(item, joint)
                            if joint is not None:
                                joints.append(joint)
                        item["articulations"] = joints
                elif not identity and not enforce_pure:
                    used = {value["color"].lower() for value in items.values() if "color" in value}
                    item["color"] = identity_color(item.get("color", ""), used | reserved,
                                                   vivid=item["kind"] in ("person", "prop"))
                if not enforce_pure:
                    if identity:
                        item["color"] = identity.get("identity_color") or identity["color"]
                        item["prompt_name"] = identity["prompt_name"]
                    elif item["kind"] in ("person", "prop"):
                        item["prompt_name"] = prompt_name(previous if previous else item)
            items[item["id"]] = item
        merged[field] = list(items.values())
    if "connections" in setup:
        connections = {item["id"]: item for item in merged.get("connections", [])}
        updates = setup["connections"]
        if len({item["id"] for item in updates}) != len(updates):
            raise InvalidModelData("Use distinct connection IDs.")
        for item in updates:
            previous = connections.get(item["id"])
            if previous:
                fields = ("from_scene", "to_scene", "kind", "position", "anchor_entity_id")
                if any(item[key] != previous[key] for key in fields):
                    raise InvalidModelData(f"Keep the established endpoint and anchor of connection {item['id']}.")
            connections[item["id"]] = copy.deepcopy(item)
        merged["connections"] = list(connections.values())
    if "granularity" in setup and setup["granularity"] is not None:
        merged["granularity"] = setup["granularity"]
    return merged


def valid_connections(world, scenes, *, connected):
    neighbors = {scene: set() for scene in scenes}
    entities = {entity["id"]: entity for entity in world["entities"]}
    names = set()
    for connection in world.get("connections", []):
        name = connection["id"]
        start, end = connection["from_scene"], connection["to_scene"]
        if not name.strip() or name in names or start == end or {start, end} - scenes:
            raise InvalidModelData("Connections need unique IDs and two distinct existing scene endpoints.")
        names.add(name)
        position = connection["position"]
        anchor_id = connection["anchor_entity_id"]
        if connection["kind"] == "passage":
            anchor = entities.get(anchor_id)
            if (position is None or len(position) != 3 or not all(map(math.isfinite, position)) or not anchor
                    or anchor["kind"] != "architecture" or anchor["scene_id"] not in (start, end)
                    or not anchor["parts"]):
                raise InvalidModelData(f"Passage {name} needs a shared 3D point and a modeled architectural anchor.")
            if math.dist(position, anchor["position"]) > max(1.0, math.hypot(*anchor["size"])):
                raise InvalidModelData(f"Passage {name} must meet its architectural anchor in world coordinates.")
        elif connection["kind"] == "shared_exterior":
            if (anchor_id is not None or not isinstance(position, (list, tuple)) or len(position) != 3
                    or not all(type(v) in (float, int) and math.isfinite(v) for v in position)
                    or any(s.get("enclosure", True) is not None for s in world["scenes"] if s["id"] in (start, end))):
                raise InvalidModelData(f"An exterior connection needs two open regions and a shared location for {name}.")
        elif connection["kind"] != "offscreen_route" or position is not None or anchor_id is not None:
            raise InvalidModelData(f"Invalid connection kind or anchor for {name}.")
        neighbors[start].add(end)
        neighbors[end].add(start)
    if connected and scenes:
        pending = [min(scenes)]
        visited = set()
        while pending:
            scene = pending.pop()
            if scene not in visited:
                visited.add(scene)
                pending.extend(neighbors[scene] - visited)
        missing = sorted(scenes - visited)
        if missing:
            raise InvalidModelData(f"Connect these regions to the shared 3D world: {', '.join(missing)}. "
                                   "Join neighboring interiors and exteriors with a modeled passage.")


def valid_enclosures(world, *, connected):
    parts = {entity["id"]: (entity["scene_id"], {part["id"] for part in entity["parts"]})
             for entity in world["entities"] if entity["kind"] == "architecture"}
    for scene in world["scenes"]:
        name = scene["id"]
        if connected and "enclosure" not in scene:
            raise InvalidModelData(f"Describe the complete interior enclosure for {name}, or mark it as outdoor.")
        enclosure = scene.get("enclosure")
        if enclosure is None:
            continue
        faces = [enclosure["floor"], enclosure["ceiling"], *enclosure["walls"]]
        if len(enclosure["walls"]) < 3 or any(not face for face in faces):
            raise InvalidModelData(f"Interior {name} needs a floor, ceiling, and a complete ring of modeled walls.")
        used = set()
        for face in faces:
            for ref in face:
                entity, part = ref["entity_id"], ref["part_id"]
                scene_id, known = parts.get(entity, (None, ()))
                if scene_id != name or part not in known or (entity, part) in used:
                    raise InvalidModelData(f"Interior {name} needs separate, existing architectural parts for each face.")
                used.add((entity, part))


def valid_world(world, *, connected=False, strict_pure=True, allow_legacy=None):
    enforce_pure = (not allow_legacy) if allow_legacy is not None else bool(strict_pure)
    if enforce_pure:
        leaked = find_forbidden_keys(world, FORBIDDEN_WORLD_APPEARANCE_KEYS)
        if leaked:
            sample = ", ".join(path for path, _ in leaked[:5])
            raise InvalidModelData(f"World geometry must not contain appearance keys ({sample}).")
    if "granularity" in world and world["granularity"] is not None:
        if world["granularity"] not in ("low", "medium", "high"):
            raise InvalidModelData(f"Invalid world granularity {world['granularity']!r}.")
    scenes = {scene["id"] for scene in world["scenes"]}
    for entity in world["entities"]:
        if entity["scene_id"] not in scenes:
            raise InvalidModelData(f"Unknown scene for entity {entity['id']}.")
        if "granularity" in entity and entity["granularity"] is not None:
            if entity["granularity"] not in ("low", "medium", "high"):
                raise InvalidModelData(f"Invalid granularity {entity['granularity']!r} for entity {entity['id']}.")
        if len(entity["parts"]) > 256:
            raise InvalidModelData(f"Entity {entity['id']} exceeds the maximum of 256 parts.")
        parts = {item["id"]: item for item in entity["parts"]}
        if (len(entity["position"]) != 3 or len(entity["size"]) != 3 or
                any(value <= 0 for value in entity["size"])):
            raise InvalidModelData(f"Entity {entity['id']} needs a three-dimensional position and positive size.")
        if len(parts) != len(entity["parts"]):
            raise InvalidModelData(f"Duplicate part IDs in entity {entity['id']}.")
        if entity["kind"] in ("person", "prop") and len(parts) < 2:
            raise InvalidModelData(f"Use editable multipart geometry for {entity['id']}.")
        for part in parts.values():
            shape = part["shape"]
            if isinstance(shape, str):
                if shape not in ALLOWED_STRING_SHAPES:
                    raise InvalidModelData(f"Part {part['id']} has unsupported shape {shape!r}.")
            elif isinstance(shape, dict):
                if "arch_span" in shape:
                    spec = shape["arch_span"]
                    if (set(shape) != {"arch_span"}
                            or not isinstance(spec, dict)
                            or set(spec) != {"axis", "rise", "thickness", "segments"}
                            or spec["axis"] not in ("x", "z")
                            or type(spec["rise"]) not in (int, float)
                            or not math.isfinite(spec["rise"])
                            or not 0 < spec["rise"] <= 1.0
                            or type(spec["thickness"]) not in (int, float)
                            or not math.isfinite(spec["thickness"])
                            or not 0 < spec["thickness"] <= 0.49
                            or type(spec["segments"]) is not int
                            or not 3 <= spec["segments"] <= 64):
                        raise InvalidModelData(f"Part {part['id']} has invalid arch_span specification.")
                elif "stairs" in shape:
                    spec = shape["stairs"]
                    if (set(shape) != {"stairs"}
                            or not isinstance(spec, dict)
                            or set(spec) != {"axis", "steps"}
                            or spec["axis"] not in ("z+", "z-", "x+", "x-")
                            or type(spec["steps"]) is not int
                            or not 2 <= spec["steps"] <= 64):
                        raise InvalidModelData(f"Part {part['id']} has invalid stairs specification.")
                elif "loft" in shape or "profile" in shape:
                    loft = "loft" in shape
                    rings = shape.get("loft" if loft else "profile")
                    columns = 7 if loft else 4
                    if (set(shape) != ({"loft", "axis"} if loft else {"profile"})
                            or loft and shape.get("axis") not in ("z+", "z-", "x+", "x-")
                            or not isinstance(rings, list) or len(rings) < 2
                            or any(not isinstance(r, list) or len(r) != columns
                                   or not all(type(v) in (int, float) and math.isfinite(v) for v in r)
                                   or (min(r[4:]) < 0 or not r[1] <= r[2] <= r[3] if loft else min(r[1:3]) < 0)
                                   for r in rings)
                            or any(a[0] >= b[0] for a, b in zip(rings, rings[1:]))):
                        raise InvalidModelData(f"Part {part['id']} needs ascending profile rings with valid widths and heights.")
                else:
                    raise InvalidModelData(f"Part {part['id']} has unsupported shape dictionary.")
            else:
                raise InvalidModelData(f"Part {part['id']} needs a valid string or dictionary shape.")
            if (any(len(part[field]) != 3 for field in ("position", "rotation", "size")) or
                    any(value <= 0 for value in part["size"])):
                raise InvalidModelData(f"Part {part['id']} needs three-dimensional vectors and positive size.")
            chain = {part["id"]}
            parent = part["parent_id"]
            while parent is not None:
                if parent not in parts or parent in chain:
                    raise InvalidModelData(f"Invalid part hierarchy for {entity['id']}.")
                chain.add(parent)
                parent = parts[parent]["parent_id"]
    valid_connections(world, scenes, connected=connected)
    valid_enclosures(world, connected=connected)
    return world


def normalize_prep(plan, segment, world, references, initial, *, identities=(), connected=False,
                   strict_pure=True, allow_legacy=None):
    enforce_pure = (not allow_legacy) if allow_legacy is not None else bool(strict_pure)
    if enforce_pure:
        assert_pure_geometry_payload(plan, label="Prepared clip plan")
    expected = [(s["start_frame"], s["scene_id"]) for s in segment["shots"]]
    actual = [(s["start_frame"], s["scene_id"]) for s in plan["shots"]]
    if plan["duration"] != segment["duration"] or actual != expected:
        raise InvalidModelData("Keep the source segment duration, frame cuts and scene IDs.")
    available = {ref["id"] for ref in references}
    selected = [ref["reference_id"] for ref in plan["references"]]
    capacity = 8 if "opening_frame" in plan else 9
    if len(selected) > capacity or len(selected) != len(set(selected)) or set(selected) - available:
        raise InvalidModelData(f"Select up to {capacity} distinct existing H3 reference IDs.")
    if "opening_frame" in plan:
        description = plan["opening_frame"]["description"]
        sources = plan["opening_frame"]["reference_ids"]
        if (not description.strip() or len(sources) > 4 or len(sources) != len(set(sources))
                or set(sources) - available):
            raise InvalidModelData("Describe frame zero and select up to four distinct existing image source IDs.")
    if connected and "connections" not in plan["setup"]:
        raise InvalidModelData("Supply setup.connections, joining all regions in shared world coordinates.")
    staging = valid_world(
        overlay(world, plan["setup"], identities=identities, strict_pure=enforce_pure),
        connected=connected,
        strict_pure=enforce_pure,
    )
    scene_ids = {scene["id"] for scene in staging["scenes"]}
    entities = {entity["id"]: entity for entity in staging["entities"]}
    if not initial and set(scene_id for _, scene_id in expected) - scene_ids:
        raise InvalidModelData("Supply staging geometry for every new scene.")
    if connected:
        modeled = {entity["scene_id"] for entity in entities.values()
                   if entity["kind"] == "architecture" and entity["parts"]}
        missing = {scene_id for _, scene_id in expected} - modeled
        if missing:
            raise InvalidModelData(f"Supply modeled architecture in: {', '.join(sorted(missing))}.")
    frames = [start for start, _ in actual] + [plan["duration"] * FPS]
    registered_props = {item["id"] for item in identities if item["kind"] == "prop"}
    for number, (shot, source) in enumerate(zip(plan["shots"], segment["shots"])):
        start, end = frames[number:number + 2]
        if "identity_ids" in source:
            shot["identity_ids"] = source["identity_ids"]
        tracks = shot["tracks"]
        ids = [track["entity_id"] for track in tracks]
        if len(ids) != len(set(ids)) or set(ids) - entities.keys():
            raise InvalidModelData("Tracks must refer to distinct existing entities.")
        missing_props = registered_props.intersection(shot.get("identity_ids", [])) - set(ids)
        if not initial and missing_props:
            raise InvalidModelData(f"Shot {number + 1} needs multipart geometry and a position track for: "
                                   f"{', '.join(sorted(missing_props))}. Use one key for a stationary prop.")
        for keys in [shot["camera"], *(track["keys"] for track in tracks)]:
            key_frames = [key["frame"] for key in keys]
            if (not key_frames or key_frames[0] != start or
                    key_frames != sorted(set(key_frames)) or key_frames[-1] >= end):
                raise InvalidModelData(f"Keyframes must start at {start} and remain inside [{start}, {end}).")
        if any(len(key["position"]) != 3 or len(key["target"]) != 3 or
               key["position"] == key["target"] or not 0 < key["fov"] < 180 for key in shot["camera"]):
            raise InvalidModelData("Camera keys need distinct 3D position/target and a valid vertical FOV.")
        for track in tracks:
            if any(len(key["position"]) != 3 for key in track["keys"]):
                raise InvalidModelData("Motion keys must have a three-dimensional position.")
    if "split_reason" in segment and segment["split_reason"] is not None:
        plan["split_reason"] = segment["split_reason"]
    if "trim_duration" in segment and segment["trim_duration"] is not None:
        plan["trim_duration"] = segment["trim_duration"]
    return staging


def tc(frame):
    milliseconds = round(1000 * frame / FPS)
    minutes, milliseconds = divmod(milliseconds, 60000)
    return f"{minutes:02d}:{milliseconds / 1000:06.3f}"


def appearance_lines(shots, identities, references):
    visible = {subject for shot in shots for subject in shot.get("identity_ids", [])}
    pictured = {ref["target_id"] for ref in references if ref["kind"] == "identity"}
    return [f"{item['prompt_name']} appears as follows: {item['appearance']}"
            for item in identities if item["id"] in visible - pictured]


def projected_layout(rows, entities, room, *, appearance=None, video_ref="<Video 1>"):
    """Fit complete, measured composition cues into the remaining prompt space."""
    if not rows:
        return ""
    header = (f"Screen checkpoints from {video_ref}, as percentages of the full image. "
              "The bounds refer to the visible identity-colored region. "
              "Match the entire silhouette and surrounding space to the video between checkpoints too.")
    room -= len(header)
    if room <= 0:
        return ""
    lines = [header]
    for frame, eid, x, y, width, height in rows:
        if eid not in entities:
            continue
        line = (f"{tc(frame)} {prompt_name(entities[eid], appearance=appearance)}: center {x}% across, {y}% down; "
                f"width {width}%, height {height}%; left/right margins "
                f"{max(0, x - width / 2):g}%/{max(0, 100 - x - width / 2):g}%.")
        if 1 + len(line) > room:
            continue
        lines.append(line)
        room -= 1 + len(line)
    return "\n".join(lines) if len(lines) > 1 else ""


def filter_video_references(chosen, segment, transition):
    """Drop competing full-frame scene refs for Shot 1's scene when <Picture 1> already anchors frame 0."""
    if not segment.get("shots"):
        return list(chosen)
    first_scene = segment["shots"][0]["scene_id"]
    suppress_scene = (
        transition == "continue"
        or bool(segment.get("landmarks"))
        or len(segment["shots"]) == 1
    )
    if not suppress_scene:
        return list(chosen)
    return [
        r for r in chosen
        if not (r.get("kind") == "scene" and r.get("target_id") == first_scene)
    ]


def prune_ark_video_references(chosen, segment, transition, *, opening=None, plan=None, keep_person_ids=()):
    """Prune secondary Ark image references that compete with @Image1 or stale scene states."""
    filtered = filter_video_references(chosen, segment, transition)
    shots = (plan or segment).get("shots") or segment.get("shots") or []
    if not shots:
        return filtered
    keep_people = set(keep_person_ids or ())
    landmark_scenes = {lm.get("scene_id") for lm in segment.get("landmarks", ()) if lm.get("scene_id")}
    opening_ref_ids = set((opening or {}).get("reference_ids") or ())
    shot0 = shots[0]
    shot0_scene = shot0.get("scene_id")
    shot0_ids = set(shot0.get("identity_ids") or ()) | {t.get("entity_id") for t in shot0.get("tracks", ()) if t.get("entity_id")}
    later_ids = {
        eid
        for s in shots[1:]
        for eid in (*(s.get("identity_ids") or ()), *(t.get("entity_id") for t in s.get("tracks", ()) if t.get("entity_id")))
    }
    yaw_spans = {}
    for track in shot0.get("tracks", ()):
        eid = track.get("entity_id")
        yaws = [float(k["yaw"]) for k in track.get("keys", ()) if k.get("yaw") is not None]
        if eid and len(yaws) >= 2:
            yaw_spans[eid] = max(yaws) - min(yaws)

    pruned = []
    seen_kept_people = set()
    for ref in filtered:
        kind = ref.get("kind")
        target_id = ref.get("target_id")
        if kind == "scene":
            if target_id in landmark_scenes:
                continue
            if transition == "cut" and target_id == shot0_scene and ref.get("id") in opening_ref_ids:
                continue
        elif kind == "identity" and opening is not None:
            if target_id in keep_people:
                # Preserve one authoritative library portrait per character so Seedance locks exact fur/face/outfit!
                if target_id in seen_kept_people:
                    continue
                seen_kept_people.add(target_id)
                pruned.append(ref)
                continue
            consumed = ref.get("id") in opening_ref_ids or bool(ref.get("source"))
            if consumed and target_id in shot0_ids and target_id not in later_ids and yaw_spans.get(target_id, 0.0) < 0.5:
                continue
        pruned.append(ref)
    return pruned


def _strip_leading_cut_phrase(text):
    stripped = text.strip()
    cleaned = re.sub(
        r"^(?:(?:abrupt|hard|jump|smash)\s+cut(?:\s+(?:directly\s+)?(?:to|into|in))?\b[.,:\s\-\u2013\u2014]*|cut\s+(?:directly\s+)?(?:to|into|in)\b[.,:\s\-\u2013\u2014]*)",
        "",
        stripped,
        flags=re.IGNORECASE,
    ).strip()
    if not cleaned:
        return stripped
    return cleaned[0].upper() + cleaned[1:]


def _sanitize_camera_idiom(text):
    text = re.sub(r"\blocked-off\s+(?:eye-level\s+)?tripod\s+shot\b", "locked-off camera shot", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(static|stationary|locked-off)\s+tripod\s+camera\b", r"\1 camera", text, flags=re.IGNORECASE)
    text = re.sub(r"\btripod\s+shot\b", "locked-off camera shot", text, flags=re.IGNORECASE)
    text = re.sub(r"\bon\s+a\s+(?:locked-off\s+)?tripod\b", "with a locked-off camera", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:locked-off\s+)?tripod[- ]mounted\s+camera\b", "locked-off camera", text, flags=re.IGNORECASE)
    return text


def _deduplicate_story(story, shots):
    remainder = story.strip()
    for shot in shots:
        desc = (shot.get("description") or "").strip()
        if desc and desc in remainder:
            remainder = remainder.replace(desc, " ")
    return re.sub(r"\s+", " ", remainder).strip(" ;,")


def _is_static_camera(camera):
    if not camera:
        return False
    first = camera[0]
    if any(first.get(k) is None for k in ("position", "target", "fov")):
        return False
    p0, t0, f0 = first["position"], first["target"], float(first["fov"])
    for key in camera[1:]:
        if any(key.get(k) is None for k in ("position", "target", "fov")):
            return False
        if math.dist(p0, key["position"]) > 1e-4 or math.dist(t0, key["target"]) > 1e-4 or abs(float(key["fov"]) - f0) > 1e-4:
            return False
    return True


def _shot_transition_guidance(prev_shot, curr_shot, shot_number, by_id, registry, app, video_ref):
    notes = []
    prev_ids = set(prev_shot.get("identity_ids") or ()) | {t.get("entity_id") for t in prev_shot.get("tracks", ()) if t.get("entity_id")}
    curr_ids = set(curr_shot.get("identity_ids") or ()) | {t.get("entity_id") for t in curr_shot.get("tracks", ()) if t.get("entity_id")}
    absent_props = []
    for eid in sorted(prev_ids - curr_ids):
        ent = by_id.get(eid) or registry.get(eid)
        if ent and ent.get("kind") == "prop":
            absent_props.append(prompt_name(ent, appearance=app))
    if absent_props:
        notes.append(
            f"In [Shot {shot_number}], do not carry over {', '.join(absent_props)} from [Shot {shot_number - 1}]; "
            f"keep them absent unless visible in {video_ref}."
        )
    scene_changed = prev_shot.get("scene_id") != curr_shot.get("scene_id")
    prev_cam = (prev_shot.get("camera") or [])[-1:]
    curr_cam = (curr_shot.get("camera") or [])[:1]
    if prev_cam and curr_cam:
        c0, c1 = prev_cam[0], curr_cam[0]
        if all(c.get(k) is not None for c in (c0, c1) for k in ("position", "target")):
            v0 = [c0["target"][i] - c0["position"][i] for i in range(3)]
            v1 = [c1["target"][i] - c1["position"][i] for i in range(3)]
            n0 = math.sqrt(sum(x * x for x in v0))
            n1 = math.sqrt(sum(x * x for x in v1))
            dot = sum(v0[i] * v1[i] for i in range(3)) / (n0 * n1) if n0 > 1e-6 and n1 > 1e-6 else 1.0
            pos_dist = math.dist(c0["position"], c1["position"])
            target_dist = math.dist(c0["target"], c1["target"])
            fov_delta = abs(float(c1["fov"]) - float(c0["fov"])) if (c0.get("fov") is not None and c1.get("fov") is not None) else 0.0
            if scene_changed:
                notes.append(
                    f"Hard cut to location {curr_shot.get('scene_id')}; completely replace the previous shot's "
                    f"backdrop and surroundings to match {video_ref}."
                )
            elif dot < -0.25:
                notes.append(
                    f"Hard cut to an opposing camera angle; replace the previous shot's backdrop with the "
                    f"opposite-side background shown in {video_ref}."
                )
            elif dot < 0.75 or pos_dist >= 1.0 or target_dist >= 0.75 or fov_delta >= 5.0:
                notes.append(
                    f"Hard cut to a new camera framing and backdrop orientation; match the new framing, scale, "
                    f"and background of {video_ref} rather than keeping [Shot {shot_number - 1}]'s framing."
                )
            return notes
    if scene_changed:
        notes.append(
            f"Hard cut to location {curr_shot.get('scene_id')}; completely replace the previous shot's "
            f"backdrop and surroundings to match {video_ref}."
        )
    return notes


def compile_prompt(plan, references, staging, use_proxy, *, opening_transition=None, identities=(),
                   screen_layout=None, appearance=None, video_provider=None, retry_directives=None):
    app = appearance if appearance is not None else identities
    by_id = {entity["id"]: entity for entity in staging["entities"]}
    registry = {item["id"]: item for item in identities}
    is_ark = video_provider == "ark"
    video_ref = "@Video1" if is_ark else "<Video 1>"
    pic = (lambda n: f"@Image{n}") if is_ark else (lambda n: f"<Picture {n}>")
    max_chars = ARK_MAX_PROMPT_CHARS if is_ark else H3_MAX_PROMPT_CHARS
    instructions = []
    definitions = []
    if use_proxy:
        if is_ark:
            template = (Path(__file__).with_name("instructions") / "ark-guided.md").read_text(encoding="utf-8")
            if opening_transition:
                if references:
                    opening_directive = (
                        f"Treat {pic(1)} as exact frame 0 (00:00) and start directly from its photorealistic "
                        "colors, textures, and lighting—never open on or blend in @Video1's gray clay shading; "
                        "never start from or cut to later reference pictures. "
                    )
                else:
                    opening_directive = (
                        f"Treat {pic(1)} as exact frame 0 (00:00) and start directly from its photorealistic "
                        "colors, textures, and lighting—never open on or blend in @Video1's gray clay shading. "
                    )
            elif references:
                opening_directive = "Use the supplied appearance pictures for the finished look throughout the clip; never cut to them. "
            else:
                opening_directive = "Use the described finished appearance throughout the clip. "
            detail_directive = (
                " Use @Image2 and subsequent numbered appearance-library images as the AUTHORITATIVE identity references "
                "to strictly lock each character's exact fur color, facial/muzzle/ear proportions, and clothing across every "
                "frame (including turns and angle changes); NEVER copy their old camera angle, framing, or cut to them."
                if references
                else ""
            )
            instructions.append(
                template.replace("{opening_directive}", opening_directive)
                .replace("{detail_directive}", detail_directive)
                .strip()
            )
            if len(plan["shots"]) == 1:
                if opening_transition:
                    detail_note = (
                        " Use any numbered library images strictly for surface details; never cut to them."
                        if references
                        else ""
                    )
                    instructions.append(
                        f"This entire clip is one uninterrupted take. From {pic(1)} at frame 00:00 through the final frame, "
                        f"follow {video_ref} continuously with no mid-clip cuts.{detail_note}"
                    )
                else:
                    detail_note = (
                        " Use any library pictures strictly for surface details; never cut to them."
                        if references
                        else ""
                    )
                    instructions.append(
                        f"This entire clip is one uninterrupted take. Follow {video_ref} continuously from start to finish "
                        f"with no mid-clip cuts.{detail_note}"
                    )
        else:
            template = (Path(__file__).with_name("instructions") / "h3-guided.md").read_text(encoding="utf-8")
            source = "<Picture 1>" if opening_transition else (
                "the supplied appearance pictures" if references else "the described finished appearance")
            instructions.append(template.replace("{appearance_source}", source).strip())
            if len(plan["shots"]) == 1:
                instructions.append("This entire clip is one uninterrupted take. From the photographed opening through "
                                    "the final frame, keep the same moving camera, location, subject and visual treatment. "
                                    "Use the library pictures for appearance throughout this take; do not cut to them.")
        if any(link["kind"] == "passage" for link in staging.get("connections", [])):
            instructions.append("Connected rooms and exterior areas share one physical set. Keep the same "
                                "openings, thresholds and floor levels on both sides across camera cuts.")
        if any(scene.get("enclosure") for scene in staging["scenes"]):
            instructions.append("Treat the interior as an enclosed volume with complete walls, floor and ceiling. "
                                "Preserve the positions and extents of the modeled openings.")
    if retry_directives:
        instructions.append(retry_directives.strip())
    for position, ref in enumerate(references, start=2 if opening_transition else 1):
        token = pic(position)
        if ref["kind"] == "identity":
            subject = by_id.get(ref["target_id"]) or registry.get(ref["target_id"], {"label": ref["target_id"]})
            label = prompt_name(subject, appearance=app)
            if is_ark:
                definitions.append(
                    f"Use {token} as the AUTHORITATIVE appearance library reference for {label} — strictly lock "
                    f"{label}'s exact fur color/pattern, face/muzzle/ear proportions, and clothing details to {token} "
                    f"across every frame (NEVER copy {token}'s old camera angle or cut to {token})."
                )
            else:
                definitions.append(f"Use {token} (reference image {position}) for the appearance of {label}.")
        else:
            if is_ark:
                definitions.append(
                    f"Use {token} for the surface materials and appearance of the landmarks in location {ref['target_id']}."
                )
            else:
                definitions.append(f"Use {token} (reference image {position}) for the appearance "
                                   f"and materials of the landmarks in location {ref['target_id']}.")
    if use_proxy:
        people = modeled_people(staging, plan, appearance=app)
        props = modeled_props(staging, plan, appearance=app)
        if people:
            if is_ark:
                definitions.append(
                    f"Each colored articulated figure in {video_ref} is the STRICT blueprint for macro screen trajectory, "
                    "walking/stop timing, macro posture (standing/seated/bending), and exact head/body facing direction "
                    "(bright ivory face mask, snout/nose, dark eyes, ivory inner ears, and ivory chest patch = EXACT FRONT/FACE; "
                    "plain solid-colored side = BACK). Follow every figure's path, posture, and facing direction strictly, "
                    "while upgrading coarse mannequin walking and fingerless hand-object contacts into fluid real-world "
                    "bipedal gait and physically grounded paw/finger grips (never imitate proxy stiffness, gaps, or jitter)."
                )
            else:
                definitions.append(
                    f"Each colored figure in {video_ref} is ONLY an invisible motion and orientation blueprint (face-marked side = front, "
                    "plain back side = back). Follow every figure's screen path, timing, macro posture, and facing direction strictly "
                    "while rendering 100% photorealistic natural fur, faces, and clothing from the appearance references "
                    "(NEVER render any colored clay figure or painted white face mask from the guide), with fluid real-world walking "
                    "and grounded natural paw-object grips."
                )
        for person in people:
            shots = ", ".join(f"[Shot {scene['shot']}]" for scene in person["dynamic_scenes"])
            if person["color"]:
                if is_ark:
                    definitions.append(
                        f"{person['prompt_name']} is the {person['color']} figure in {video_ref} "
                        f"in {shots}: STRICTLY follow their exact frame-by-frame screen path, timing, macro posture, "
                        "and head/face & torso facing direction (ivory face/snout/chest = front, solid color = back) "
                        "from @Video1, while rendering natural real-world walking biomechanics, authentic fine paw-object "
                        "grips, and photorealistic appearance (never flat marker color, clay shading, or stiff proxy grips)."
                    )
                else:
                    definitions.append(
                        f"{person['prompt_name']} follows the motion, position, and facing direction of the {person['color']} guide "
                        f"in {video_ref} in {shots} (rendered strictly with real photorealistic fur, face, and clothes—never clay or marker colors)."
                    )
            else:
                definitions.append(f"{person['prompt_name']} appears in {video_ref} in {shots}.")
        for prop in props:
            shots = ", ".join(f"[Shot {scene['shot']}]" for scene in prop["dynamic_scenes"])
            if prop["color"]:
                if is_ark:
                    definitions.append(
                        f"{prop['prompt_name']} is the {prop['color']} prop in {video_ref} "
                        f"in {shots}: follow its macro location, ownership, and transfer timing in @Video1, while rendering "
                        "its intended real materials with physically grounded hand grip, weight, and steady surface support "
                        "(never imitate any proxy floating, clipping, wobble, or fly-away, nor flat marker color/clay shading)."
                    )
                else:
                    definitions.append(f"{prop['prompt_name']} is the {prop['color']} prop in {video_ref} "
                                       f"in {shots}. Follow its macro placement and timing with natural physical grip and real materials.")
            else:
                definitions.append(f"{prop['prompt_name']} appears in {video_ref} in {shots}. Render its intended materials.")
    definitions.extend(appearance_lines(plan["shots"], identities, references))
    story = plan["prompt"].strip()
    if use_proxy:
        remainder = _deduplicate_story(story, plan["shots"])
        if is_ark and remainder:
            remainder = _sanitize_camera_idiom(remainder)
        if remainder:
            instructions.append(remainder)
    elif story:
        instructions.append(_sanitize_camera_idiom(story) if is_ark else story)
    instructions.append("\n".join(definitions))
    for number, shot in enumerate(plan["shots"], start=1):
        prefix = f"[Shot {number}]"
        if number > 1:
            prefix += f" At {tc(shot['start_frame'])}, hard cut."
        desc = shot["description"].strip()
        if (number == 1 and (use_proxy or is_ark)) or (number > 1 and is_ark):
            desc = _strip_leading_cut_phrase(desc)
        if is_ark:
            desc = _sanitize_camera_idiom(desc)
        lines = [f"{prefix} {desc}"]
        if number == 1 and opening_transition:
            frame = pic(1) if use_proxy or references else "the supplied first-frame image"
            if use_proxy:
                later = pic(2)
                if is_ark and not references:
                    lines.append(
                        f"At 00:00, start directly from {frame} as exact frame 0 (00:00), then STRICTLY lock every "
                        f"subsequent frame's camera framing, 3D layout, subject paths, macro postures, head/face & torso "
                        f"facing directions, and macro prop timing onto {video_ref}, while synthesizing fluid real-world "
                        f"walking biomechanics and physically grounded fine paw-object contact (never copying proxy stiffness, "
                        f"floating gaps, or accidental prop fly-away)."
                    )
                else:
                    lines.append(
                        f"At 00:00, start directly from {frame} as exact frame 0 (00:00) — never start from or cut to {later} or later pictures — "
                        f"then STRICTLY lock every subsequent frame's camera framing, 3D layout, subject paths, macro postures, "
                        f"head/face & torso facing directions, and macro prop timing onto {video_ref}, while synthesizing fluid "
                        f"real-world walking biomechanics and physically grounded fine paw-object contact (never copying proxy "
                        f"stiffness, floating gaps, or accidental prop fly-away)."
                    )
            else:
                if is_ark and not references:
                    lines.append(
                        f"Begin at 00:00 from {frame} as exact frame 0 (00:00). "
                        "Match its composition, camera viewpoint, subject positions, starting poses and appearance in the opening frame."
                    )
                else:
                    lines.append(
                        f"Begin at 00:00 from {frame} as exact frame 0 (00:00); never start from or cut to later pictures. "
                        "Match its composition, camera viewpoint, subject positions, starting poses and appearance in the opening frame."
                    )
            if opening_transition == "continue":
                lines.append("Continue the same shot seamlessly from this frame. Carry forward the "
                             "current action and camera motion from their starting phases at 00:00.")
        if use_proxy:
            if number > 1:
                lines.extend(
                    _shot_transition_guidance(
                        plan["shots"][number - 2], shot, number, by_id, registry, app, video_ref
                    )
                )
            camera = shot.get("camera", [])
            if _is_static_camera(camera):
                lines.append(
                    f"Keep a locked-off camera throughout this shot: zero pan, tilt, push-in, pull-back, or zoom relative to {video_ref}."
                )
            if camera and all(key.get("fov") is not None and key["fov"] == camera[0].get("fov") for key in camera):
                lines.append(f"Hold the guide's {camera[0]['fov']:g}-degree vertical field of view throughout this shot.")
            for track in shot["tracks"]:
                entity = by_id[track["entity_id"]]
                action = (track.get("action") or "").strip()
                if is_ark and action:
                    action = _sanitize_camera_idiom(action)
                if action:
                    lines.append(f"{prompt_name(entity, appearance=app)}: {action}")
        instructions.append("\n".join(lines))
    prompt = "\n\n".join(part for part in instructions if part)
    reserved = ARK_RESERVED_CHECKPOINT_CHARS if (is_ark and use_proxy and screen_layout and screen_layout.get("rows")) else 0
    if len(prompt) > max_chars - reserved:
        raise InvalidModelData(
            f"The final {'Ark' if is_ark else 'H3'} prompt exceeds {max_chars - reserved} characters "
            f"(compiled length: {len(prompt)}). Keep prompt, shot descriptions and track actions concise "
            "and remove repeated details while preserving the story beats."
        )
    if use_proxy and screen_layout:
        cues = projected_layout(screen_layout["rows"], by_id, max_chars - len(prompt) - 2,
                                appearance=app, video_ref=video_ref)
        if cues:
            instructions.insert(1, cues)
            prompt = "\n\n".join(part for part in instructions if part)
    return prompt


def valid_review(review, frames, world, plan, frame_count=None, *, known_identities=None, identities=(),
                 connected=False, strict_pure=True, allow_legacy=None, appearance=None):
    enforce_pure = (not allow_legacy) if allow_legacy is not None else bool(strict_pure)
    if enforce_pure:
        leaked = find_forbidden_keys(review, FORBIDDEN_WORLD_APPEARANCE_KEYS)
        if leaked:
            sample = ", ".join(path for path, _ in leaked[:5])
            raise InvalidModelData(f"Review must not contain appearance keys ({sample}).")
    frame_set = set(frames)
    scenes = {shot["scene_id"] for shot in plan["shots"]}
    if connected:
        visible = _passage_components([scene["id"] for scene in world["scenes"]], world["connections"])
        scenes = {neighbor for sid in scenes for neighbor in visible.get(sid, [sid])}
    if any(update["scene"]["id"] not in scenes for update in review["scene_updates"]):
        raise InvalidModelData("Scene updates must refer to a scene that appears in this clip.")
    if any(update["entity"]["scene_id"] not in scenes for update in review["entity_updates"]):
        raise InvalidModelData("Entity updates must refer to a scene that appears in this clip.")
    cited = [item["evidence_frame"] for key in ("scene_updates", "entity_updates") for item in review[key]]
    connection_updates = review.get("connection_updates", [])
    if not world["scenes"] and not connected:
        # The opening clip can reveal a doorway before its other side is modeled.
        # Keep the observed doorway geometry and let later staging place the neighboring region.
        modeled_scenes = {update["scene"]["id"] for update in review["scene_updates"]}
        connection_updates = [item for item in connection_updates
                              if len({item["connection"]["from_scene"], item["connection"]["to_scene"]}) == 2
                              and {item["connection"]["from_scene"], item["connection"]["to_scene"]} <= modeled_scenes]
    cited += [item["evidence_frame"] for item in connection_updates]
    cited += [item["frame"] for item in review["reference_candidates"]]
    if set(cited) - frame_set:
        raise InvalidModelData("Geometry and reference updates must cite frames present in evidence panels.")
    previous = {entity["id"]: entity for entity in world["entities"]}
    for update in review["entity_updates"]:
        entity = update["entity"]
        if entity["id"] in previous and entity["kind"] != previous[entity["id"]]["kind"]:
            raise InvalidModelData("An established entity must retain its identity and kind.")
    setup = {
        "scenes": [item["scene"] for item in review["scene_updates"]],
        "entities": [item["entity"] for item in review["entity_updates"]],
    }
    if connection_updates:
        setup["connections"] = [item["connection"] for item in connection_updates]
    candidate = valid_world(
        overlay(world, setup, identities=identities, strict_pure=enforce_pure),
        connected=connected,
        strict_pure=enforce_pure,
    )
    scene_updates = {update["scene"]["id"] for update in review["scene_updates"]}
    if not world["scenes"] and (not scene_updates or not review["entity_updates"]):
        raise InvalidModelData("The initial model needs observed scene and multipart entity geometry.")
    for ref in review["reference_candidates"]:
        bbox = ref["bbox"]
        if (ref["kind"] == "identity" and bbox is None) or (bbox is not None and (
                len(bbox) != 4 or bbox[0] < 0 or bbox[1] < 0 or bbox[2] <= 0 or bbox[3] <= 0 or
                bbox[0] + bbox[2] > 1.000001 or bbox[1] + bbox[3] > 1.000001)):
            raise InvalidModelData("Identity references need a valid normalized crop.")
    if known_identities is not None:
        identity_ids = known_identities | {ref["id"] for ref in review["reference_candidates"]
                                          if ref["kind"] == "identity"}
        app_ref = appearance if appearance is not None else identities
        missing = [prompt_name(item, appearance=app_ref) for item in (row["entity"] for row in review["entity_updates"])
                   if item["kind"] == "person" and item["id"] not in identity_ids]
        if missing:
            raise InvalidModelData(f"Select a separate identity crop for each observed person: {', '.join(missing)}.")
    clip_frames = frame_count or plan["duration"] * FPS
    if len(set(review["observed_cuts"])) != len(review["observed_cuts"]) or any(
            not 0 < frame < clip_frames for frame in review["observed_cuts"]):
        raise InvalidModelData("Observed cuts must be unique interior frame numbers.")
    return candidate


def grade_review(review, plan):
    intended = [shot["start_frame"] for shot in plan["shots"][1:]]
    trim_limit = (
        round(float(plan["trim_duration"]) * FPS)
        if plan.get("trim_duration") is not None
        else None
    )
    observed = sorted(
        frame for frame in review["observed_cuts"]
        if trim_limit is None or frame < trim_limit
    )
    comparison = [{"expected_frame": expected, "observed_frame": actual,
                   "error_seconds": (actual - expected) / FPS}
                  for expected, actual in zip(intended, observed)]
    cuts_ok = len(intended) == len(observed) and all(
        abs(item["error_seconds"]) <= .5 for item in comparison)
    retry_issues = [issue for issue in review["issues"] if issue["severity"] == "material"
                    and issue.get("retry_kind") in CRITICAL_RETRY_KINDS]
    alignment = review.get("spatial_alignment", {}).get("status")
    if alignment == "mismatch" and not any(issue.get("retry_kind") == "proxy_nonadherence" for issue in retry_issues):
        checks = review.get("spatial_alignment", {}).get("checks", [])
        mismatch_frame = next((c["frame"] for c in checks if c.get("status") == "mismatch"), 0)
        retry_issues.append({
            "frame": mismatch_frame,
            "severity": "material",
            "retry_kind": "proxy_nonadherence",
            "description": "Spatial alignment mismatch against white-model guide.",
        })
    if not cuts_ok and not any(issue.get("retry_kind") == "cut_mismatch" for issue in retry_issues):
        cut_frame = observed[0] if observed else (intended[0] if intended else 0)
        retry_issues.append({
            "frame": cut_frame,
            "severity": "material",
            "retry_kind": "cut_mismatch",
            "description": f"Observed cuts {observed} do not match expected cuts {intended}.",
        })
    return {**({"spatial_alignment": alignment} if alignment is not None else {}),
            "pass": cuts_ok and alignment in (None, "matched") and not any(
                issue["severity"] == "material" for issue in review["issues"]),
            "expected_cuts": intended, "observed_cuts": observed, "cut_errors": comparison,
            "retry_issues": retry_issues}


def with_model_validation(call, validator, context, images, *, attempts=3):
    error = None
    for _ in range(attempts):
        try:
            data = call(context if error is None else {**context, "validation_error": error}, images)
            return data, validator(data)
        except InvalidModelData as exc:
            error = str(exc)
            if context.get("_validation_log"):
                with Path(context["_validation_log"]).open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"stage": call.__name__, "error": error}, ensure_ascii=False) + "\n")
    raise PipelineError(f"Google Harness output could not be applied: {error}")


def review_plan(plan, world, staging):
    """Describe submitted staging as additions or changes relative to the review's world."""
    setup = {}
    for key in ("scenes", "entities", "connections"):
        if key not in staging:
            continue
        existing = {item["id"]: item for item in world.get(key, [])}
        changes = []
        for item in staging[key]:
            previous = existing.get(item["id"])
            if item == previous:
                continue
            if key == "entities" and previous is not None:
                parts = {part["id"]: part for part in previous["parts"]}
                item = {**item, "parts": [p for p in item["parts"] if parts.get(p["id"]) != p]}
            changes.append(item)
        setup[key] = changes
    out = {"duration": plan["duration"], "prompt": plan["prompt"], "shots": plan["shots"], "setup": setup}
    if plan.get("trim_duration") is not None:
        out["trim_duration"] = plan["trim_duration"]
    return out


class Movie:
    def __init__(self, directory, agent, service, *, image_generator=None, poll_interval=10, poll_timeout=1800):
        self.directory = Path(directory).resolve()
        self.agent = agent
        self.service = service
        self.image_generator = image_generator
        self.poll_interval = poll_interval
        self.poll_timeout = poll_timeout
        self.progress_path = self.directory / "progress.json"
        self.progress = read(self.progress_path)
        self.story = (self.directory / "story.txt").read_text(encoding="utf-8")

    def build_initial_world(self, plan, *, granularity=None):
        from .extend_agent import extend
        from .structure_geometry import refine_structures

        segments = plan.get("segments") or []
        if not segments:
            return copy.deepcopy(EMPTY_WORLD)
        identities = plan.get("identities", [])
        base_shots = list(segments[0]["shots"])
        seen_scenes = {s["scene_id"] for s in base_shots}
        for later_seg in segments[1:]:
            for s in later_seg.get("shots", ()):
                if s["scene_id"] not in seen_scenes:
                    base_shots.append(s)
                    seen_scenes.add(s["scene_id"])
        base_landmarks = list(segments[0].get("landmarks", []))
        base_segment = {
            "duration": segments[0]["duration"],
            "entry_transition": "opening",
            "shots": base_shots,
            "landmarks": base_landmarks,
            "prompt": self.story,
        }
        target_gran = granularity if granularity is not None else (self.progress.get("granularity") or "medium")
        ctx = {
            "story": self.story,
            "segment": base_segment,
            "world": copy.deepcopy(EMPTY_WORLD),
            "identities": identities,
            "granularity": target_gran,
            "missing_landmarks": base_landmarks,
            "_validation_log": str(self.directory / "initial-world-validation.jsonl"),
        }

        def _call_extend(c, imgs):
            return extend(self.agent, c, imgs)
        _call_extend.__name__ = "build_initial_world"

        def _validate_setup(setup):
            staged = valid_world(
                overlay(EMPTY_WORLD, setup, identities=identities, strict_pure=True),
                connected=True,
                strict_pure=True,
            )
            detailed = refine_structures(staged, granularity=target_gran, shots=base_shots)
            assert_pure_geometry_payload(detailed, label="Initial story white-box world")
            return valid_world(detailed, connected=True, strict_pure=True)

        status("Google Harness 正在根据整段提示词构造全局 3D 白模。")
        _, built_world = with_model_validation(_call_extend, _validate_setup, ctx, (), attempts=2)
        return built_world

    def run(self):
        stage_initial = bool(self.progress.get("stage_initial_proxy", False))
        plan_path = self.directory / "plan.json"
        if plan_path.exists():
            plan = valid_plan(read(plan_path))
        else:
            status("Neon Gemini 4 (low) 正在拆分故事并安排镜头。")
            planner = self.agent.plan
            if not stage_initial and not self.progress.get("initial_references"):
                planner = getattr(self.agent, "plan_with_opening", planner)
            plan = valid_plan(planner(self.story))
            write(plan_path, plan)
        state = copy.deepcopy(EMPTY_WORLD)
        initial_world_path = self.directory / "initial-world.json"
        seg1_accepted = (self.directory / "segment-01" / "accepted.json").is_file()
        if stage_initial and not seg1_accepted:
            if initial_world_path.is_file():
                cached_world = read(initial_world_path)
                state = valid_world(
                    cached_world,
                    connected=bool(cached_world.get("connections")),
                    strict_pure=True,
                )
            elif callable(getattr(type(self.agent), "_request", None)):
                state = self.build_initial_world(plan, granularity=self.progress.get("granularity"))
                write(initial_world_path, state)
                if not (self.directory / "world.json").is_file():
                    write(self.directory / "world.json", state)
        references = self.progress.get("initial_references", [])
        identities = plan.get("identities", [])
        identity_history = {}
        initial_colors = self.progress.get("initial_identity_colors", {})
        library_path = self.directory / "people.json"
        app_path = self.directory / "appearance.json"
        had_appearance = app_path.is_file()
        app_db = (
            load_run_appearance(self.directory, world=state, plan=plan, references=references)
            if had_appearance
            else build_appearance_db(
                state,
                references,
                identity_history,
                identities,
                initial_colors=initial_colors,
            )
        )
        if not app_path.exists():
            write(app_path, app_db)
        if not library_path.exists():
            write(library_path, appearance_library(state, references, identity_history, identities, appearance=app_db))
        if references and not (self.directory / "references.json").exists():
            write(self.directory / "references.json", references)
        outputs = []
        for index, segment in enumerate(plan["segments"], start=1):
            home = self.directory / f"segment-{index:02d}"
            accepted = home / "accepted.json"
            transition = segment_transition(segment, first=index == 1)
            was_accepted = accepted.exists()
            if was_accepted:
                result = read(accepted)
            else:
                prev_seg = plan["segments"][index - 2] if index > 1 else None
                if transition == "continue" and index > 1:
                    if prev_seg.get("trim_duration") is not None and _supports_kwarg(
                        self.previous_end_frame, "target_duration"
                    ):
                        prior_frame = self.previous_end_frame(
                            outputs[-1],
                            target_duration=prev_seg["trim_duration"],
                        )
                    else:
                        prior_frame = self.previous_end_frame(outputs[-1])
                else:
                    prior_frame = None
                result = self.generate_segment(index, segment, home, state, references,
                                               transition=transition, prior_frame=prior_frame,
                                               identities=identities, identity_history=identity_history,
                                               appearance=app_db, granularity=self.progress.get("granularity"))
                write(accepted, result)
            state, references = result["world"], result["references"]
            if had_appearance or not was_accepted:
                assert_pure_geometry_payload(state, label=f"Segment {index} world")
                pure_state = state
            else:
                pure_state, _ = normalize_legacy_world(state, identities=identities, references=references)
            valid_world(pure_state, connected=bool(pure_state.get("connections")), strict_pure=True)
            state = pure_state
            video = home / result["video"]
            clip = str(video.relative_to(self.directory))
            app_db = build_appearance_db(
                state,
                references,
                identity_history,
                identities,
                existing=app_db,
                initial_colors=initial_colors,
            )
            people, props = result.get("people"), result.get("props")
            if people is None or props is None:
                prepared = video.parent / "plan.json"
                prepared_plan = read(prepared) if prepared.is_file() else {"shots": []}
                if people is None:
                    people = modeled_people(state, prepared_plan, appearance=app_db)
                if props is None:
                    props = modeled_props(state, prepared_plan, appearance=app_db)
            for subject in [*people, *props]:
                identity_history.setdefault(subject["id"], []).extend(
                    {**scene, "clip": clip} for scene in subject["dynamic_scenes"])
            app_db = build_appearance_db(
                state,
                references,
                identity_history,
                identities,
                existing=app_db,
                initial_colors=initial_colors,
            )
            write(self.directory / "world.json", state)
            write(self.directory / "references.json", references)
            write(app_path, app_db)
            write(library_path, appearance_library(state, references, identity_history, identities, appearance=app_db))
            for number in (1, 2):
                discard_simulation(home / f"attempt-{number:02d}")
            outputs.append(video)
            state_row = {"segment": index, "entry_transition": transition,
                         "attempt": result["attempt"], "grade": result["grade"],
                         "video": clip}
            self.progress["segments"] = [row for row in self.progress["segments"] if row["segment"] < index]
            self.progress["segments"].append(state_row)
            write(self.progress_path, self.progress)
            status(f"片段 {index} 已接受，第 {result['attempt']} 版，"
                   f"{'审片通过' if result['grade']['pass'] else '保留审片偏差'}。")
        film = self.directory / "film.mp4"
        if not film.exists():
            has_trim = any(seg.get("trim_duration") is not None for seg in plan["segments"])
            if has_trim and _supports_kwarg(join, "durations"):
                join(outputs, film, durations=[seg.get("trim_duration", seg["duration"]) for seg in plan["segments"]])
            else:
                join(outputs, film)
        self.progress["film"] = film.name
        write(self.progress_path, self.progress)
        return film

    def generate_segment(self, index, segment, home, world, references, *, transition, prior_frame,
                         identities, identity_history, approved_plan=None, max_attempts=None, appearance=None,
                         granularity=None):
        if index > 1 and segment.get("split_reason") in CONTINUOUS_SPLIT_REASONS:
            transition = "continue"
        if transition == "continue" and prior_frame is None and index > 1:
            prev_acc = self.directory / f"segment-{index - 1:02d}" / "accepted.json"
            if prev_acc.is_file():
                prev_vid = prev_acc.parent / read(prev_acc)["video"]
                prev_trim = None
                plan_file = self.directory / "plan.json"
                if plan_file.is_file():
                    segs = read(plan_file).get("segments", [])
                    if index - 2 < len(segs):
                        prev_trim = segs[index - 2].get("trim_duration")
                if prev_trim is not None and _supports_kwarg(self.previous_end_frame, "target_duration"):
                    prior_frame = self.previous_end_frame(prev_vid, target_duration=prev_trim)
                else:
                    prior_frame = self.previous_end_frame(prev_vid)
        app = (
            appearance
            if appearance is not None
            else load_run_appearance(
                self.directory,
                world=world,
                plan={"identities": identities},
                references=references,
            )
        )
        previous = None
        fallback = None
        supports_prestage = hasattr(self.agent, "_invoke_once") or getattr(self.agent, "supports_initial_proxy", False)
        can_prestage_initial = (
            index == 1
            and approved_plan is None
            and bool(segment.get("prepared_opening"))
            and (len(segment["shots"]) > 1 or bool(self.progress.get("stage_initial_proxy", False)))
            and supports_prestage
        )
        first_direct = index == 1 and not can_prestage_initial
        attempt_limit = 1
        video_provider = self.progress.get("video_provider") or self.progress.get("provider", "minimax")
        if max_attempts is not None:
            if not 1 <= max_attempts <= attempt_limit:
                raise ValueError("Invalid H3 attempt limit for this segment.")
            attempt_limit = max_attempts
        if approved_plan is not None and (index == 1 or attempt_limit != 1):
            raise ValueError("An approved white-model take needs one guided H3 attempt.")
        catalogue = None
        previous_camera = None
        replan_reason = None
        best_proxy_fallback = None

        def _record_proxy_fallback(exc, cand_plan, cand_staging, cand_opening):
            nonlocal best_proxy_fallback
            cand = getattr(exc, "best_candidate", None)
            if not isinstance(cand, dict) or cand.get("variant") is None:
                return
            score = float(cand.get("score", -1e9))
            if best_proxy_fallback is None or score > best_proxy_fallback[0]:
                best_proxy_fallback = (
                    score,
                    copy.deepcopy(cand_plan),
                    copy.deepcopy(cand_staging),
                    copy.deepcopy(cand_opening),
                    cand,
                )

        takes = []

        def _video_take_score(entry):
            g = entry.get("grade") or {}
            score = 0.0
            if g.get("pass"):
                score += 100.0
            align = g.get("spatial_alignment")
            if align == "matched":
                score += 30.0
            elif align in (None, "unverifiable"):
                score += 10.0
            else:
                score -= 30.0
            score -= 25.0 * len(g.get("retry_issues") or ())
            mat_issues = sum(1 for row in (entry.get("review") or {}).get("issues", ()) if row.get("severity") == "material")
            score -= 20.0 * mat_issues
            cut_err = sum(abs(float(c.get("error_seconds", 0.0))) for c in (g.get("cut_errors") or ()))
            score -= 15.0 * cut_err
            return round(score, 3)

        for number in range(1, attempt_limit + 1):
            replan_reason = None
            best_proxy_fallback = None
            attempt = home / f"attempt-{number:02d}"
            attempt.mkdir(parents=True, exist_ok=True)
            journal = attempt / "submission.json"
            submission_state = read(journal).get("state") if journal.is_file() else None
            submitted = submission_state in ("creating", "uncertain", "submitted", "failed", "cancelled")
            sent = submitted or (attempt / "video.mp4").exists()
            prep_world = previous["candidate"] if previous else world
            seg_app = build_appearance_db(
                prep_world,
                references,
                identity_history,
                identities,
                existing=app,
                initial_colors=self.progress.get("initial_identity_colors"),
            )
            library = [
                {
                    "id": item["id"],
                    "kind": item["kind"],
                    "prompt_name": item["prompt_name"],
                    "color": item.get("identity_color") or item.get("color", ""),
                    "appearance": item["appearance"],
                    "appearance_reference_ids": [ref["id"] for ref in item["appearance_refs"]],
                    "recent_dynamic_scenes": item["dynamic_scenes"][-3:],
                }
                for item in appearance_library(
                    prep_world, references, identity_history, identities, appearance=seg_app
                )
            ]
            plan_path = attempt / "plan.json"
            source_path = attempt / "camera-source-plan.json"
            resume_plan = source_path if not sent and source_path.is_file() else plan_path
            saved_plan = read(resume_plan) if resume_plan.exists() else None
            if can_prestage_initial:
                connected = len({s["scene_id"] for s in segment["shots"]}) > 1
            else:
                connected = not first_direct and (not sent or bool(saved_plan and "connections" in saved_plan["setup"]))
            if approved_plan is not None:
                saved_plan = saved_plan or copy.deepcopy(approved_plan)
                connected = "connections" in prep_world
            proxy = None
            opening = None

            def stage_proxy(staging, plan):
                nonlocal opening
                if first_direct:
                    return None
                if sent:
                    original = attempt / "proxy.mp4"
                    if not original.is_file():
                        raise PipelineError(f"The white model originally sent for {attempt} is missing.")
                    return original
                write(source_path, plan)
                if opening is None:
                    opening = self.prepare_opening(attempt, plan, references, transition, prior_frame,
                                                   identities=identities, staging=staging, appearance=seg_app)
                status(f"正在从片段 {index} 的实际首帧拟合相机并渲染白模，第 {number} 版。")
                if _supports_kwarg(self.render_from_photo, "previous_camera"):
                    return self.render_from_photo(attempt, staging, plan, opening,
                                                  references=references, identities=identities, appearance=seg_app,
                                                  previous_camera=previous_camera)
                return self.render_from_photo(attempt, staging, plan, opening,
                                              references=references, identities=identities, appearance=seg_app)

            reuse_plan = saved_plan and (not connected or "connections" in saved_plan["setup"])
            if reuse_plan:
                plan = saved_plan
                for shot in plan["shots"]:
                    for track in shot["tracks"]:
                        track.pop("box_ranges", None)
                staging = normalize_prep(plan, segment, prep_world, references, first_direct, identities=identities,
                                         connected=connected)
                try:
                    proxy = stage_proxy(staging, plan)
                except ProxyQualityError as exc:
                    _record_proxy_fallback(exc, plan, staging, opening)
                    opening = None
                    if approved_plan is not None:
                        if best_proxy_fallback is not None:
                            _, plan, staging, opening, cand = best_proxy_fallback
                            proxy = self._commit_proxy_variant(
                                attempt, staging, plan, opening,
                                cand["world"], cand["plan"], cand["variant"], cand["decoded"],
                                cand.get("coverage"), cand.get("report") or {}, cand.get("camera") or plan["shots"][0]["camera"][0],
                                forced_best=True, forced_reason=cand.get("reason", ""),
                            )
                            if not sent:
                                write(plan_path, plan)
                            status(f"片段 {index} 白模质检重试已耗尽，选取最佳候选白模放行（score={best_proxy_fallback[0]:.1f}）。")
                        else:
                            raise
                    else:
                        replan_reason = str(exc)
                        reuse_plan = False
                else:
                    if proxy and not sent:
                        write(plan_path, plan)
            if not reuse_plan:
                status(f"Google Harness (Neon Gemini 4, low) 正在准备片段 {index}，第 {number} 版。")
                retrieval = None
                available = references
                if can_prestage_initial and not references:
                    retrieval = {
                        "opening": [],
                        "video": [],
                        "selected": [],
                    }
                    available = []
                    panels = []
                elif hasattr(self.agent, "retrieve"):
                    from .reference_agent import selected_sheet
                    folder = attempt / "retrieval"
                    retrieval = validate_retrieval_output(
                        self.agent.retrieve(self.directory, references, segment, prep_world, identities,
                                            folder, transition=transition, purpose="prepare",
                                            repair=previous["review"] if previous else None)
                    )
                    available = retrieval["selected"]
                    panels = selected_sheet(self.directory, available, folder)
                else:
                    if catalogue is None:
                        catalogue = self.reference_catalogue(index, references)
                    panels = list(catalogue)
                if prior_frame and not can_prestage_initial:
                    panels.append(prior_frame)
                    trajectory = prior_frame.parents[2] / "camera_trajectory.json"
                    if trajectory.is_file():
                        last = read(trajectory)["trajectory"][-1]
                        previous_camera = {key: last[key] for key in ("position", "target", "fov")}
                reference_cameras = {}
                if index > 1:
                    for seg_idx in range(1, index):
                        seg_dir = self.directory / f"segment-{seg_idx:02d}"
                        seg_acc_path = seg_dir / "accepted.json"
                        seg_acc = read(seg_acc_path) if seg_acc_path.is_file() else {}
                        att_num = seg_acc.get("attempt") or 1
                        att_dir = seg_dir / f"attempt-{int(att_num):02d}"
                        if not att_dir.is_dir():
                            att_dir = seg_dir / "attempt-01"
                        traj_path = att_dir / "camera_trajectory.json"
                        open_cam_path = att_dir / "opening-camera.json"
                        start_cam = None
                        end_cam = None
                        if traj_path.is_file():
                            traj_rows = read(traj_path).get("trajectory") or ()
                            if traj_rows:
                                start_cam = {k: traj_rows[0][k] for k in ("position", "target", "fov") if k in traj_rows[0]}
                                end_cam = {k: traj_rows[-1][k] for k in ("position", "target", "fov") if k in traj_rows[-1]}
                        if start_cam is None and open_cam_path.is_file():
                            oc_cam = read(open_cam_path).get("camera")
                            if isinstance(oc_cam, dict) and all(k in oc_cam for k in ("position", "target", "fov")):
                                start_cam = {k: oc_cam[k] for k in ("position", "target", "fov")}
                        if seg_idx == 1 and start_cam is None:
                            seg1_photo = att_dir / "opening-frame.png"
                            obs_plan = seg_acc.get("observed_camera_plan")
                            if (
                                seg1_photo.is_file()
                                and isinstance(obs_plan, dict)
                                and obs_plan.get("shots")
                                and obs_plan["shots"][0].get("camera")
                            ):
                                if hasattr(self.agent, "_invoke_once"):
                                    try:
                                        from .opening_camera import fit_opening_camera
                                        seg1_world = seg_acc.get("world") or prep_world
                                        fitted_cam, fitted_report = (
                                            fit_opening_camera(self.agent, seg1_world, obs_plan, seg1_photo, att_dir, appearance=seg_app)
                                            if _supports_kwarg(fit_opening_camera, "appearance")
                                            else fit_opening_camera(self.agent, seg1_world, obs_plan, seg1_photo, att_dir)
                                        )
                                        write(open_cam_path, fitted_report)
                                        start_cam = {k: fitted_cam[k] for k in ("position", "target", "fov")}
                                    except Exception:
                                        raw_c = obs_plan["shots"][0]["camera"][0]
                                        start_cam = {k: raw_c[k] for k in ("position", "target", "fov")}
                                else:
                                    raw_c = obs_plan["shots"][0]["camera"][0]
                                    start_cam = {k: raw_c[k] for k in ("position", "target", "fov")}
                            elif isinstance(obs_plan, dict) and obs_plan.get("shots") and obs_plan["shots"][0].get("camera"):
                                raw_c = obs_plan["shots"][0]["camera"][0]
                                start_cam = {k: raw_c[k] for k in ("position", "target", "fov")}
                        if seg_idx == 1 and start_cam is not None:
                            reference_cameras["segment_01"] = start_cam
                        if seg_idx == index - 1:
                            if start_cam is not None:
                                reference_cameras["previous_segment_start"] = start_cam
                            if end_cam is not None:
                                reference_cameras["previous_segment_end"] = end_cam
                            elif start_cam is not None and not traj_path.is_file():
                                reference_cameras["previous_segment_end"] = start_cam
                metadata = [{k: v for k, v in ref.items() if k != "file"} for ref in available]
                context = {"story": self.story, "segment": segment, "world": prep_world,
                           "reference_candidates": metadata,
                           "initial": first_direct, "entry_transition": transition,
                           "_validation_log": str(attempt / "validation.jsonl"),
                           "previous_end_frame_attachment": len(panels) if (prior_frame and not can_prestage_initial) else None,
                           "identities": identities, "appearance": seg_app, "appearance_library": library,
                           **({"granularity": granularity} if granularity is not None else {})}
                if reference_cameras:
                    context["reference_cameras"] = reference_cameras
                if retrieval is not None:
                    for tile, item in enumerate(metadata, 1):
                        item.update(attachment=1, tile=tile)
                    selected_ids = {item["id"] for item in available}
                    context["appearance_library"] = [
                        {**item, "appearance_reference_ids": [ref for ref in item["appearance_reference_ids"]
                                                              if ref in selected_ids]} for item in library]
                    context["retrieval"] = {role: retrieval[role] for role in ("opening", "video")}
                    context["_geometry_checkpoint"] = str(attempt / "staging-geometry.json")
                if previous_camera:
                    context["previous_proxy_end_camera"] = previous_camera
                if previous:
                    context.update(prior_plan=previous["plan"], review={
                        key: previous["review"][key] for key in ("observed_cuts", "issues", "observations")},
                                   prior_grade=previous["grade"])
                if replan_reason:
                    context["validation_error"] = replan_reason
                def validate(plan):
                    nonlocal opening
                    if can_prestage_initial and not references:
                        plan["references"] = []
                    elif retrieval is not None:
                        plan["references"] = retrieval["video"]
                        plan["opening_frame"]["reference_ids"] = [item["reference_id"] for item in retrieval["opening"]]
                    if opening is not None:
                        plan["opening_frame"] = {
                            "description": opening["description"],
                            "reference_ids": list(opening.get("reference_ids", [])),
                        }
                    staging = normalize_prep(plan, segment, prep_world, references, first_direct, identities=identities,
                                             connected=connected)
                    chosen = [] if first_direct else self.selected(plan, references)
                    compile_prompt(plan, chosen, staging, not first_direct, opening_transition=transition,
                                   identities=identities, appearance=seg_app, video_provider=video_provider)
                    try:
                        return staging, stage_proxy(staging, plan)
                    except ProxyQualityError as exc:
                        _record_proxy_fallback(exc, plan, staging, opening)
                        opening = None
                        raise InvalidModelData(str(exc)) from exc
                try:
                    plan, (staging, proxy) = with_model_validation(
                        self.agent.prepare, validate, context, panels, attempts=3)
                except PipelineError:
                    if best_proxy_fallback is None:
                        raise
                    fb_score, plan, staging, opening, cand = best_proxy_fallback
                    proxy = self._commit_proxy_variant(
                        attempt, staging, plan, opening,
                        cand["world"], cand["plan"], cand["variant"], cand["decoded"],
                        cand.get("coverage"), cand.get("report") or {},
                        cand.get("camera") or plan["shots"][0]["camera"][0],
                        forced_best=True, forced_reason=cand.get("reason", ""),
                    )
                    status(f"片段 {index} 白模质检重试已耗尽，选取最佳候选白模放行（score={fb_score:.1f}）。")
                write(plan_path, plan)
            prompt_path = attempt / "prompt.txt"
            conditions_path = attempt / "conditions.json"
            conditions = read(conditions_path) if conditions_path.exists() else {}
            people = modeled_people(staging, plan, appearance=seg_app)
            props = modeled_props(staging, plan, appearance=seg_app)
            if conditions and sent:
                prompt = prompt_path.read_text(encoding="utf-8")
                chosen = conditions["references"]
                opening = conditions.get("opening_frame")
                people = conditions.get("people", people)
                props = conditions.get("props", props)
                layout = read(attempt / "screen-guidance.json") if (attempt / "screen-guidance.json").is_file() else None
            else:
                chosen = [] if first_direct else self.selected(plan, references)[:8]
                cast_receipt = self.progress.get("ark_cast_openings", {}).get(home.name)
                if (
                    self.progress.get("video_provider") == "ark"
                    and cast_receipt
                    and transition != "continue"
                    and prior_frame is None
                ):
                    receipt_path = self.directory / cast_receipt
                    origin = read(receipt_path)
                    still = (receipt_path.parent / origin["file"]).resolve(strict=True)
                    if still.parent != receipt_path.parent or not origin["model"].startswith("doubao-seedream-"):
                        raise PipelineError("The Ark cast opening needs the first-party Seedream image receipt.")
                    props_by_id = {e["id"] for e in identities if e["kind"] == "prop"}
                    chosen = [r for r in chosen if r["kind"] == "identity" and r["target_id"] in props_by_id]
                    opening = {"source": "ark-seedream", "file": str(still.relative_to(self.directory)),
                               "description": origin["prompt"], "provider_receipt": cast_receipt,
                               "entry_transition": transition, "reference_ids": [],
                               "guide_layout": (opening or {}).get("layout_frame")}
                elif video_provider == "ark":
                    people_by_id = {e["id"] for e in identities if e["kind"] == "person"}
                    keep_person_refs = (
                        os.environ.get("CODE_MOVIES_BEAR_HEAD", "").strip().lower() in ("1", "true", "yes", "on")
                        or os.environ.get("CODE_MOVIES_KEEP_PERSON_REFS", "").strip().lower() in ("1", "true", "yes", "on")
                    )
                    if not keep_person_refs:
                        chosen = [
                            r for r in chosen
                            if not (
                                r["kind"] == "identity"
                                and r["target_id"] in people_by_id
                                and not (self.directory / r["file"]).with_name(Path(r["file"]).name + ".ark-origin.json").is_file()
                            )
                        ]
                    else:
                        # Ensure every character appearing in this segment brings their earliest/best library portrait to Seedance!
                        seg_person_ids = [
                            eid for eid in dict.fromkeys(
                                eid
                                for sh in plan.get("shots", ())
                                for eid in (*(sh.get("identity_ids") or ()), *(t.get("entity_id") for t in sh.get("tracks", ()) if t.get("entity_id")))
                            )
                            if eid in people_by_id
                        ]
                        have_person_targets = {r.get("target_id") for r in chosen if r.get("kind") == "identity"}
                        for pid in seg_person_ids:
                            if pid in have_person_targets:
                                continue
                            cand_refs = [r for r in references if r.get("kind") == "identity" and r.get("target_id") == pid]
                            if not cand_refs:
                                continue
                            # Prefer Segment-1 front/three-quarter portraits over later or silhouetted views
                            def _ref_rank(r):
                                rid_s = str(r.get("id", ""))
                                vw = str(r.get("view", "")).lower()
                                is_seg1 = 0 if rid_s.startswith("segment-01-") else 1
                                is_bad = 1 if any(k in vw for k in ("silhouette", "back", "rear", "behind")) else 0
                                is_front = 0 if any(k in vw for k in ("front", "facing camera", "three-quarter", "face")) else 1
                                return (is_seg1, is_bad, is_front, rid_s)
                            best_ref = sorted(cand_refs, key=_ref_rank)[0]
                            chosen.insert(0, best_ref)
                            have_person_targets.add(pid)
                    chosen = prune_ark_video_references(
                        chosen,
                        segment,
                        transition,
                        opening=opening,
                        plan=plan,
                        keep_person_ids=people_by_id if keep_person_refs else (),
                    )[:6]
                retry_directives = None
                if previous is not None and proxy is not None:
                    retry_kinds = {i.get("retry_kind") for i in previous["grade"]["retry_issues"]}
                    if retry_kinds & {"proxy_nonadherence", "cut_mismatch"}:
                        if video_provider == "ark" and "identity_mismatch" not in retry_kinds and opening is not None:
                            chosen = []
                        if video_provider == "ark":
                            retry_directives = (
                                "RETRY CORRECTION: The previous take departed from the white-model guide or cut timing. "
                                "Strictly lock camera position, focal length, framing width, subject positions, and depth order "
                                "to @Video1 and @Image1; hit exact planned cut timestamps and eliminate any spurious mid-shot cuts."
                            )
                        else:
                            retry_directives = (
                                "RETRY CORRECTION: The previous take departed from the white-model guide or cut timing. "
                                "Strictly lock camera position, focal length, framing width, subject positions, and depth order "
                                "to <Video 1> and <Picture 1>; hit exact planned cut timestamps and eliminate any spurious mid-shot cuts."
                            )
                layout = None
                if proxy:
                    from .screen_guidance import screen_guidance
                    layout = (
                        screen_guidance(proxy, plan, staging, appearance=seg_app)
                        if _supports_kwarg(screen_guidance, "appearance")
                        else screen_guidance(proxy, plan, staging)
                    )
                    write(attempt / "screen-guidance.json", layout)
                prompt = compile_prompt(plan, chosen, staging, bool(proxy), opening_transition=transition,
                                        identities=identities, screen_layout=layout, appearance=seg_app,
                                        video_provider=video_provider, retry_directives=retry_directives)
                if opening is None:
                    if sent:
                        raise PipelineError(f"Missing the original conditions for the submitted take in {attempt}.")
                    opening = self.prepare_opening(attempt, plan, references, transition, prior_frame,
                                                   identities=identities, appearance=seg_app)
                prompt = self._maybe_refine_video_prompt(attempt, prompt, proxy, opening, plan, layout)
                prompt_path.write_text(prompt, encoding="utf-8")
                write(conditions_path, {"references": chosen, "proxy": proxy.name if proxy else None,
                                        "proxy_version": PROXY_VERSION, "prompt_version": PROMPT_VERSION,
                                        "guide_verification": "guide-repair.json" if proxy else None,
                                        "screen_guidance": "screen-guidance.json" if layout else None,
                                        "opening_frame": opening, "people": people, "props": props})
            try:
                max_rerolls = 3
                for sensitive_reroll in range(max_rerolls + 1):
                    first_frame = self.directory / opening["file"] if opening else None
                    try:
                        video = self.generate_video(attempt, prompt, chosen, proxy, segment["duration"], first_frame=first_frame)
                        break
                    except SensitiveContentError as exc:
                        if sensitive_reroll >= max_rerolls:
                            raise
                        ref_offset = 2 if opening else 1
                        if exc.content_index is not None and exc.content_index >= ref_offset and (exc.content_index - ref_offset) < len(chosen):
                            dropped = chosen.pop(exc.content_index - ref_offset)
                            status(f"片段 {index} 参考图 {dropped.get('id', exc.content_index)} 触发安全过滤，移除后重试。")
                        elif opening:
                            is_raw_continuation = opening.get("source") not in ("ark-seedream", "gpt-image")
                            rejected_dir = attempt / f"opening-rejected-{sensitive_reroll + 1}"
                            extra_files = [
                                attempt / "submission.json",
                                attempt / "opening-cut-reroll.json",
                            ]
                            if proxy is not None:
                                extra_files.extend((
                                    attempt / "ark-video-reference.json",
                                    attempt / "ark-inputs.json",
                                ))
                            self._archive_opening_artifacts(
                                attempt,
                                opening,
                                rejected_dir,
                                extra_files=extra_files,
                            )
                            spec = dict(plan.get("opening_frame") or {
                                "description": f"{plan['prompt']}\nOpening composition: {plan['shots'][0]['description']}",
                                "reference_ids": [],
                            })
                            if is_raw_continuation:
                                id_kinds = {e["id"]: e["kind"] for e in identities}
                                by_ref = {r["id"]: r for r in references}
                                spec["reference_ids"] = [
                                    rid for rid in spec.get("reference_ids", [])
                                    if not (
                                        by_ref.get(rid, {}).get("kind") == "identity"
                                        and id_kinds.get(by_ref[rid].get("target_id")) == "person"
                                        and not (self.directory / by_ref[rid]["file"]).with_name(
                                            Path(by_ref[rid]["file"]).name + ".ark-origin.json"
                                        ).is_file()
                                    )
                                ]
                            has_seed_framing = proxy is not None or bool(opening.get("seed_frame"))
                            if sensitive_reroll == 0:
                                if has_seed_framing:
                                    spec["description"] = (
                                        "Stylized fictional film characters (non-photorealistic likeness, "
                                        "no identifiable real-person portrait face, no copyrighted brands or logos), "
                                        "strictly preserving Image 1's exact camera viewpoint, distance, and framing. "
                                        + spec["description"]
                                    )
                                else:
                                    spec["description"] = (
                                        "Wider medium-wide cinematic framing with softer side/three-quarter angle, "
                                        "stylized fictional film characters (non-photorealistic likeness, no close-up portrait face, "
                                        "no copyrighted brands or logos). " + spec["description"]
                                    )
                            elif sensitive_reroll == 1:
                                spec["reference_ids"] = []
                                if has_seed_framing:
                                    spec["description"] = (
                                        "Non-photorealistic stylized illustrated cinema frame (fictional stylized characters, "
                                        "NO real human photography or identifiable portrait faces), preserving Image 1's "
                                        "exact camera framing. " + spec["description"]
                                    )
                                else:
                                    spec["description"] = (
                                        "Non-photorealistic stylized illustrated cinema frame (fictional stylized characters, "
                                        "NO real human photography or identifiable portrait faces), distant or profile framing. "
                                        + spec["description"]
                                    )
                            else:
                                spec["reference_ids"] = []
                                if has_seed_framing:
                                    spec["description"] = (
                                        "Stylized 2D/3D painterly graphic-novel animation frame with simplified fictional faces "
                                        "slightly turned or shadowed, zero real-person photo likeness, preserving Image 1's exact framing. "
                                        + spec["description"]
                                    )
                                else:
                                    spec["description"] = (
                                        "Stylized 2D/3D painterly graphic-novel animation frame with simplified fictional faces "
                                        "slightly turned or shadowed, zero real-person photo likeness, distant or profile view. "
                                        + spec["description"]
                                    )
                            plan["opening_frame"] = spec
                            write(plan_path, plan)
                            opening = self.prepare_opening(
                                attempt, plan, references, transition,
                                None if is_raw_continuation else prior_frame,
                                identities=identities,
                                staging=staging if proxy is not None else None,
                                appearance=seg_app,
                                allow_synthetic_continuation=is_raw_continuation,
                                pin_scene_ref=False,
                            )
                            if proxy is not None:
                                if _supports_kwarg(self.render_from_photo, "previous_camera"):
                                    proxy = self.render_from_photo(
                                        attempt, staging, plan, opening,
                                        references=references, identities=identities, appearance=seg_app,
                                        previous_camera=previous_camera,
                                    )
                                else:
                                    proxy = self.render_from_photo(
                                        attempt, staging, plan, opening,
                                        references=references, identities=identities, appearance=seg_app,
                                    )
                                from .screen_guidance import screen_guidance
                                layout = (
                                    screen_guidance(proxy, plan, staging, appearance=seg_app)
                                    if _supports_kwarg(screen_guidance, "appearance")
                                    else screen_guidance(proxy, plan, staging)
                                )
                                write(attempt / "screen-guidance.json", layout)
                        else:
                            raise
                        (attempt / "submission.json").unlink(missing_ok=True)
                        prompt = compile_prompt(
                            plan, chosen, staging, bool(proxy), opening_transition=transition,
                            identities=identities, screen_layout=layout, appearance=seg_app,
                            video_provider=video_provider, retry_directives=retry_directives,
                        )
                        prompt = self._maybe_refine_video_prompt(attempt, prompt, proxy, opening, plan, layout)
                        prompt_path.write_text(prompt, encoding="utf-8")
                        write(conditions_path, {
                            "references": chosen, "proxy": proxy.name if proxy else None,
                            "proxy_version": PROXY_VERSION, "prompt_version": PROMPT_VERSION,
                            "guide_verification": "guide-repair.json" if proxy else None,
                            "screen_guidance": "screen-guidance.json" if layout else None,
                            "opening_frame": opening, "people": people, "props": props,
                        })
                known_identities = (
                    None
                    if (index == 1 and proxy is not None)
                    else {ref["target_id"] for ref in references if ref["kind"] == "identity"}
                )
                review_world = world
                if can_prestage_initial and proxy is not None:
                    review_world = staging
                elif connected:
                    moving = {track["entity_id"] for shot in plan["shots"] for track in shot["tracks"]}
                    surroundings = [entity for entity in staging["entities"]
                                    if entity["kind"] == "architecture" or
                                    (entity["kind"] == "prop" and entity["id"] not in moving)]
                    review_world = overlay(world, {**staging, "entities": surroundings}, identities=identities)
                timeline = review_plan(plan, review_world, staging)
                review, candidate, grade = self.review_video(
                    attempt, video, proxy, review_world, timeline, chosen, opening,
                    known_identities=known_identities, identities=identities, library=library, connected=connected,
                    appearance=seg_app)
            except UnusableVideo as exc:
                if fallback is not None:
                    status(f"片段 {index} 重试未产出可播放视频，保留第一版。")
                    fallback["review"]["observations"] += f"\n{exc}"
                    return self.accepted(home, fallback, references, identities=identities, appearance=seg_app, granularity=granularity)
                if number < attempt_limit:
                    continue
                raise
            cand_app = build_appearance_db(
                candidate,
                references,
                identity_history,
                identities,
                existing=seg_app,
                initial_colors=self.progress.get("initial_identity_colors"),
            )
            previous = {"review": review, "plan": plan, "candidate": candidate,
                        "grade": grade, "video": video, "attempt": number,
                        "cand_app": cand_app,
                        "people": people if proxy else modeled_people(candidate, plan, appearance=cand_app),
                        "props": props if proxy else modeled_props(candidate, plan, appearance=cand_app)}
            takes.append(previous)
            fallback = previous
            if not grade["retry_issues"]:
                return self.accepted(home, previous, references, identities=identities, appearance=cand_app, granularity=granularity)
            if number == attempt_limit:
                best_take = max(takes, key=_video_take_score)
                if len(takes) > 1 and best_take is not previous:
                    status(f"片段 {index} 重试结束仍存在偏差，择优选取第 {best_take['attempt']} 版放行。")
                return self.accepted(home, best_take, references, identities=identities,
                                     appearance=best_take.get("cand_app") or cand_app, granularity=granularity)
            categories = "、".join(sorted({issue["retry_kind"] for issue in grade["retry_issues"]}))
            status(f"片段 {index} 检出严重问题（{categories}），进入一次修订。")
        raise PipelineError(f"Segment {index} has no usable video.")

    def _maybe_refine_video_prompt(self, attempt, prompt, proxy, opening, plan, layout):
        """Refine compiled video prompt against actual rendered proxy and opening frames."""
        if proxy is None or opening is None:
            return prompt
        if not (hasattr(self.agent, "refine_prompt") or hasattr(self.agent, "_request")):
            return prompt
        proxy_path = Path(proxy)
        opening_rel = opening.get("file") if isinstance(opening, dict) else None
        if not opening_rel:
            return prompt
        opening_path = self.directory / opening_rel
        if not proxy_path.is_file() or not opening_path.is_file():
            return prompt
        (Path(attempt) / "prompt-raw.txt").write_text(prompt, encoding="utf-8")
        from .prompt_refine import refine_video_prompt
        refined, report = refine_video_prompt(
            self.agent, attempt, prompt, proxy_path, opening_path, plan, screen_layout=layout,
        )
        if report.get("changed"):
            removed = ", ".join(report.get("removed_offscreen_items") or []) or "invisible claims"
            status(f"已依据实际渲染视角微调视频提示词（移除未出镜描述：{removed}）。")
        return refined

    def previous_end_frame(self, video, *, target_duration=None):
        evidence_path = video.parent / "evidence.json"
        directory = video.parent / "frames" / "output"
        count = None
        if evidence_path.is_file():
            manifest = read(evidence_path)
            if manifest.get("frame_count"):
                count = int(manifest["frame_count"])
        if count is None:
            count, _ = inspect_video(video)
        if not count:
            raise PipelineError(f"Could not extract the previous clip's last frame from {video}.")
        target_index = count - 1
        if target_duration is not None:
            target_index = min(target_index, max(0, round(float(target_duration) * FPS) - 1))
        frame = directory / f"{target_index:04d}.png"
        if frame.is_file():
            return frame
        extracted = extract(video, [target_index], directory).get(target_index)
        if extracted is None:
            raise PipelineError(f"Could not extract the previous clip's last frame from {video}.")
        return extracted

    def _archive_opening_artifacts(self, attempt, opening, archive_dir, *, extra_files=()):
        attempt = Path(attempt).resolve()
        archive_dir = Path(archive_dir)
        archive_dir.mkdir(parents=True, exist_ok=True)
        repair_dir = attempt / "opening-repair"
        if repair_dir.is_dir():
            dest_repair = archive_dir / "opening-repair"
            if dest_repair.exists():
                shutil.rmtree(dest_repair)
            shutil.move(str(repair_dir), str(dest_repair))

        image_paths = []
        if opening:
            for key in ("file", "original_unaligned_file"):
                rel = opening.get(key)
                if rel:
                    image_paths.append(self.directory / rel)
        image_paths.extend((
            attempt / "opening-frame.png",
            attempt / "photo-first" / "opening-frame.png",
        ))
        candidates = []
        for img_path in image_paths:
            candidates.extend((
                img_path,
                img_path.with_suffix(".ark.json"),
                img_path.with_suffix(".atlas.json"),
                img_path.with_name(img_path.name + ".ark.json"),
                img_path.with_name(img_path.name + ".atlas.json"),
                img_path.with_name(img_path.name + ".ark-origin.json"),
            ))
        candidates.extend((
            attempt / "opening-source.json",
            attempt / "generation-started.json",
            attempt / "photo-first" / "generation-started.json",
            *extra_files,
        ))
        moved = set()
        for artifact in candidates:
            artifact = Path(artifact)
            if not artifact.is_file():
                continue
            resolved = artifact.resolve()
            if resolved in moved:
                continue
            moved.add(resolved)
            try:
                rel = resolved.relative_to(attempt)
                dest = archive_dir / rel
            except ValueError:
                dest = archive_dir / artifact.name
                if dest.exists():
                    stem, suffix = artifact.stem, artifact.suffix
                    idx = 1
                    while dest.exists():
                        dest = archive_dir / f"{stem}-{idx}{suffix}"
                        idx += 1
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(artifact), str(dest))

    def _fallback_opening_camera(self, plan, opening, previous_camera, reason):
        raw_cam = None
        if isinstance(opening, dict) and opening.get("seed_frame"):
            seed_cam_path = (self.directory / opening["seed_frame"]).parent / "camera.json"
            if seed_cam_path.is_file():
                candidate = read(seed_cam_path)
                if all(k in candidate for k in ("position", "target", "fov")):
                    raw_cam = candidate
        if raw_cam is None and previous_camera and isinstance(opening, dict) and opening.get("entry_transition") == "continue":
            raw_cam = previous_camera
        if raw_cam is None and plan.get("shots") and plan["shots"][0].get("camera"):
            raw_cam = plan["shots"][0]["camera"][0]
        if raw_cam is None:
            raw_cam = previous_camera or {"position": [0.0, 1.5, 3.5], "target": [0.0, 1.1, 0.0], "fov": 45}
        fallback_camera = {
            "position": list(raw_cam["position"]),
            "target": list(raw_cam["target"]),
            "fov": raw_cam["fov"],
        }
        return plan, fallback_camera, {
            "camera": fallback_camera,
            "matches": [],
            "continuation_camera_preserved": True,
            "pose_source": "seed_camera_fallback",
            "fallback_reason": str(reason),
        }

    def _reroll_cut_opening(self, attempt, staging, plan, opening, references, transition_kind,
                            *, identities=(), appearance=None):
        from .opening_alignment import verify_seed_alignment
        from .opening_camera import OpeningPhotoMismatch, fit_opening_camera

        reroll_marker = attempt / "opening-cut-reroll.json"
        unfit_idx = 1
        while (attempt / f"opening-unfit-{unfit_idx:02d}").exists():
            unfit_idx += 1
        unfit_dir = attempt / f"opening-unfit-{unfit_idx:02d}"
        self._archive_opening_artifacts(attempt, opening, unfit_dir)
        write(reroll_marker, {"original_opening": opening["file"]})
        rerolled_plan = copy.deepcopy(plan)
        rerolled_plan["opening_frame"] = {
            "description": (
                "Strictly preserve Image 1's exact camera focal length, subject positions, "
                "and framing margins. " + opening.get("description", "")
            ),
            "reference_ids": list(opening.get("reference_ids", [])),
        }
        replacement = self.prepare_opening(
            attempt, rerolled_plan, references, transition_kind, None,
            identities=identities, staging=staging, appearance=appearance,
        )
        try:
            camera, report = (
                fit_opening_camera(
                    self.agent, staging, rerolled_plan, self.directory / replacement["file"],
                    attempt, appearance=appearance,
                )
                if appearance is not None and _supports_kwarg(fit_opening_camera, "appearance")
                else fit_opening_camera(
                    self.agent, staging, rerolled_plan, self.directory / replacement["file"], attempt
                )
            )
            if replacement.get("seed_frame"):
                seed_check = verify_seed_alignment(
                    report, max_seed_median_error_pp=6.5, max_fit_median_error_pp=3.5,
                )
                if not seed_check["aligned"]:
                    if report.get("pose_source") == "approximate_6dof_fit":
                        opening.clear()
                        opening.update(replacement)
                        _, fb_cam, fb_rep = self._fallback_opening_camera(
                            rerolled_plan, opening, None, "; ".join(seed_check["issues"])
                        )
                        return rerolled_plan, fb_cam, {**fb_rep, "rerolled_cut_opening": True}
                    report = {**report, "seed_drift_accepted": seed_check["issues"]}
        except (OpeningPhotoMismatch, PipelineError, RuntimeError, ValueError) as exc:
            opening.clear()
            opening.update(replacement)
            _, fb_cam, fb_rep = self._fallback_opening_camera(rerolled_plan, opening, None, exc)
            return rerolled_plan, fb_cam, {**fb_rep, "rerolled_cut_opening": True}
        opening.clear()
        opening.update(replacement)
        return rerolled_plan, camera, {**report, "rerolled_cut_opening": True}

    def fit_guided_opening(self, attempt, staging, plan, opening, references, identities, *,
                           appearance=None, previous_camera=None):
        from .opening_alignment import verify_seed_alignment
        from .opening_camera import OpeningPhotoMismatch, fit_opening_camera
        from .camera_retarget import retarget_first_shot

        photo = self.directory / opening["file"]
        transition_kind = opening.get("entry_transition")
        cut = (
            transition_kind in ("cut", "opening")
            or bool(opening.get("synthetic_continuation"))
        ) and opening.get("source") in ("gpt-image", "ark-seedream")
        repair = attempt / "opening-repair"
        choice_path = repair / "choice.json"

        if not cut or not choice_path.is_file():
            try:
                camera, report = (
                    fit_opening_camera(self.agent, staging, plan, photo, attempt, appearance=appearance)
                    if appearance is not None and _supports_kwarg(fit_opening_camera, "appearance")
                    else fit_opening_camera(self.agent, staging, plan, photo, attempt)
                )
                if cut and opening.get("seed_frame"):
                    reroll_marker = attempt / "opening-cut-reroll.json"
                    seed_check = verify_seed_alignment(
                        report,
                        max_seed_median_error_pp=6.5 if reroll_marker.is_file() else 4.5,
                        max_fit_median_error_pp=3.5 if reroll_marker.is_file() else 3.0,
                    )
                    if not seed_check["aligned"]:
                        if report.get("pose_source") == "approximate_6dof_fit":
                            return self._fallback_opening_camera(
                                plan, opening, previous_camera, "; ".join(seed_check["issues"])
                            )
                        report = {**report, "seed_drift_accepted": seed_check["issues"]}
                return plan, camera, report
            except (OpeningPhotoMismatch, PipelineError, RuntimeError, ValueError) as exc:
                return self._fallback_opening_camera(plan, opening, previous_camera, exc)
        else:
            choice = read(choice_path)
        binding = hashlib.sha256(json.dumps([staging, plan, opening["file"]], sort_keys=True).encode()
                                 + photo.read_bytes()).hexdigest()
        if choice_path.is_file():
            if choice.get("source_fingerprint") != binding:
                raise PipelineError("The saved opening repair belongs to a different scene or source plan.")
        else:
            choice = {**choice, "source_fingerprint": binding, "original_opening": opening["file"]}
            write(choice_path, choice)
        repaired_plan = retarget_first_shot(plan, choice["camera"], staging=staging)
        repaired_plan["opening_frame"] = {"description": opening["description"],
                                          "reference_ids": list(opening.get("reference_ids", []))}
        roles = {entity["id"]: prompt_name(entity, appearance=appearance or identities) for entity in staging["entities"]}
        depth_order = [roles[eid] for eid in choice.get("near_to_far", []) if eid in roles]
        replacement = self.prepare_opening(repair, repaired_plan, references, transition_kind, None,
                                           identities=identities, staging=staging, appearance=appearance, repair_of={
            "original_opening": opening["file"],
            "original_receipt": str((attempt / "opening-source.json").relative_to(self.directory)),
            "camera_selection": str(choice_path.relative_to(self.directory)),
            "near_to_far": depth_order})
        try:
            camera, report = (
                fit_opening_camera(
                    self.agent, staging, repaired_plan, self.directory / replacement["file"], attempt, appearance=appearance
                )
                if appearance is not None and _supports_kwarg(fit_opening_camera, "appearance")
                else fit_opening_camera(
                    self.agent, staging, repaired_plan, self.directory / replacement["file"], attempt
                )
            )
            if cut and replacement.get("seed_frame"):
                seed_check = verify_seed_alignment(
                    report, max_seed_median_error_pp=6.5, max_fit_median_error_pp=3.5,
                )
                if not seed_check["aligned"]:
                    if report.get("pose_source") == "approximate_6dof_fit":
                        opening.clear()
                        opening.update(replacement)
                        _, fb_cam, fb_rep = self._fallback_opening_camera(
                            repaired_plan, opening, previous_camera, "; ".join(seed_check["issues"])
                        )
                        return repaired_plan, fb_cam, {
                            **fb_rep,
                            "repaired_from": choice["original_opening"],
                            "repair_selection": str(choice_path.relative_to(self.directory)),
                        }
                    report = {**report, "seed_drift_accepted": seed_check["issues"]}
        except (OpeningPhotoMismatch, PipelineError, RuntimeError, ValueError) as exc:
            opening.clear()
            opening.update(replacement)
            _, fb_cam, fb_rep = self._fallback_opening_camera(repaired_plan, opening, previous_camera, exc)
            return repaired_plan, fb_cam, {
                **fb_rep,
                "repaired_from": choice["original_opening"],
                "repair_selection": str(choice_path.relative_to(self.directory)),
            }
        opening.clear()
        opening.update(replacement)
        report = {**report, "repaired_from": choice["original_opening"],
                  "repair_selection": str(choice_path.relative_to(self.directory))}
        return repaired_plan, camera, report

    def _continuation_occluder_hint(self, fitted_plan, staging):
        shots = (fitted_plan or {}).get("shots") or ()
        if not shots or not shots[0].get("camera"):
            return ""
        cam0 = shots[0]["camera"][0]
        pos = cam0.get("position")
        target = cam0.get("target")
        fov = cam0.get("fov")
        if not (pos and target and fov and len(pos) == 3 and len(target) == 3):
            return ""
        cam_dist = math.dist(pos, target)
        if cam_dist <= 0.05:
            return ""
        try:
            from .opening_camera import _angles, _screen
            yaw, pitch = _angles(cam0)
        except Exception:
            return ""
        entities_by_id = {e["id"]: e for e in (staging or {}).get("entities", ())}
        occluders = []
        for track in shots[0].get("tracks", ()):
            eid = track.get("entity_id")
            keys = track.get("keys") or ()
            if not eid or not keys:
                continue
            ent = entities_by_id.get(eid)
            if not (len(keys) > 1 or (ent and ent.get("kind") in ("person", "prop"))):
                continue
            k0 = keys[0].get("position")
            if not k0 or len(k0) != 3:
                continue
            sz = (ent or {}).get("size") or (0.4, 0.8, 0.4)
            pts = [
                [float(k0[0]), float(k0[1]), float(k0[2])],
                [float(k0[0]), float(k0[1]) + 0.5 * float(sz[1]), float(k0[2])],
                [float(k0[0]), float(k0[1]) + float(sz[1]), float(k0[2])],
            ]
            try:
                uv, depth = _screen(pts, pos, yaw, pitch, float(fov), 16.0 / 9.0)
            except Exception:
                continue
            if any(
                0.05 < float(d) < 0.85 * cam_dist and -10.0 <= float(u) <= 110.0 and -10.0 <= float(v) <= 110.0
                for (u, v), d in zip(uv, depth)
            ):
                occluders.append(eid)
        if occluders:
            return (
                " Synchronize frame-0 track keys (especially foreground moving entity/entities: "
                + ", ".join(occluders)
                + ") and `opening` description with the actual occlusion/positions visible in the attached opening image [Image 1]."
            )
        return (
            " Synchronize frame-0 track keys and `opening` description with the actual occlusion/positions "
            "visible in the attached opening image [Image 1]."
        )

    def _commit_proxy_variant(self, attempt, staging, plan, opening, verified_world, fitted_plan, variant, decoded,
                              coverage, report, camera, *, forced_best=False, forced_reason=""):
        """Copy rendered proxy artifacts from variant into attempt and synchronize plan/opening receipts."""
        attempt = Path(attempt).resolve()
        verified_camera = fitted_plan["shots"][0]["camera"][0]
        if any(verified_camera[k] != camera[k] for k in ("position", "target", "fov")):
            report = {**report, "photo_fitted_camera": camera, "camera": verified_camera,
                      "visibility_repair": "guide-repair.json"}
        if coverage is not None:
            report = {**report, "decoded_actor_coverage_percent": coverage}
        if forced_best:
            report = {**report, "forced_best_proxy": True, **({"forced_reason": forced_reason} if forced_reason else {})}
        frame = attempt / "rendered-opening" / "0000.png"
        frame.parent.mkdir(exist_ok=True)
        shutil.copyfile(decoded, frame)
        if verified_world is not staging:
            staging.update(verified_world)
        for name in ("proxy.mp4", "camera_trajectory.json", "proxy_quality.json", "proxy_manifest.json"):
            src = variant / name
            if not src.is_file():
                continue
            target = attempt / name
            temporary = target.with_suffix(".partial" + target.suffix)
            shutil.copyfile(src, temporary)
            temporary.replace(target)
        if forced_best:
            pq_path = attempt / "proxy_quality.json"
            pq_data = read(pq_path) if pq_path.is_file() else {}
            write(pq_path, {**pq_data, "passed": True, "forced_best_of_attempts": True,
                            **({"forced_reason": forced_reason} if forced_reason else {})})
        plan.update(fitted_plan)
        write(attempt / "opening-camera.json", report)
        if isinstance(opening, dict):
            opening.update(layout_frame=str(frame.relative_to(self.directory)),
                           camera_fit=str((attempt / "opening-camera.json").relative_to(self.directory)))
            if forced_best:
                opening["forced_best_proxy"] = True
        return attempt / "proxy.mp4"

    def render_from_photo(self, attempt, staging, plan, opening, *, references=(), identities=(),
                          appearance=None, previous_camera=None):
        """Export the guide from the photographed viewpoint and verify its actual frame-zero pose."""
        from .camera_retarget import retarget_first_shot
        from .guide_repair import render_verified
        from .proxy_quality import check_opening_alignment, failure, inspect_proxy, score_proxy_quality

        source_plan, camera, report = (
            self.fit_guided_opening(
                attempt, staging, plan, opening, references, identities,
                appearance=appearance, previous_camera=previous_camera,
            )
            if _supports_kwarg(self.fit_guided_opening, "previous_camera")
            else self.fit_guided_opening(
                attempt, staging, plan, opening, references, identities, appearance=appearance
            )
        )
        fitted_plan = retarget_first_shot(source_plan, camera, staging=staging)
        from .proxy_physics import resolve_proxy_collisions
        fitted_plan, physics_report = resolve_proxy_collisions(staging, fitted_plan)
        write(attempt / "proxy-physics.json", physics_report)
        renderer = (
            (lambda w, p, v: render_proxy(w, p, v, appearance=appearance))
            if appearance is not None and _supports_kwarg(render_proxy, "appearance")
            else render_proxy
        )
        try:
            verified_world, fitted_plan, variant, decoded, coverage = render_verified(
                attempt, staging, fitted_plan, opening, report, renderer, appearance=appearance)
        except ProxyQualityError as exc:
            cand = getattr(exc, "best_candidate", None)
            if isinstance(cand, dict):
                cand.setdefault("report", report)
                cand.setdefault("camera", camera)
            raise
        photo = self.directory / opening["file"]
        preserved_continuation = bool(isinstance(report, dict) and report.get("continuation_camera_preserved"))
        skip_photo_edge_gate = (
            preserved_continuation
            or bool(opening.get("forced_best_opening"))
            or bool(opening.get("alignment_report"))
        )
        if photo.is_file() and _has_visual_signal(photo):
            scene_file = variant / "simulation" / "scene.json"
            if scene_file.is_file() and _supports_kwarg(inspect_proxy, "opening_image"):
                quality_rows = inspect_proxy(
                    variant / "proxy.mp4",
                    read(scene_file),
                    appearance=appearance,
                    opening_image=None if skip_photo_edge_gate else photo,
                )
                if any(not r["passed"] for r in quality_rows):
                    write(attempt / "proxy_quality.json", {"passed": False, "shots": quality_rows})
                    msg = failure(quality_rows)
                    if (
                        opening.get("entry_transition") == "continue"
                        and any("alignment_error" in r for r in quality_rows if not r["passed"])
                    ):
                        msg += self._continuation_occluder_hint(fitted_plan, staging)
                    raise ProxyQualityError(msg, best_candidate={
                        "score": score_proxy_quality(quality_rows, extra_error=msg),
                        "world": copy.deepcopy(verified_world),
                        "plan": copy.deepcopy(fitted_plan),
                        "variant": variant,
                        "decoded": decoded,
                        "coverage": coverage,
                        "report": report,
                        "camera": camera,
                        "reason": msg,
                    })
            elif _has_visual_signal(decoded) and not skip_photo_edge_gate:
                try:
                    check_opening_alignment(decoded, photo, camera_report=report)
                except ProxyQualityError as exc:
                    msg = (
                        str(exc) + self._continuation_occluder_hint(fitted_plan, staging)
                        if opening.get("entry_transition") == "continue"
                        else str(exc)
                    )
                    raise ProxyQualityError(msg, best_candidate={
                        "score": score_proxy_quality([], extra_error=msg),
                        "world": copy.deepcopy(verified_world),
                        "plan": copy.deepcopy(fitted_plan),
                        "variant": variant,
                        "decoded": decoded,
                        "coverage": coverage,
                        "report": report,
                        "camera": camera,
                        "reason": msg,
                    }) from exc
        verified_world, fitted_plan, variant, decoded = self._maybe_visual_review_proxy(
            attempt, verified_world, fitted_plan, variant, decoded, renderer, appearance=appearance,
        )
        return self._commit_proxy_variant(
            attempt, staging, plan, opening,
            verified_world, fitted_plan, variant, decoded, coverage, report, camera,
        )

    def _maybe_visual_review_proxy(self, attempt, world, plan, variant, decoded, renderer, *, appearance=None):
        """Run LLM <-> MuJoCo closed-loop physics & visual director (or legacy Three.js review); non-blocking fallback."""
        if not (
            hasattr(self.agent, "direct_mujoco_scene")
            or hasattr(self.agent, "review_proxy_visual")
            or hasattr(self.agent, "_request")
        ):
            return world, plan, variant, decoded
        from .proxy_visual_review import review_and_refine_proxy
        try:
            rev_world, rev_plan, rev_variant, rev_decoded, rep = review_and_refine_proxy(
                self.agent, attempt, world, plan, variant, decoded, renderer, appearance=appearance,
            )
            if rep.get("refined"):
                issues = ", ".join((rep.get("verdict") or {}).get("issues") or []) or "mujoco_physics_repair"
                status(f"MuJoCo 物理交互导演已完成穿模/姿态修复并重渲白模（{issues}）。")
            return rev_world, rev_plan, rev_variant, rev_decoded
        except Exception:
            return world, plan, variant, decoded

    def _opening_source_tag(self):
        if self.image_generator is not None:
            source_name = getattr(self.image_generator, "source_name", None)
            return source_name if isinstance(source_name, str) else "gpt-image"
        opening_provider = self.progress.get("opening_provider")
        if opening_provider == "codex":
            return "gpt-image"
        if opening_provider == "atlas" or (opening_provider is None and self.progress.get("provider") == "atlas"):
            return "gpt-image"
        return "ark-seedream"

    def _ensure_image_generator(self):
        if self.image_generator is None:
            opening_provider = self.progress.get("opening_provider")
            if opening_provider == "codex":
                from .opening_images import OpeningImages
                self.image_generator = OpeningImages()
            elif opening_provider == "atlas" or (opening_provider is None and self.progress.get("provider") == "atlas"):
                from .atlas_images import AtlasImages
                self.image_generator = AtlasImages()
            else:
                from .ark_opening import ArkOpeningImages
                self.image_generator = ArkOpeningImages()
        return self.image_generator

    def prepare_opening(self, attempt, plan, references, transition, prior_frame, *, identities=(), staging=None,
                        repair_of=None, appearance=None, allow_synthetic_continuation=False, pin_scene_ref=True):
        """Render a layout still when a world exists, then freeze the photograph used for camera fitting."""
        attempt = Path(attempt).resolve()
        receipt = attempt / "opening-source.json"
        # An older guided attempt may hold an edited alias. Preserve that history
        # while creating its first independent photo in a separate location.
        folder = attempt / "photo-first" if (attempt / "opening-layout").exists() else attempt
        folder.mkdir(parents=True, exist_ok=True)
        still = folder / "opening-frame.png"
        if receipt.is_file():
            opening = read(receipt)
            if (
                opening.get("image_recipe") == "continuation"
                and plan.get("opening_frame", {}).get("description")
                and opening.get("description") != plan["opening_frame"]["description"]
            ):
                opening["description"] = plan["opening_frame"]["description"]
                write(receipt, opening)
            still = self.directory / opening["file"]
            description = opening["image_prompt"]
            files = [self.directory / path for path in opening["image_sources"]]
            seed = (self.directory / opening["seed_frame"]) if opening.get("seed_frame") else None
        else:
            if plan.get("split_reason") in CONTINUOUS_SPLIT_REASONS:
                transition = "continue"
            if transition == "continue" and prior_frame is None and not allow_synthetic_continuation:
                raise PipelineError(
                    "Continuous segment transition requires prior_frame from the previous segment "
                    "instead of generating a new opening image."
                )
            spec = plan.get("opening_frame") or {
                "description": f"{plan['prompt']}\nOpening composition: {plan['shots'][0]['description']}",
                "reference_ids": [item["reference_id"] for item in plan["references"][:4]],
            }
            by_id = {ref["id"]: ref for ref in references}
            sources = [] if prior_frame else [by_id[ref_id] for ref_id in spec["reference_ids"] if ref_id in by_id]
            # Guarantee every visible character in frame 0 brings their earliest/best Segment-1 identity portrait!
            if not prior_frame and plan.get("shots"):
                shot0_p = plan["shots"][0]
                person_id_set = {e["id"] for e in identities if e.get("kind") == "person"}
                if staging is not None:
                    from .opening_seed import frame_zero_visible_entity_ids
                    f0_vis_p = frame_zero_visible_entity_ids(staging, plan)
                else:
                    f0_vis_p = None
                shot0_people = [
                    eid for eid in dict.fromkeys(
                        (*(shot0_p.get("identity_ids") or ()), *(t.get("entity_id") for t in shot0_p.get("tracks", ()) if t.get("entity_id")))
                    )
                    if eid in person_id_set and (f0_vis_p is None or eid in f0_vis_p)
                ]
                if shot0_people:
                    def _open_ref_rank(r):
                        rid_s = str(r.get("id", ""))
                        vw = str(r.get("view", "")).lower()
                        is_seg1 = 0 if rid_s.startswith("segment-01-") else 1
                        is_bad = 1 if any(k in vw for k in ("silhouette", "behind", "obscured")) else 0
                        is_front = 0 if any(k in vw for k in ("front", "facing camera", "three-quarter", "face")) else 1
                        return (is_seg1, is_bad, is_front, rid_s)
                    pinned_people = []
                    for pid in shot0_people[:3]:
                        existing_for_p = [r for r in sources if r.get("kind") == "identity" and r.get("target_id") == pid]
                        if existing_for_p:
                            pinned_people.append(sorted(existing_for_p, key=_open_ref_rank)[0])
                        else:
                            all_for_p = [r for r in references if r.get("kind") == "identity" and r.get("target_id") == pid]
                            if all_for_p:
                                pinned_people.append(sorted(all_for_p, key=_open_ref_rank)[0])
                    if pinned_people:
                        pinned_ids = {r["id"] for r in pinned_people}
                        rest = [r for r in sources if r["id"] not in pinned_ids]
                        sources = [*pinned_people, *rest][:4]
                        spec = {**spec, "reference_ids": [r["id"] for r in sources]}
            if pin_scene_ref and staging is not None and not prior_frame and plan.get("shots"):
                shot0_scene = plan["shots"][0].get("scene_id")
                seg1_scene_ref = next(
                    (
                        r for r in references
                        if r.get("kind") == "scene" and r.get("target_id") == shot0_scene
                        and str(r.get("id", "")).startswith("segment-01-")
                    ),
                    None,
                ) or next(
                    (r for r in references if r.get("kind") == "scene" and r.get("target_id") == shot0_scene),
                    None,
                )
                if seg1_scene_ref is not None:
                    others = [r for r in sources if r["id"] != seg1_scene_ref["id"]][:3]
                    sources = [*others, seg1_scene_ref]
                    spec = {**spec, "reference_ids": [r["id"] for r in sources]}
            files = [self.directory / ref["file"] for ref in sources]
            f0_shots = plan["shots"][:1]
            if staging is not None and not prior_frame and f0_shots:
                from .opening_seed import frame_zero_visible_entity_ids
                f0_vis = frame_zero_visible_entity_ids(staging, plan)
                f0_shots = [{
                    **f0_shots[0],
                    "identity_ids": [eid for eid in f0_shots[0].get("identity_ids", ()) if eid in f0_vis],
                    "tracks": [t for t in f0_shots[0].get("tracks", ()) if t.get("entity_id") in f0_vis],
                }]
            appearance_notes = appearance_lines(f0_shots, identities, sources)
            seed = None
            ledger = still.with_suffix(".atlas.json")
            recipe = "continuation" if prior_frame else "story_and_library"
            if not prior_frame and (still.is_file() or ledger.is_file()):
                # Import a take started before receipts existed under its actual inputs.
                recipe = "existing_image"
                record = read(ledger) if ledger.is_file() else {}
                description = record.get("request", {}).get("prompt", spec["description"])
                if "sources" in record:
                    files = [Path(path) for path in record["sources"]]
            elif staging is not None and not prior_frame:
                from .opening_seed import render_seed_frame, seeded_image_prompt
                app = appearance if appearance is not None else (identities or None)
                seed = (
                    render_seed_frame(staging, plan, attempt, appearance=app)
                    if app is not None and _supports_kwarg(render_seed_frame, "appearance")
                    else render_seed_frame(staging, plan, attempt)
                )
                description = (
                    seeded_image_prompt(spec["description"], appearance_notes, sources, staging, plan, appearance=app)
                    if app is not None and _supports_kwarg(seeded_image_prompt, "appearance")
                    else seeded_image_prompt(spec["description"], appearance_notes, sources, staging, plan)
                )
                files.insert(0, seed)
                recipe = "white_model_and_library"
                if repair_of:
                    description += (
                        "\nCompose the still from Image 1's camera orientation, elevation, and macro 3D spatial layout. "
                        "Keep each color-marked identity at its approximate 3D position, facing direction, and depth order "
                        "without tracing Image 1's boxy primitive contours literally; enrich simplified or missing architectural "
                        "and surface details from the supplied Segment 1 scene and identity references."
                    )
                    if repair_of["near_to_far"]:
                        description += "\nVisible participants from nearest to farthest: " + ", ".join(repair_of["near_to_far"]) + "."
                    recipe = "corrected_white_model_and_library"
            else:
                roles = [f"Image {i} supplies the {ref['kind']} reference for {ref['target_id']} ({ref['view']})."
                         for i, ref in enumerate(sources, 1)]
                description = "\n".join([spec["description"], *appearance_notes, *roles])
            opening = {"file": str(still.relative_to(self.directory)), "description": spec["description"],
                       "entry_transition": transition, "reference_ids": [ref["id"] for ref in sources],
                       "source": str(Path(prior_frame).resolve().relative_to(self.directory)) if prior_frame else self._opening_source_tag(),
                       "image_prompt": description if not prior_frame else None,
                       "image_sources": [os.path.relpath(path, self.directory) for path in files],
                       "image_recipe": recipe, "seed_frame": str(Path(seed).resolve().relative_to(self.directory)) if seed else None,
                       "layout_frame": None}
            if plan.get("split_reason"):
                opening["split_reason"] = plan["split_reason"]
            if transition == "continue" and prior_frame is None and allow_synthetic_continuation:
                opening["synthetic_continuation"] = True
            if repair_of:
                opening.update(repair_of)
            write(receipt, opening)
        if not still.is_file():
            if opening["source"] not in ("gpt-image", "ark-seedream"):
                temp = still.with_suffix(".partial.png")
                shutil.copyfile(self.directory / opening["source"], temp)
                temp.replace(still)
            else:
                label = "Seedream 5.0 Pro" if opening["source"] == "ark-seedream" else "GPT Image"
                status(f"{label} 正在生成片段首帧参考。")
                generator = self._ensure_image_generator()
                if (still.with_suffix(".atlas.json").is_file() or still.with_suffix(".ark.json").is_file()) and hasattr(generator, "resume"):
                    generator.resume(files, still)
                else:
                    if repair_of and not hasattr(generator, "resume"):
                        pending = folder / "generation-started.json"
                        if pending.exists():
                            raise PipelineError(f"Reconcile the corrected opening-image request in {folder} before resuming.")
                        write(pending, {"output": str(still.relative_to(self.directory))})
                    generator.generate(description, files, still)
        if not still.is_file():
            raise PipelineError(f"The opening image could not be saved to {still}.")
        existing_align = (
            bool(opening.get("alignment_report"))
            and (self.directory / opening["alignment_report"]).is_file()
        )
        if (
            not existing_align
            and staging is not None
            and not prior_frame
            and not repair_of
            and seed is not None
            and Path(seed).is_file()
            and opening.get("source") in ("ark-seedream", "gpt-image")
            and _has_visual_signal(still)
            and _has_visual_signal(seed)
            and (hasattr(self.agent, "_invoke_once") or getattr(self.agent, "supports_opening_alignment", False))
        ):
            from .appearance_db import resolve_identity_color, resolve_prompt_name
            from .opening_alignment import repair_image, require as require_opening_alignment
            from .opening_seed import frame_zero_visible_entity_ids, seed_anchors, seeded_image_prompt

            app_for_seed = appearance if appearance is not None else (identities or None)
            anchors = seed_anchors(staging, plan, appearance=app_for_seed)
            f0_vis = frame_zero_visible_entity_ids(staging, plan)
            f0_shots = plan["shots"][:1]
            if f0_shots:
                f0_shots = [{
                    **f0_shots[0],
                    "identity_ids": [eid for eid in f0_shots[0].get("identity_ids", ()) if eid in f0_vis],
                    "tracks": [t for t in f0_shots[0].get("tracks", ()) if t.get("entity_id") in f0_vis],
                }]
            vis_app_lines = appearance_lines(f0_shots, identities, [])
            shot_appearance = " ".join(
                part.strip()
                for part in (opening.get("description", ""), *vis_app_lines)
                if isinstance(part, str) and part.strip()
            )
            def _appearance_text(eid):
                if isinstance(app_for_seed, dict):
                    return (app_for_seed.get("identities", {}).get(eid, {}).get("appearance") or "").strip()
                if isinstance(app_for_seed, (list, tuple)):
                    return next(
                        (str(item.get("appearance") or "").strip()
                         for item in app_for_seed if isinstance(item, dict) and item.get("id") == eid),
                        "",
                    )
                return ""

            entities_by_id = {e["id"]: e for e in staging.get("entities", ())}
            color_cues = []
            for eid in sorted(f0_vis):
                ent = entities_by_id.get(eid)
                if ent and ent.get("kind") in ("person", "prop"):
                    color = resolve_identity_color(ent, app_for_seed)
                    if color:
                        name = resolve_prompt_name(ent, app_for_seed)
                        phys = _appearance_text(eid)
                        cue = (
                            f"In Image 1, {color} marks {name} solely as a temporary ID tag "
                            f"(NEVER keep or tint the surface with {color}); completely replace {color} "
                            f"with {name}'s real-world physical color and materials"
                        )
                        if phys:
                            cue += f": {phys}"
                        color_cues.append(cue + ".")

            ref_by_id = {ref["id"]: ref for ref in references}
            reseed_sources = [ref_by_id[rid] for rid in opening.get("reference_ids", ()) if rid in ref_by_id]
            reseed_files = [seed, *(self.directory / ref["file"] for ref in reseed_sources)]

            def _repair_cb(target_path, check_result):
                seen_targets = set()
                prioritized_refs = []
                for ref in reseed_sources:
                    tk = (ref.get("kind"), ref.get("target_id"))
                    if tk not in seen_targets:
                        seen_targets.add(tk)
                        prioritized_refs.append(ref)
                for ref in reseed_sources:
                    if ref not in prioritized_refs:
                        prioritized_refs.append(ref)
                scene_ref_files = [
                    self.directory / ref["file"]
                    for ref in prioritized_refs
                    if ref.get("kind") == "scene"
                ]
                extra_ref_labels = {}
                for ref in prioritized_refs:
                    rp = (self.directory / ref["file"]).resolve()
                    tid = ref.get("target_id", "")
                    if ref.get("kind") == "identity":
                        ent_r = entities_by_id.get(tid)
                        nm = resolve_prompt_name(ent_r, app_for_seed) if ent_r else resolve_prompt_name(tid, app_for_seed)
                        phys_r = _appearance_text(tid)
                        is_person_ref = bool(ent_r and ent_r.get("kind") == "person")
                        if is_person_ref:
                            lbl = (
                                f"primary character identity reference for {nm}"
                                + (f" ({phys_r})" if phys_r else "")
                                + f" — faithfully match {nm}'s exact fur color, face/muzzle/ear proportions, and clothing "
                                "onto the corresponding figure in Image 1 without copying this reference's old camera angle or background."
                            )
                        else:
                            lbl = (
                                f"primary prop appearance reference for {nm}"
                                + (f" ({phys_r})" if phys_r else "")
                                + f" — faithfully match {nm}'s exact shape, material, and color "
                                "onto the corresponding object in Image 1 without copying this reference's old camera angle."
                            )
                        extra_ref_labels[rp] = lbl
                repair_image(
                    self._ensure_image_generator(),
                    target_path,
                    seed,
                    still,
                    check_result,
                    shot_appearance,
                    color_cues=color_cues,
                    extra_references=[self.directory / ref["file"] for ref in prioritized_refs][:4],
                    scene_reference_files=scene_ref_files,
                    extra_reference_labels=extra_ref_labels,
                )

            def _reseed_cb(target_path, check_result):
                obs = check_result.get("observation") or {}
                fix_note = (obs.get("fix") or "").strip() or "; ".join(check_result.get("issues") or ())
                reseed_app = appearance_lines(f0_shots, identities, reseed_sources)
                fresh_prompt = (
                    seeded_image_prompt(
                        opening.get("description", ""),
                        reseed_app,
                        reseed_sources,
                        staging,
                        plan,
                        appearance=app_for_seed,
                    )
                    if app_for_seed is not None and _supports_kwarg(seeded_image_prompt, "appearance")
                    else seeded_image_prompt(
                        opening.get("description", ""),
                        reseed_app,
                        reseed_sources,
                        staging,
                        plan,
                    )
                )
                if fix_note:
                    fresh_prompt += f"\nCorrect this layout discrepancy from the prior attempt: {fix_note}."
                gen = self._ensure_image_generator()
                if (target_path.with_suffix(".atlas.json").is_file() or target_path.with_suffix(".ark.json").is_file()) and hasattr(gen, "resume"):
                    gen.resume(reseed_files, target_path)
                else:
                    gen.generate(fresh_prompt, reseed_files, target_path)

            aligned_still, check_report = require_opening_alignment(
                self.agent,
                seed,
                still,
                anchors,
                _repair_cb,
                polish_generator=self._ensure_image_generator,
                strict_deterministic=False,
                reseed=_reseed_cb,
                accept_best_on_exhaustion=True,
            )
            aligned_rel = str(Path(aligned_still).resolve().relative_to(self.directory))
            if aligned_rel != opening["file"]:
                opening["original_unaligned_file"] = opening["file"]
                opening["file"] = aligned_rel
            opening["alignment_report"] = str(Path(check_report).resolve().relative_to(self.directory))
            rep_data = read(check_report) if Path(check_report).is_file() else {}
            if isinstance(rep_data, dict) and rep_data.get("forced_best_of_attempts"):
                opening["forced_best_opening"] = True
            write(receipt, opening)
        return {key: value for key, value in opening.items() if key not in ("image_prompt", "image_sources")}

    def selected(self, plan, references):
        lookup = {ref["id"]: ref for ref in references}
        return [{**lookup[item["reference_id"]], "selection_reason": item["reason"]}
                for item in plan["references"]]

    def reference_catalogue(self, index, references):
        if not references:
            return []
        from PIL import Image, ImageDraw
        folder = self.directory / f"segment-{index:02d}"
        folder.mkdir(exist_ok=True)
        attachments = []
        for start in range(0, len(references), 12):
            chunk = references[start:start + 12]
            canvas = Image.new("RGB", (960, ((len(chunk) + 2) // 3) * 184), "#15171b")
            draw = ImageDraw.Draw(canvas)
            for offset, ref in enumerate(chunk):
                x, y = (offset % 3) * 320, (offset // 3) * 184
                with Image.open(self.directory / ref["file"]) as image:
                    image.thumbnail((316, 154))
                    canvas.paste(image, (x + (320 - image.width) // 2, y + 25))
                draw.text((x + 5, y + 5), ref["id"], fill="white")
            path = folder / f"catalogue-{start // 12 + 1:02d}.jpg"
            canvas.save(path, quality=85)
            attachments.append(path)
        return attachments

    def generate_video(self, attempt, prompt, chosen, proxy, duration, *, first_frame=None):
        video = attempt / "video.mp4"
        if video.exists():
            return video
        journal = attempt / "submission.json"
        record = read(journal) if journal.exists() else {}
        identity = {"video_provider": self.progress.get("video_provider") or self.progress.get("provider", "minimax"),
                    "model": self.progress.get("video_model") or self.progress.get("model")}
        label = "Seedance 2.5" if identity["video_provider"] == "ark" else "H3"
        failed_retries = int(record.get("failed_retries", 0))
        prior_failed_tasks = list(record.get("prior_failed_tasks", []))
        task_id = record.get("task_id")
        if record.get("terminal_error"):
            raise UnusableVideo(record["terminal_error"])

        while True:
            if not task_id:
                if record.get("state") in ("creating", "uncertain"):
                    raise PipelineError(f"{label} submission state is uncertain at {journal}. "
                                        "Resume with the existing --task-id once identified.")
                write(journal, {**identity, "state": "creating",
                                "failed_retries": failed_retries, "prior_failed_tasks": prior_failed_tasks})
                for submit_try in range(4):
                    try:
                        task_id = self.service.submit(prompt, [self.directory / ref["file"] for ref in chosen],
                                                      proxy, duration, first_frame=first_frame)
                        break
                    except SubmissionUncertain:
                        write(journal, {**identity, "state": "uncertain",
                                        "failed_retries": failed_retries, "prior_failed_tasks": prior_failed_tasks})
                        raise
                    except APIError as exc:
                        if exc.retryable and submit_try < 3:
                            time.sleep(2 * (2 ** submit_try))
                            continue
                        write(journal, {**identity, "state": "rejected", "error": str(exc),
                                        "failed_retries": failed_retries, "prior_failed_tasks": prior_failed_tasks})
                        raise
                write(journal, {**identity, "state": "submitted", "task_id": task_id,
                                "failed_retries": failed_retries, "prior_failed_tasks": prior_failed_tasks})
                status(f"{label} 已提交 {task_id}。")
            deadline = time.monotonic() + self.poll_timeout
            last = None
            resubmit = False
            while time.monotonic() < deadline:
                try:
                    task = self.service.status(task_id)
                    state = task["status"]
                    if state != last:
                        status(f"{label} {task_id} · {state}")
                        last = state
                    if state == "succeeded":
                        download_url = task.get("content", {}).get("url")
                        for dl_try in range(4):
                            try:
                                self.service.download(download_url, video)
                                return video
                            except APIError as exc:
                                video.unlink(missing_ok=True)
                                if exc.retryable and dl_try < 3:
                                    time.sleep(2 * (2 ** dl_try))
                                    continue
                                raise
                    if state in ("failed", "cancelled"):
                        provider_error = task.get("error") or ""
                        if state == "failed" and failed_retries < 1:
                            failed_retries += 1
                            prior_failed_tasks.append(task_id)
                            record = {
                                **identity, "state": "retrying_failed",
                                "failed_retries": failed_retries,
                                "prior_failed_tasks": prior_failed_tasks,
                                "last_error": provider_error,
                            }
                            write(journal, record)
                            status(f"{label} {task_id} 异步失败，等待 3s 后重试一次。")
                            time.sleep(3)
                            task_id = None
                            resubmit = True
                            break
                        error = f"{label} task {task_id} ended with {state}." + (f" {provider_error}" if provider_error else "")
                        write(journal, {**identity, "task_id": task_id, "state": state,
                                        "failed_retries": failed_retries, "prior_failed_tasks": prior_failed_tasks,
                                        "error": provider_error, "terminal_error": error})
                        raise UnusableVideo(error)
                except APIError as exc:
                    if not exc.retryable:
                        raise
                time.sleep(self.poll_interval)
            if resubmit:
                continue
            raise PipelineError(f"{label} {task_id} has not finished. Resume this run to keep polling.")

    def review_video(self, attempt, video, proxy, world, plan, chosen, opening=None, *,
                     known_identities=None, identities=(), library=(), connected=False, appearance=None):
        review_path = attempt / "review.json"
        manifest_path = attempt / "evidence.json"
        folder = attempt / "frames"
        manifest = read(manifest_path) if manifest_path.exists() else None
        if manifest and ("frame_count" in manifest or review_path.exists()):
            panels = [folder / name for name in manifest["panels"]]
        else:
            try:
                manifest, panels = evidence(video, proxy, plan, folder)
            except RuntimeError as exc:
                raise UnusableVideo(f"Could not read {video.name}: {exc}") from exc
            write(manifest_path, manifest)
        if review_path.exists():
            review = read(review_path)
            candidate = valid_review(review, manifest["sampled_frames"], world, plan, manifest.get("frame_count"),
                                     identities=identities, connected=connected, appearance=appearance)
        else:
            status("Google Harness (Neon Gemini 4, low) 正在读取实际视频画面、审片并更新候选白模。")
            context = {"story": self.story, "plan": plan, "world": world, "references": [],
                       "has_proxy": proxy is not None, "evidence": manifest, "cut_tolerance_frames": 12,
                       "_validation_log": str(attempt / "validation.jsonl"),
                       "identities": identities, "appearance_library": library}
            if appearance is not None:
                context["appearance"] = appearance
            if opening:
                panels.append(self.directory / opening["file"])
                context["opening_frame"] = {**opening, "attachment": len(panels)}
            for ref in chosen:
                descriptor = dict(ref)
                if ref["kind"] == "identity":
                    panels.append(self.directory / ref["file"])
                    descriptor["attachment"] = len(panels)
                context["references"].append(descriptor)
            def validate(review):
                return valid_review(review, manifest["sampled_frames"], world, plan, manifest.get("frame_count"),
                                    known_identities=known_identities, identities=identities, connected=connected,
                                    appearance=appearance)
            review, candidate = with_model_validation(self.agent.review, validate, context, panels)
            write(review_path, review)
        write(attempt / "candidate-world.json", candidate)
        grade = grade_review(review, plan)
        write(attempt / "grade.json", grade)
        return review, candidate, grade

    def accepted(self, home, entry, references, *, identities=(), appearance=None, granularity=None):
        world = entry["candidate"]
        references = list(references)
        people = {person["id"]: person for person in entry["people"]}
        props = {prop["id"]: prop for prop in entry["props"]}
        observed = {update["entity"]["id"] for update in entry["review"]["entity_updates"]}
        for person in modeled_people(world, entry["plan"], appearance=appearance):
            if person["id"] in observed:
                people.setdefault(person["id"], person)
        for prop in modeled_props(world, entry["plan"], appearance=appearance):
            if prop["id"] in observed:
                props.setdefault(prop["id"], prop)
        scenes = {scene["id"] for scene in world["scenes"]}
        entities = {obj["id"] for obj in world["entities"] if obj["kind"] in ("person", "prop")}
        entities.update(item["id"] for item in identities)
        video = entry["video"]
        for number, ref in enumerate(entry["review"]["reference_candidates"], start=1):
            target = ref["id"]
            if target not in (scenes if ref["kind"] == "scene" else entities):
                continue
            ref_id = f"{home.name}-a{entry['attempt']}-{number:02d}"
            path = self.directory / "refs" / f"{ref_id}.jpg"
            frame = video.parent / "frames" / "output" / f"{ref['frame']:04d}.png"
            save_reference(frame, path, ref["bbox"])
            references.append({"id": ref_id, "kind": ref["kind"], "target_id": target,
                               "view": ref["view"], "frame": ref["frame"], "reason": ref["reason"],
                               "file": str(path.relative_to(self.directory)),
                               "source": str(video.relative_to(self.directory))})
        covered_scenes = {r["target_id"] for r in references if r.get("kind") == "scene"}
        full_frame_scenes = {r["target_id"] for r in references if r.get("kind") == "scene" and r.get("bbox") is None}
        frames_out = video.parent / "frames" / "output"
        if frames_out.is_dir():
            available_pngs = sorted(frames_out.glob("*.png"))
            if available_pngs:
                fallback_png = available_pngs[0]
                fallback_frame_idx = int(fallback_png.stem) if fallback_png.stem.isdigit() else 0
                extra_idx = len(entry["review"]["reference_candidates"]) + 1
                for shot in entry["plan"].get("shots", ()):
                    sid = shot.get("scene_id")
                    needs_establishing = sid and sid in scenes and (
                        sid not in covered_scenes
                        or (home.name == "segment-01" and sid not in full_frame_scenes)
                    )
                    if needs_establishing:
                        ref_id = f"{home.name}-a{entry['attempt']}-{extra_idx:02d}"
                        path = self.directory / "refs" / f"{ref_id}.jpg"
                        save_reference(fallback_png, path, None)
                        references.append({
                            "id": ref_id,
                            "kind": "scene",
                            "target_id": sid,
                            "view": "establishing environment view",
                            "frame": fallback_frame_idx,
                            "reason": "Initial filmed scene appearance reference.",
                            "file": str(path.relative_to(self.directory)),
                            "source": str(video.relative_to(self.directory)),
                        })
                        covered_scenes.add(sid)
                        full_frame_scenes.add(sid)
                        extra_idx += 1
        from .structure_geometry import refine_structures
        target_gran = granularity if granularity is not None else self.progress.get("granularity")
        world = refine_structures(
            world,
            granularity=target_gran if world.get("granularity") is None else None,
            shots=entry["plan"]["shots"],
        )
        assert_pure_geometry_payload(world, label="Accepted world")
        return {"world": world, "references": references, "attempt": entry["attempt"],
                "people": list(people.values()), "props": list(props.values()),
                "grade": entry["grade"], "video": str(video.relative_to(home)),
                "observations": entry["review"]["observations"],
                "observed_camera_plan": entry["review"].get("observed_camera_plan")}
