"""Render the planned frame zero and identify the inputs for a photographic opening."""

import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .appearance_db import resolve_identity_color, resolve_prompt_name
from .geometry import PROXY_VERSION, WEB, _passage_components, build_simulation
from .node_runtime import resolve_node_binary

SEED_VERSION = 1


def render_seed_frame(staging, plan, attempt, *, appearance=None):
    """Capture the same Three.js scene at frame zero without encoding a video."""
    simulation = build_simulation(staging, plan, appearance=appearance)
    scene = json.dumps(simulation, sort_keys=True, separators=(",", ":"), allow_nan=False)
    key = hashlib.sha256(f"{SEED_VERSION}:{PROXY_VERSION}:{scene}".encode()).hexdigest()[:24]
    folder = Path(attempt).resolve() / "opening-seed" / key
    folder.mkdir(parents=True, exist_ok=True)
    frame, pose = folder / "frame-0000.png", folder / "camera.json"
    if frame.is_file() and pose.is_file():
        return frame
    node = resolve_node_binary()
    if not node:
        raise RuntimeError("The opening white-model still requires Node.js.")
    with TemporaryDirectory(dir=folder) as temp:
        scratch = Path(temp)
        data = scratch / "scene.json"
        data.write_text(scene, encoding="utf-8")
        candidate, camera = scratch / frame.name, scratch / pose.name
        run = subprocess.run([node, str(WEB / "export.cjs"), str(data), str(candidate), str(camera),
                              "1", "--frame-zero"], capture_output=True, text=True, timeout=120)
        if run.returncode:
            raise RuntimeError(f"Three.js opening still failed: {run.stderr[-1200:]}")
        camera.replace(pose)
        candidate.replace(frame)
    return frame


def frame_zero_visible_entity_ids(staging, plan, *, entity_ids=None):
    """Return Shot 0 entity IDs whose frame-0 bounds intersect the camera frustum."""
    shots = (plan or {}).get("shots") or ()
    if not shots:
        return set()
    shot = shots[0]
    cast_ids = set(shot.get("identity_ids") or ()) | {
        t.get("entity_id") for t in shot.get("tracks", ()) if t.get("entity_id")
    }
    target_ids = set(entity_ids) if entity_ids is not None else cast_ids
    cameras = shot.get("camera") or ()
    if not cameras:
        return target_ids
    cam = cameras[0]
    if any(cam.get(k) is None for k in ("position", "target", "fov")):
        return target_ids
    try:
        eye = [float(v) for v in cam["position"]]
        target = [float(v) for v in cam["target"]]
        fov = float(cam["fov"])
        if (
            len(eye) != 3
            or len(target) != 3
            or not all(map(math.isfinite, (*eye, *target, fov)))
            or not (0.0 < fov < 180.0)
            or math.dist(eye, target) <= 0.03
        ):
            return target_ids
        from .block_agent import _sample
        from .opening_camera import _angles, _screen
        yaw, pitch = _angles({"position": eye, "target": target})
    except (TypeError, ValueError, RuntimeError):
        return target_ids

    entities = {e["id"]: e for e in (staging or {}).get("entities", ())}
    tracks = {t["entity_id"]: t["keys"] for t in shot.get("tracks", ()) if t.get("entity_id") and t.get("keys")}
    visible = set()
    for eid in target_ids:
        ent = entities.get(eid)
        if not ent or ent.get("kind") not in ("person", "prop"):
            visible.add(eid)
            continue
        pos = _sample(tracks[eid], 0)[0] if eid in tracks else ent.get("position")
        if not pos or len(pos) != 3 or not all(map(math.isfinite, pos)):
            visible.add(eid)
            continue
        sx, sy, sz = (max(0.05, float(v)) for v in (ent.get("size") or (0.4, 0.4, 0.4)))
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        if (
            abs(eye[0] - px) <= 0.6 * sx
            and py - 0.1 <= eye[1] <= py + sy + 0.1
            and abs(eye[2] - pz) <= 0.6 * sz
        ):
            visible.add(eid)
            continue
        pts = []
        for dx in (-0.5 * sx, 0.5 * sx):
            for dy in (0.0, 0.5 * sy, sy):
                for dz in (-0.5 * sz, 0.5 * sz):
                    pts.append([px + dx, py + dy, pz + dz])
        pts.append([px, py + 0.5 * sy, pz])
        try:
            uv, depth = _screen(pts, eye, yaw, pitch, fov, 16.0 / 9.0)
        except Exception:
            visible.add(eid)
            continue
        if any(
            float(d) > 0.03 and -8.0 <= float(u) <= 108.0 and -8.0 <= float(v) <= 108.0
            for (u, v), d in zip(uv, depth)
        ):
            visible.add(eid)
    return visible


def seed_anchors(staging, plan, *, appearance=None, max_landmarks=4):
    """Return Shot 0 anchor dicts ([{id, name, kind, color}]) including architectural landmarks."""
    shots = plan.get("shots") or ()
    if not shots:
        return []
    shot = shots[0]
    scene_id = shot.get("scene_id")
    scenes = staging.get("scenes") or ()
    connections = staging.get("connections")
    if scenes and connections is not None and scene_id:
        comps = _passage_components([s["id"] for s in scenes], connections)
        visible_scenes = set(comps.get(scene_id, (scene_id,)))
    elif shot.get("visible_scene_ids"):
        visible_scenes = set(shot["visible_scene_ids"])
    elif scene_id:
        visible_scenes = {scene_id}
    else:
        visible_scenes = set()

    enclosure_ids = set()
    for sc in scenes:
        enc = sc.get("enclosure")
        if not isinstance(enc, dict):
            continue
        for key in ("floor", "ceiling"):
            for ref in enc.get(key) or ():
                if isinstance(ref, dict) and ref.get("entity_id"):
                    enclosure_ids.add(ref["entity_id"])
        for wall in enc.get("walls") or ():
            for ref in wall or ():
                if isinstance(ref, dict) and ref.get("entity_id"):
                    enclosure_ids.add(ref["entity_id"])

    entities = {e["id"]: e for e in staging.get("entities", ())}
    ordered_ids = list(dict.fromkeys([*shot.get("identity_ids", ()), *(t["entity_id"] for t in shot.get("tracks", ()))]))
    f0_visible = frame_zero_visible_entity_ids(
        staging,
        plan,
        entity_ids={
            *ordered_ids,
            *(e["id"] for e in staging.get("entities", ()) if e.get("kind") == "person"),
        },
    )
    anchors = []
    seen = set()

    def _add_entity(entity):
        eid = entity["id"]
        if eid in seen:
            return
        seen.add(eid)
        anchors.append({
            "id": eid,
            "name": resolve_prompt_name(entity, appearance) or entity.get("label") or eid,
            "kind": entity.get("kind", "prop"),
            "color": resolve_identity_color(entity, appearance) or "",
        })

    for eid in ordered_ids:
        if eid not in f0_visible:
            continue
        ent = entities.get(eid)
        if not ent:
            continue
        if visible_scenes and ent.get("scene_id") not in visible_scenes and eid not in {t["entity_id"] for t in shot.get("tracks", ())}:
            continue
        if ent.get("kind") in ("person", "prop"):
            _add_entity(ent)

    for ent in staging.get("entities", ()):
        if (
            ent.get("kind") == "person"
            and ent["id"] in f0_visible
            and (not visible_scenes or ent.get("scene_id") in visible_scenes)
        ):
            _add_entity(ent)

    if len(anchors) < 2 and max_landmarks > 0:
        excluded_types = {"terrain", "courtyard_terrain", "canal_bank", "hillside", "road_terrain", "room_enclosure"}
        candidates = []
        for ent in staging.get("entities", ()):
            eid = ent["id"]
            if eid in seen or eid in enclosure_ids or eid.endswith("_shell"):
                continue
            if visible_scenes and ent.get("scene_id") not in visible_scenes:
                continue
            stype = (ent.get("structure_type") or "").lower()
            if stype in excluded_types:
                continue
            size = ent.get("size") or (0.0, 0.0, 0.0)
            if max(size) < 0.4 or float(size[1]) <= 0.15:
                continue
            parts = ent.get("parts") or ()
            if parts and all(
                p.get("id", "").startswith(("terrain_", "wall_", "floor", "ceiling"))
                or (
                    re.search(r"(?:^|_)(?:carpet|scatter|drift|mound|litter|fallen)(?:_|\d|$)", p.get("id", ""), re.I)
                    and float((p.get("size") or (0.0, 0.0, 0.0))[1]) <= 0.25
                )
                for p in parts
            ):
                continue
            vol = float(size[0]) * float(size[1]) * float(size[2])
            kind_prio = 0 if ent.get("kind") == "architecture" else 1
            candidates.append((kind_prio, -vol, eid, ent))
        candidates.sort(key=lambda item: item[:3])
        for _, _, _, ent in candidates[:max_landmarks]:
            _add_entity(ent)

    return anchors


def seeded_image_prompt(brief, appearance_lines, references, staging, plan, *, appearance=None):
    """Image 1 guides macro 3D camera orientation and spatial layout; images 2+ supply initial scene architecture & appearance."""
    entities = {entity["id"]: entity for entity in staging["entities"]}
    f0_visible = frame_zero_visible_entity_ids(staging, plan)
    shot = plan["shots"][0]
    visible_ids = (set(shot.get("identity_ids", [])) | {track["entity_id"] for track in shot.get("tracks", [])}) & f0_visible
    is_stylized = any(tok in (brief or "").casefold() for tok in ("non-photorealistic", "stylized"))
    material_phrase = (
        "stylized cinematic illustrated materials (non-photorealistic fictional faces, never real-person photography)"
        if is_stylized
        else "photorealistic materials"
    )
    lines = [
        "Create one finished opening film still strictly faithful to Image 1's 3D white-model layout. "
        "Image 1 is the AUTHORITATIVE frame-0 geometric blueprint rendered from the exact planned camera. "
        "STRICTLY match Image 1's exact camera viewpoint (viewing angle, elevation, pitch, horizon height, focal length, "
        "and framing margins—never tilt up/down, pan, or zoom away from Image 1), exact 3D placement and scale of every "
        "subject, prop, and architectural landmark, exact foreground-to-background depth/occlusion order, exact body "
        "posture (standing/seated/bending and limb/hand placement), and CRITICAL EXACT HEAD/FACE & TORSO FACING DIRECTION.",
        "ORIENTATION DECODING RULE FOR IMAGE 1: On every colored character mannequin in Image 1, the BRIGHT IVORY/WHITE "
        "face mask, protruding ivory snout/nose, dark eyes/brows, ivory inner ears, and ivory front chest patch mark "
        "the EXACT FRONT / FACE & GAZE DIRECTION, while the plain solid-colored side marks the BACK. Strictly preserve "
        "each character's exact head facing direction, gaze angle, and torso facing direction from Image 1—NEVER flip "
        "front and back or turn a character away from/toward the camera contrary to Image 1.",
        "Translate Image 1's coarse clay volumes into natural organic anatomy, fur/clothing, and realistic architecture "
        "while strictly preserving their exact camera framing, positions, macro poses, and facing directions. "
        "For fine character-object contact (holding handles, bags, boxes, tools, cups, or jade pieces), DO NOT imitate "
        "Image 1's coarse fingerless mannequin grips or tiny contact gaps—render firm, natural, physically grounded "
        "paw/finger contact with realistic weight and steady surface support. Replace EVERY flat gray "
        f"clay surface and bright ID marker hue with {material_phrase} and coherent lighting. Wherever Image 1's white "
        "model simplifies fine surface detail (plain walls, columns, ceilings), draw consistent materials and textures "
        "from Images 2+ reprojected strictly into Image 1's camera viewpoint and 3D layout. Never copy Image 2+'s camera "
        "angle or framing, and never invent unprompted characters or occluders blocking Image 1's clear sightlines.",
    ]
    cam0 = (shot.get("camera") or [None])[0]
    if isinstance(cam0, dict) and all(cam0.get(k) is not None for k in ("position", "target", "fov")):
        try:
            from .opening_camera import _angles
            _, pitch = _angles(cam0)
            fov = float(cam0["fov"])
            if math.isfinite(pitch) and math.isfinite(fov) and pitch - math.radians(fov / 2.0) > math.radians(2.0):
                lines[-1] += (
                    " Image 1 looks downward below the horizon; keep its downward perspective and macro floor/plinth "
                    "placement while restoring consistent wall/floor materials and architectural rhythm from Images 2+."
                )
        except Exception:
            pass
    lines.extend([brief, *appearance_lines])
    for entity_id in sorted(visible_ids):
        entity = entities.get(entity_id)
        if entity and entity.get("kind") in ("person", "prop"):
            color = resolve_identity_color(entity, appearance)
            if color:
                lines.append(
                    f"In Image 1, {color} marks {resolve_prompt_name(entity, appearance)} solely as a temporary ID tag "
                    f"(NEVER render {color} on the real object; replace it completely with its physical colors and materials)."
                )
    for index, ref in enumerate(references, 2):
        target = entities.get(ref["target_id"])
        name = resolve_prompt_name(target, appearance) if target else resolve_prompt_name(ref["target_id"], appearance)
        if ref["kind"] == "identity":
            lines.append(
                f"Image {index} is the AUTHORITATIVE appearance library reference for {name} ({ref['view']}) "
                f"— strictly lock {name}'s exact fur color/pattern, bear face/muzzle/ear proportions, and clothing/materials "
                f"to Image {index} when rendering them at their Image 1 position and facing direction (NEVER copy Image {index}'s old camera angle or background)."
            )
        else:
            lines.append(
                f"Image {index} supplies the initial Segment 1 scene architecture, lighting atmosphere, and decorative details "
                f"of {name} ({ref['view']}) — whenever Image 1's white model simplifies walls, colonnades, arches, skylights, "
                "or floor surfaces, draw those details from Image "
                f"{index} into Image 1's camera orientation and macro 3D space without copying Image {index}'s old viewpoint."
            )
    return "\n".join(lines)
