"""Package the saved white model for an offline, interactive Three.js preview."""

import json
from pathlib import Path
import re

from .appearance_db import (
    load_run_appearance,
    normalize_legacy_world,
    resolve_identity_color,
    resolve_prompt_name,
)
from .geometry import WEB, _passage_components
from .pipeline import read, valid_world


def _camera_presets(directory, world):
    scene_ids = {entity["scene_id"] for entity in world["entities"]}
    if not scene_ids:
        raise ValueError("The white model has no geometry to display.")
    components = _passage_components(scene_ids, [link for link in world.get("connections", [])
                                                if {link["from_scene"], link["to_scene"]} <= scene_ids])
    scenes = {scene["id"]: scene for scene in world["scenes"] if scene["id"] in scene_ids}
    camera_keys = {}
    tracked_ids = set()
    for directory_path in sorted(directory.glob("segment-*")):
        accepted_path = directory_path / "accepted.json"
        plan_path = directory_path / "plan.json"
        if accepted_path.is_file():
            attempt = read(accepted_path)["attempt"]
            plan_path = directory_path / f"attempt-{attempt:02d}" / "plan.json"
        if plan_path.is_file():
            for shot in read(plan_path)["shots"]:
                if shot.get("camera") and shot["scene_id"] in scenes:
                    camera_keys[shot["scene_id"]] = shot["camera"][-1]
                tracked_ids.update(track["entity_id"] for track in shot.get("tracks", []))

    main_group = sorted(scene_ids) if "connections" in world else components[next(iter(scenes))]
    presets = [{"label": "全景", "visible_scenes": main_group}]
    for scene_id in scenes:
        if scene_id in camera_keys or len(main_group) < len(scene_ids):
            preset = {"label": scenes[scene_id].get("label") or scene_id.replace("_", " "),
                      "visible_scenes": components[scene_id]}
            if scene_id in camera_keys:
                key = camera_keys[scene_id]
                preset.update(position=key["position"], target=key["target"], fov=max(key["fov"], 56))
            presets.append(preset)
    return presets, tracked_ids


def _bundled_three(viewer_scripts):
    three = (WEB / "vendor" / "three.module.js").read_text(encoding="utf-8")
    bundle, marker, contents = three.rpartition("export{")
    if not marker or not contents.strip().endswith("};"):
        raise ValueError("The vendored Three.js bundle does not have the expected exports.")
    exports = {}
    for definition in contents.strip()[:-2].split(","):
        source, _, name = definition.partition(" as ")
        exports[name or source] = source
    used = sorted(set(re.findall(r"\bTHREE\.(\w+)", viewer_scripts)))
    bindings = ", ".join(f"{name}: {exports[name]}" for name in used)
    return f"const THREE = (() => {{\n{bundle}\nreturn {{{bindings}}};\n}})();"


def export_world_viewer(directory, output, *, fragment=False, world=None, appearance=None):
    """Write a draggable preview of the saved world, with no CDN or server dependency."""
    directory, output = Path(directory).resolve(), Path(output).resolve()
    raw_world = read(directory / "world.json") if world is None else world
    if appearance is None:
        appearance = load_run_appearance(directory, world=raw_world)
    pure_world, _ = normalize_legacy_world(raw_world)
    world = valid_world(pure_world, strict_pure=True)
    presets, tracked_ids = _camera_presets(directory, world)
    references_path = directory / "references.json"
    if references_path.is_file():
        tracked_ids.update(ref["target_id"] for ref in read(references_path) if ref["kind"] == "identity")
    if isinstance(appearance, dict) and isinstance(appearance.get("identities"), dict):
        tracked_ids.update(appearance["identities"].keys())
    prop_colors = {}
    identity_colors = {}
    for entity in world["entities"]:
        eid = entity["id"]
        if entity["kind"] == "person" or (entity["kind"] == "prop" and eid in tracked_ids):
            label = resolve_prompt_name(entity, appearance) or entity.get("label") or eid
            presets.append({"label": label, "entity_id": eid, "visible_scenes": [entity["scene_id"]]})
            color = resolve_identity_color(entity, appearance)
            if color:
                identity_colors[eid] = color
                if entity["kind"] == "prop":
                    prop_colors[eid] = color
    data = json.dumps(
        {"world": world, "presets": presets, "prop_colors": prop_colors, "identity_colors": identity_colors},
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    mesh = (WEB / "white-model.js").read_text(encoding="utf-8").replace("export function", "function", 1)
    lighting = (WEB / "lighting.js").read_text(encoding="utf-8").replace("export function", "function", 1)
    scripts = "\n\n".join((mesh, lighting, (WEB / "orbit.js").read_text(encoding="utf-8"),
                            (WEB / "world-viewer.js").read_text(encoding="utf-8")))
    values = {"__WORLD_DATA__": data.replace("<", "\\u003c"),
              "__WORLD_SCRIPTS__": f"{_bundled_three(scripts)}\n\n{scripts}"}
    template = (WEB / "world-viewer.html").read_text(encoding="utf-8")
    result = re.sub(r"__WORLD_DATA__|__WORLD_SCRIPTS__", lambda match: values[match[0]], template)
    if not fragment:
        wrapper = (WEB / "world-viewer-standalone.html").read_text(encoding="utf-8")
        result = wrapper.replace("__WORLD_FRAGMENT__", result, 1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        file.write(result)
    return output
