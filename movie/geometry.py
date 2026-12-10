"""Build and render a MuJoCo (default) or Three.js white-model snapshot for one film segment."""

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .appearance_db import resolve_identity_color
from .node_runtime import resolve_node_binary
from .proxy_quality import ProxyQualityError, apply_lenses, failure, inspect_proxy, lens_repairs


FPS = 24
WIDTH = 960
HEIGHT = 540
PROXY_VERSION = 20
WEB = Path(__file__).with_name("web")


def use_mujoco_renderer() -> bool:
    """Use native MuJoCo physics + OpenGL renderer by default unless CODE_MOVIES_RENDERER=threejs."""
    return os.environ.get("CODE_MOVIES_RENDERER", "mujoco").strip().lower() != "threejs"


def _write_json(path, value):
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _passage_components(scenes, connections):
    neighbors = {scene: set() for scene in scenes}
    for connection in connections:
        start, end = connection["from_scene"], connection["to_scene"]
        if start not in neighbors or end not in neighbors:
            raise ValueError(f"Connection {connection['id']!r} refers to an unknown scene.")
        if connection["kind"] in ("passage", "shared_exterior"):
            neighbors[start].add(end)
            neighbors[end].add(start)

    components = {}
    for scene in scenes:
        if scene in components:
            continue
        pending = [scene]
        reachable = {scene}
        while pending:
            adjacent = neighbors[pending.pop()] - reachable
            pending.extend(adjacent)
            reachable.update(adjacent)
        ordered = sorted(reachable)
        components.update((member, ordered) for member in ordered)
    return components


def build_simulation(world, plan, *, appearance=None):
    """Take a snapshot of detailed geometry and compile frame-indexed shots."""
    nominal_frame_count = plan["duration"] * FPS
    frame_count = plan.get("frame_count", nominal_frame_count)
    if type(frame_count) is not int or not 0 < frame_count <= nominal_frame_count:
        raise ValueError("The render frame count must be within the segment duration.")
    scenes = {scene["id"] for scene in world["scenes"]}
    entities = {entity["id"] for entity in world["entities"]}
    person_ids = {entity["id"] for entity in world["entities"] if entity.get("kind") == "person"}
    shots = copy.deepcopy(plan["shots"])
    cut_frames = [shot["start_frame"] for shot in shots]
    if (not cut_frames or cut_frames[0] != 0 or cut_frames != sorted(set(cut_frames))
            or cut_frames[-1] >= frame_count):
        raise ValueError("Shot start frames must be unique and increasing from frame 0.")
    connected_world = "connections" in world
    visible_scenes = _passage_components(scenes, world.get("connections", []))
    held_poses = {}
    conditioned_ids = set()
    for shot, end_frame in zip(shots, cut_frames[1:] + [frame_count]):
        first_frame = shot["start_frame"]
        shot["end_frame"] = end_frame
        if shot["scene_id"] not in scenes:
            raise ValueError(f"Unknown scene {shot['scene_id']!r}.")
        shot["visible_scene_ids"] = visible_scenes[shot["scene_id"]]
        _validate_keys(shot["camera"], first_frame, end_frame, "Camera")
        used_entities = set()
        for track in shot["tracks"]:
            entity_id = track["entity_id"]
            if entity_id not in entities or entity_id in used_entities:
                raise ValueError(f"Missing or duplicate track entity {entity_id!r}.")
            used_entities.add(entity_id)
            _validate_keys(track["keys"], first_frame, end_frame, f"Track {entity_id}")
            track.pop("box_ranges", None)
        hidden = set(shot.get("hidden_entity_ids") or ())
        if "identity_ids" in shot:
            active_ids = set(shot.get("identity_ids") or ()) | used_entities
            hidden.update(pid for pid in person_ids if pid not in active_ids)
        hidden &= entities
        shot["hidden_entity_ids"] = sorted(hidden)
        if connected_world:
            # Cuts change the camera. Untracked entities retain their last staged pose.
            shot["held_poses"] = {entity_id: pose for entity_id, pose in held_poses.items()
                                  if entity_id not in used_entities and entity_id not in hidden}
            for track in shot["tracks"]:
                end_pose = track["keys"][-1]
                held_poses[track["entity_id"]] = {"scene_id": shot["scene_id"],
                                                  "position": end_pose["position"], "yaw": end_pose["yaw"]}
        conditioned_ids.update(used_entities)
        conditioned_ids.update(shot.get("identity_ids", ()))
    sim_world = copy.deepcopy(world)
    from .proxy_physics import apply_door_openings, apply_terrain_clearances, normalize_person_proportions
    normalize_person_proportions(sim_world)
    apply_door_openings(sim_world, {"shots": shots})
    apply_terrain_clearances(sim_world, {"shots": shots})
    from .handoff import add_hand_contacts
    add_hand_contacts(shots, sim_world["entities"], appearance=appearance)
    prop_colors = {}
    identity_colors = {}
    for entity in sim_world["entities"]:
        eid = entity["id"]
        kind = entity["kind"]
        if kind == "prop" and eid in conditioned_ids:
            color = resolve_identity_color(entity, appearance)
            if color:
                prop_colors[eid] = color
                identity_colors[eid] = color
        elif kind == "person":
            color = resolve_identity_color(entity, appearance)
            if color:
                identity_colors[eid] = color
    sim = {
        "proxy_version": PROXY_VERSION,
        "renderer": "mujoco" if use_mujoco_renderer() else "threejs",
        "width": WIDTH,
        "height": HEIGHT,
        "fps": FPS,
        "frames": frame_count,
        "look": plan.get("look") or plan.get("prompt", ""),
        "world": sim_world,
        "shots": shots,
        "prop_colors": prop_colors,
        "identity_colors": identity_colors,
    }
    if plan.get("mujoco_state"):
        sim["mujoco_state"] = copy.deepcopy(plan["mujoco_state"])
    return sim


def _validate_keys(keys, first_frame, end_frame, label):
    frames = [key["frame"] for key in keys]
    if not frames or frames != sorted(set(frames)) or not first_frame <= frames[0] <= frames[-1] < end_frame:
        raise ValueError(f"{label} keyframes must increase within frames {first_frame}–{end_frame - 1}.")


def _render(simulation, data_path, video_path, camera_path, *, samples=1):
    _write_json(data_path, simulation)
    temporary_video = video_path.with_suffix(".partial.mp4")
    temporary_camera = camera_path.with_suffix(".partial.json")
    try:
        if use_mujoco_renderer():
            from .mujoco_engine import render_simulation_mujoco
            render_simulation_mujoco(simulation, temporary_video, temporary_camera)
        else:
            node = resolve_node_binary()
            if not node:
                raise RuntimeError("Three.js rendering requires Node.js.")
            if not shutil.which("ffmpeg"):
                raise RuntimeError("Three.js rendering requires FFmpeg.")
            env = dict(os.environ)
            env.pop("MINIMAX_API_KEY", None)
            try:
                subprocess.run(
                    [node, str(WEB / "export.cjs"), str(data_path), str(temporary_video), str(temporary_camera), str(samples)],
                    check=True,
                    timeout=900,
                    capture_output=True,
                    text=True,
                    env=env,
                )
            except subprocess.CalledProcessError as error:
                raise RuntimeError(f"Three.js render failed: {error.stderr.strip()}") from error
        temporary_video.replace(video_path)
        temporary_camera.replace(camera_path)
    finally:
        temporary_video.unlink(missing_ok=True)
        temporary_camera.unlink(missing_ok=True)


def _check_candidate(video, simulation, quality_path):
    try:
        return inspect_proxy(video, simulation)
    except ProxyQualityError as error:
        _write_json(quality_path, {"passed": False, "error": str(error)})
        raise


def _repair_flashes(quality, simulation, data, video, camera, quality_path):
    if not any(row.get("flash_count") for row in quality):
        return quality
    # Supersample geometry and area-average it back to the delivery resolution.
    # The second export uses exactly the original shot times, poses and camera.
    _render(simulation, data, video, camera, samples=2)
    return _check_candidate(video, simulation, quality_path)


def render_proxy(world, plan, attempt_dir, *, appearance=None):
    """Render one cut proxy and preserve the data needed to audit the H3 request."""
    attempt_dir = Path(attempt_dir).resolve()
    video_path = attempt_dir / "proxy.mp4"
    submission = attempt_dir / "submission.json"
    record = json.loads(submission.read_text()) if submission.is_file() else {}
    if ((attempt_dir / "video.mp4").exists() or record.get("task_id") or record.get("state") in
            {"creating", "uncertain", "submitted", "failed", "cancelled"}):
        if not video_path.is_file():
            raise FileNotFoundError(f"The white guide originally submitted for {attempt_dir} is missing.")
        return video_path
    simulation_dir = attempt_dir / "simulation"
    simulation_dir.mkdir(parents=True, exist_ok=True)
    simulation = build_simulation(world, plan, appearance=appearance)
    data_path = simulation_dir / "scene.json"
    camera_path = attempt_dir / "camera_trajectory.json"
    manifest_path = attempt_dir / "proxy_manifest.json"
    quality_path = attempt_dir / "proxy_quality.json"
    prior_quality = json.loads(quality_path.read_text()) if quality_path.is_file() else {}
    cached = False
    repairs = []
    if all(path.is_file() and path.stat().st_size for path in (data_path, video_path, camera_path, manifest_path)):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("proxy_version") == PROXY_VERSION:
            prior_simulation = json.loads(data_path.read_text(encoding="utf-8"))
            cached = prior_simulation == simulation
            if cached:
                repairs = manifest.get("lens_repairs", [])
            if not cached and manifest.get("lens_repairs"):
                # A crash can leave the verified guide on disk immediately before
                # the pipeline persists the corrected plan. Match the whole scene.
                recovered = copy.deepcopy(simulation)
                try:
                    matched = apply_lenses(recovered["shots"], manifest["lens_repairs"], match_old=True)
                except (KeyError, IndexError, StopIteration):
                    matched = False
                if matched and recovered == prior_simulation:
                    simulation = recovered
                    cached = True
                    repairs = manifest["lens_repairs"]
            if not cached and prior_quality.get("passed") is not False:
                # Earlier versions did not inspect the guide. A changed plan
                # may replace an unusable unsent cache, but not a valid one.
                try:
                    previous = inspect_proxy(video_path, prior_simulation)
                except ProxyQualityError:
                    previous = []
                if previous and all(row["passed"] for row in previous):
                    raise ValueError("This attempt already has a proxy for a different simulation.")

    with TemporaryDirectory(dir=simulation_dir) as temp:
        folder = Path(temp)
        video, camera, data = (folder / path.name for path in (video_path, camera_path, data_path))
        if cached:
            try:
                quality = inspect_proxy(video_path, simulation)
            except ProxyQualityError:
                cached = False  # Invalid or truncated pre-submission cache; render it again.
        if not cached:
            _render(simulation, data, video, camera)
            quality = _check_candidate(video, simulation, quality_path)
        original_quality = quality
        if any(not row["passed"] for row in quality):
            repairs = lens_repairs(simulation["shots"], quality)
            if repairs:
                apply_lenses(simulation["shots"], repairs)
                _render(simulation, data, video, camera)
                quality = _check_candidate(video, simulation, quality_path)
                cached = False
        samples = manifest.get("render_samples", 1) if cached else 1
        if any(row.get("flash_count") for row in quality):
            quality = _repair_flashes(quality, simulation, data, video, camera, quality_path)
            samples = 2
            cached = False
        passed = all(row["passed"] for row in quality)
        if not cached or not prior_quality.get("passed") or prior_quality.get("shots") != quality:
            _write_json(quality_path, {"passed": passed, "shots": quality,
                                       "before_repair": original_quality if quality is not original_quality else [],
                                       "lens_repairs": repairs, "render_samples": samples})
        if not cached and video.is_file() and video.stat().st_size > 0:
            manifest_path.unlink(missing_ok=True)  # The manifest commits the three artifacts as a set.
            video.replace(video_path)
            camera.replace(camera_path)
            data.replace(data_path)
        if repairs:
            apply_lenses(plan["shots"], repairs)
        if not passed:
            _write_json(manifest_path, {
                "proxy_version": PROXY_VERSION,
                "render_samples": samples,
                "lens_repairs": repairs,
                "width": simulation["width"],
                "height": simulation["height"],
                "fps": simulation["fps"],
                "frames": simulation["frames"],
                "cuts": [shot["start_frame"] for shot in simulation["shots"][1:]],
                "visible_scene_ids": [shot["visible_scene_ids"] for shot in simulation["shots"]],
                "person_colors": {entity["id"]: simulation["identity_colors"][entity["id"]]
                                  for entity in world["entities"]
                                  if entity["kind"] == "person" and entity["id"] in simulation["identity_colors"]},
                "prop_colors": simulation["prop_colors"],
                "identity_colors": simulation["identity_colors"],
            })
            raise ProxyQualityError(failure(quality))

    _write_json(manifest_path, {
        "proxy_version": PROXY_VERSION,
        "render_samples": samples,
        "lens_repairs": repairs,
        "width": simulation["width"],
        "height": simulation["height"],
        "fps": simulation["fps"],
        "frames": simulation["frames"],
        "cuts": [shot["start_frame"] for shot in simulation["shots"][1:]],
        "visible_scene_ids": [shot["visible_scene_ids"] for shot in simulation["shots"]],
        "person_colors": {entity["id"]: simulation["identity_colors"][entity["id"]]
                          for entity in world["entities"]
                          if entity["kind"] == "person" and entity["id"] in simulation["identity_colors"]},
        "prop_colors": simulation["prop_colors"],
        "identity_colors": simulation["identity_colors"],
    })
    return video_path


def render_detailed(world, plan, output_dir, *, appearance=None):
    """Export the confirmed world along a shot timeline with all detailed geometry."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / "white_model.mp4"
    simulation = build_simulation(world, plan, appearance=appearance)
    quality_path = output_dir / "render_quality.json"
    with TemporaryDirectory(dir=output_dir) as tmp:
        data, video, camera = (Path(tmp) / name for name in ("scene.json", "white_model.mp4", "camera_trajectory.json"))
        _render(simulation, data, video, camera)
        first = _check_candidate(video, simulation, quality_path)
        quality = _repair_flashes(first, simulation, data, video, camera, quality_path)
        passed = not any(row.get("flash_count") for row in quality)
        _write_json(quality_path, {"motion_passed": passed, "shots": quality, "render_samples": 1 if first is quality else 2,
                                   "before_repair": first if first is not quality else [],
                                   **({"forced_best_of_attempts": True} if not passed else {})})
        video.replace(video_path)
        data.replace(output_dir / data.name)
        camera.replace(output_dir / camera.name)
    return video_path


def discard_simulation(attempt_dir):
    """Release the temporary simulation after its generation segment is accepted."""
    directory = Path(attempt_dir) / "simulation"
    if directory.is_dir():
        shutil.rmtree(directory)
