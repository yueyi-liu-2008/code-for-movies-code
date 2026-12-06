"""Rebuild and render a connected white model from already accepted footage."""

import copy
import shutil
from pathlib import Path

from .appearance_db import load_run_appearance, normalize_legacy_world
from .geometry import render_detailed
from .media import FPS, evidence, inspect_video, join
from .pipeline import (InvalidModelData, PipelineError, normalize_prep, read,
                       status, valid_plan, valid_world, validate_retrieval_output,
                       with_model_validation, write, overlay)


def _footage_timeline(segment, video):
    frame_count, detected = inspect_video(video)
    if not frame_count:
        raise PipelineError(f"The accepted clip at {video} has no decodable frames.")

    timeline = copy.deepcopy(segment)
    shot_count = len(timeline["shots"])
    if len(detected) == shot_count - 1:
        for shot, cut in zip(timeline["shots"][1:], detected):
            shot["start_frame"] = cut
    if timeline["shots"][-1]["start_frame"] >= frame_count:
        raise PipelineError(f"The accepted clip ends before the last identified shot at {video}.")
    timeline["duration"] = (frame_count + FPS - 1) // FPS
    return timeline, frame_count, detected


def _end_state(staging, plan):
    world = copy.deepcopy(staging)
    entities = {entity["id"]: entity for entity in world["entities"]}
    for shot in plan["shots"]:
        for track in shot["tracks"]:
            entity = entities[track["entity_id"]]
            if entity["kind"] in ("person", "prop"):
                key = track["keys"][-1]
                entity.update(scene_id=shot["scene_id"], position=key["position"], yaw=key["yaw"])
    return world


def _rebuild_clip(source, home, segment, archive, video, world, agent, identities, references, *, appearance=None):
    timeline, frame_count, detected = _footage_timeline(segment, video)
    plan_path = home / "plan.json"

    def validate(plan):
        staging = normalize_prep(plan, timeline, world, references, False, identities=identities, connected=True)
        for shot in plan["shots"]:
            for keys in (shot["camera"], *(track["keys"] for track in shot["tracks"])):
                if keys[-1]["frame"] >= frame_count:
                    raise InvalidModelData(f"The last key must be before actual frame {frame_count}.")
        plan["frame_count"] = frame_count
        return staging

    guide_path = archive / "plan.json"
    guide_video = archive / "proxy.mp4"
    if (not plan_path.is_file() and hasattr(agent, "_request") and guide_path.is_file() and guide_video.is_file()
            and len(detected) == len(segment["shots"]) - 1 and getattr(agent, "budget", None) != "full"):
        from .rebuild_delta import fit
        guide = read(guide_path)
        known = {e["id"] for e in world["entities"]}
        same_shots = [s["scene_id"] for s in guide["shots"]] == [s["scene_id"] for s in timeline["shots"]]
        if same_shots and all(s["scene_id"] in {k["id"] for k in world["scenes"]} for s in guide["shots"]) and all(
                e["id"] in known for e in guide["setup"]["entities"]) and guide.get("opening_frame"):
            status(f"正在对照 {home.name} 的成片与原始白模，用视觉观测校正相机和轨迹。")
            try:
                staging = overlay(world, guide["setup"], identities=identities)
                corrected, observation = fit(guide, timeline, frame_count, video, guide_video, staging, agent, home, appearance=appearance)
                write(home / "rebuild-observations.json", observation)
                if corrected is not None:
                    validate(corrected)
                    write(plan_path, corrected)
            except (InvalidModelData, ValueError) as exc:
                status(f"局部标定无法还原此镜头，转为完整重建。{exc}")
    if plan_path.is_file():
        plan = read(plan_path)
        staging = validate(plan)
    else:
        status(f"正在读取 {home.name} 已有成片，重建连通白模。")
        attachments_path = home / "evidence.json"
        if attachments_path.is_file():
            manifest = read(attachments_path)
            panels = [home / "frames" / name for name in manifest["panels"]]
        else:
            manifest, panels = evidence(video, None, timeline, home / "frames")
            write(attachments_path, manifest)
        if manifest["frame_count"] != frame_count:
            raise PipelineError(f"The decoded frame count changed for the accepted clip at {video}.")

        retrieved = None
        supporting = references
        if hasattr(agent, "retrieve"):
            retrieved = validate_retrieval_output(
                agent.retrieve(source, references, timeline, world, identities, home / "retrieval",
                               transition=timeline.get("entry_transition", "cut"), purpose="rebuild")
            )
            supporting = retrieved["selected"]
        reference_candidates = []
        for ref in supporting:
            panels.append(source / ref["file"])
            reference_candidates.append({**{key: value for key, value in ref.items() if key != "file"},
                                         "attachment": len(panels)})
        context = {
            "rebuild_from_footage": True,
            "story": (source / "story.txt").read_text(encoding="utf-8"),
            "segment": timeline,
            "world": world,
            "evidence": {**manifest, "footage_attachments": list(range(1, len(manifest["panels"]) + 1))},
            "identities": identities,
            "reference_candidates": reference_candidates,
            "initial": False,
            "entry_transition": timeline.get("entry_transition", "cut"),
        }
        if retrieved is not None:
            context["retrieval"] = {"purpose": "rebuild", "opening": [], "video": retrieved["video"]}
        plan, staging = with_model_validation(agent.prepare, validate, context, panels)
        write(plan_path, plan)

    write(home / "world.json", staging)
    status(f"正在本地渲染 {home.name} 白模预览。")
    preview = render_detailed(staging, plan, home, appearance=appearance)
    final_world = _end_state(staging, plan)
    write(home / "end-world.json", final_world)
    return preview, final_world


def rebuild_world(source, output, agent, *, from_segment=2):
    """Reuse the downloaded videos. Return the joined local white-model preview."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or source in output.parents or output in source.parents:
        raise PipelineError("Choose a separate rebuild directory outside the source run.")
    plan = valid_plan(read(source / "plan.json"))
    segments = plan["segments"]
    if not 2 <= from_segment <= len(segments):
        raise PipelineError("The rebuild must start at an existing segment after the first.")
    raw_previous_world = read(source / f"segment-{from_segment - 1:02d}" / "accepted.json")["world"]
    previous_world, _ = normalize_legacy_world(raw_previous_world, identities=plan.get("identities", []))
    appearance = load_run_appearance(source, world=raw_previous_world, plan=plan)
    work = []
    for index in range(from_segment, len(segments) + 1):
        archived = source / f"segment-{index:02d}" / "accepted.json"
        if not archived.is_file():
            raise PipelineError(f"Segment {index} must have an accepted film in the source run.")
        video = archived.parent / read(archived)["video"]
        if not video.is_file():
            raise PipelineError(f"The accepted clip is missing at {video}.")
        work.append((index, video))

    manifest_path = output / "rebuild.json"
    settings = {"source": str(source), "from_segment": from_segment}
    if manifest_path.is_file():
        progress = read(manifest_path)
        if any(progress.get(key) != value for key, value in settings.items()):
            raise PipelineError("This rebuild directory belongs to a different source or start segment.")
    else:
        output.mkdir(parents=True, exist_ok=True)
        if any(path.name != ".run.lock" for path in output.iterdir()):
            raise PipelineError("Choose an empty rebuild directory.")
        progress = {**settings, "segments": []}
        write(manifest_path, progress)

    completed = {row["segment"] for row in progress["segments"]}
    previews = []
    changed = False
    for index, video in work:
        home = output / f"segment-{index:02d}"
        preview = home / "white_model.mp4"
        end_path = home / "end-world.json"
        if index in completed and preview.is_file() and end_path.is_file():
            previous_world = read(end_path)
        else:
            home.mkdir(exist_ok=True)
            preceding = source / f"segment-{index - 1:02d}" / "accepted.json"
            previous_refs = read(preceding)["references"]
            references = previous_refs
            if not hasattr(agent, "retrieve"):
                visible_scenes = {shot["scene_id"] for shot in segments[index - 1]["shots"]}
                references = [ref for ref in previous_refs if ref["kind"] == "scene"
                              and ref["target_id"] in visible_scenes and (source / ref["file"]).is_file()][-4:]
            preview, previous_world = _rebuild_clip(
                source, home, segments[index - 1], video.parent, video,
                previous_world, agent, plan.get("identities", []), references,
                appearance=appearance,
            )
            changed = True
            progress["segments"] = [row for row in progress["segments"] if row["segment"] < index]
            progress["segments"].append({"segment": index, "source_video": str(video.relative_to(source)),
                                         "preview": str(preview.relative_to(output))})
            write(manifest_path, progress)
        previews.append(preview)

    pure_world, _ = normalize_legacy_world(previous_world, identities=plan.get("identities", []))
    valid_world(pure_world, connected=bool(pure_world.get("connections")), strict_pure=True)
    write(output / "world.json", pure_world)
    write(output / "appearance.json", appearance)
    result = output / "white_model.mp4"
    if changed or not result.is_file():
        if len(previews) == 1:
            # Single segment: keep the original Three.js pixels and skip a second encode.
            tmp = result.with_suffix(".partial.mp4")
            shutil.copyfile(previews[0], tmp)
            tmp.replace(result)
        else:
            join(previews, result)
    return result
