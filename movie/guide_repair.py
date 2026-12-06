"""Render and check each proposed white guide before it can become an H3 condition."""
import copy
import hashlib
import json
import math

import numpy as np

from .geometry import PROXY_VERSION, build_simulation
from .media import extract
from .proxy_quality import ProxyQualityError, check_opening_cast, score_proxy_quality


def _camera_candidates(plan, staging, report, shot_index, allow_opening_change):
    """Try nearby views on the same side of a staged transfer, keeping the authored camera motion."""
    from .camera_retarget import retarget_first_shot
    from .opening_camera import ASPECT, _angles, _screen
    from .pipeline import InvalidModelData

    if shot_index == 0 and not allow_opening_change:
        return
    shot = plan["shots"][shot_index]
    key = shot["camera"][0]
    aim = np.asarray(key["target"])
    offset = np.asarray(key["position"]) - aim
    people = {e["id"] for e in staging["entities"] if e["kind"] == "person"}
    landmarks = [m for m in report.get("matches", []) if m.get("entity_id") in people] if shot_index == 0 else []
    if landmarks:
        xyz = np.array([m["world"] for m in landmarks])
        picture = np.array([m["photo_xy"] for m in landmarks])
        def error(camera):
            uv, depth = _screen(xyz, np.array(camera["position"]), *_angles(camera), camera["fov"], ASPECT)
            return np.median(np.linalg.norm(uv - picture, axis=1)) if min(depth) > 0 else float("inf")
        baseline = error(key)
    for distance, angle in [(1.12, 0), (1.12, -8), (1.12, 8), (1.2, -17), (1.2, 17),
                            (1.3, -26), (1.3, 26), (1.4, 0)]:
        a = math.radians(angle)
        c, s = math.cos(a), math.sin(a)
        delta = [c*offset[0]+s*offset[2], offset[1], -s*offset[0]+c*offset[2]]
        camera = {**key, "position": (aim + distance*np.array(delta)).tolist()}
        if landmarks and error(camera) > baseline + 8:
            continue
        try:
            framed = retarget_first_shot({"shots": [shot]}, camera, staging=staging)
        except InvalidModelData:
            continue
        candidate = copy.deepcopy(plan)
        candidate["shots"][shot_index] = framed["shots"][0]
        yield candidate


def render_verified(attempt, world, plan, opening, report, renderer, *, appearance=None,
                    accept_best_on_exhaustion=False):
    """Repair a physical obstruction first; decoded footage determines acceptance at every iteration."""
    from .interaction_visibility import inspect_interactions
    from .occlusion_repair import repair_geometry
    from .pipeline import read, write

    folder = attempt / "simulation"
    folder.mkdir(exist_ok=True)
    history = []
    best_candidates = []
    receipt = attempt / "guide-repair.json"
    candidates = None
    camera_shot = None
    fixed = False
    while True:
        scene = build_simulation(world, plan, appearance=appearance) if appearance is not None else build_simulation(world, plan)
        fingerprint = hashlib.sha256(json.dumps([PROXY_VERSION, scene], sort_keys=True).encode()).hexdigest()[:20]
        variant = folder / fingerprint
        variant.mkdir(exist_ok=True)
        step = {"candidate": fingerprint}
        failing_shot = 0
        expected = copy.deepcopy(plan["shots"][0]["camera"][0])
        frames = None
        coverage = None
        audit = None
        try:
            video = renderer(world, plan, variant)
            trajectory = read(variant / "camera_trajectory.json")["trajectory"]
            actual = trajectory[0]
            if (actual["frame"] != 0 or math.dist(actual["position"], expected["position"]) >= .0001
                    or math.dist(actual["target"], expected["target"]) >= .0001
                    or abs(actual["fov"] - expected["fov"]) >= .0001):
                raise ProxyQualityError("The exported frame-zero lens or pose changed after fitting the opening image.")
            frames = extract(video, [0], variant / "decoded-opening")
            colors_binding = appearance if appearance is not None else scene.get("identity_colors")
            coverage = (
                check_opening_cast(frames[0], world, plan["shots"][0], report, appearance=colors_binding)
                if colors_binding is not None
                else check_opening_cast(frames[0], world, plan["shots"][0], report)
            )
            audit = (
                inspect_interactions(video, scene, appearance=appearance)
                if appearance is not None
                else inspect_interactions(video, scene)
            )
            step["interaction_check"] = audit
            if not audit["passed"]:
                bad = next((e for e in audit.get("events", ()) if e.get("issues")), {})
                failing_shot = bad.get("shot", 1) - 1
                raise ProxyQualityError("Interaction is not readable in the encoded guide: " + str(audit["issues"]))
        except ProxyQualityError as exc:
            step.update(passed=False, reason=str(exc))
            quality = {}
            quality_path = variant / "proxy_quality.json"
            if quality_path.exists():
                quality = read(quality_path)
                step["render_quality"] = quality
                for i, row in enumerate(quality.get("shots", [])):
                    if not row.get("passed"):
                        failing_shot = i
                        break
            proxy_file = variant / "proxy.mp4"
            traj_file = variant / "camera_trajectory.json"
            if proxy_file.is_file() and proxy_file.stat().st_size > 0 and traj_file.is_file():
                decoded_frame = variant / "decoded-opening" / "0000.png"
                if frames and 0 in frames and frames[0].is_file():
                    decoded_frame = frames[0]
                elif not decoded_frame.is_file():
                    try:
                        decoded_frame = extract(proxy_file, [0], variant / "decoded-opening")[0]
                    except Exception:
                        decoded_frame = None
                if decoded_frame is not None and decoded_frame.is_file():
                    cand_score = score_proxy_quality(
                        quality.get("shots", []),
                        interaction_passed=step.get("interaction_check", {}).get("passed", True),
                        extra_error=str(exc),
                    )
                    best_candidates.append({
                        "score": cand_score,
                        "world": copy.deepcopy(world),
                        "plan": copy.deepcopy(plan),
                        "variant": variant,
                        "decoded": decoded_frame,
                        "coverage": coverage,
                        "quality": quality,
                        "reason": str(exc),
                    })
            history.append(step)
            write(receipt, {"passed": False, "rounds": history})
            write(attempt / "proxy_quality.json",
                  {**step.get("render_quality", {}), "passed": False, "error": str(exc)})
            if not fixed:
                repaired, blocked, notes = repair_geometry(world, plan)
                fixed = True
                if notes:
                    step["geometry_changes"] = notes
                    write(receipt, {"passed": False, "rounds": history})
                    world, plan = repaired, blocked
                    continue
            exhausted = False
            if not scene["shots"][failing_shot].get("hand_contacts"):
                exhausted = True
            else:
                if candidates is None or camera_shot != failing_shot:
                    camera_shot = failing_shot
                    candidates = _camera_candidates(plan, world, report, failing_shot,
                                                     opening.get("entry_transition") != "continue")
                candidate = next(candidates, None)
                if candidate is None:
                    exhausted = True
                else:
                    plan = candidate
                    continue
            if exhausted:
                best = max(best_candidates, key=lambda c: c["score"]) if best_candidates else None
                if accept_best_on_exhaustion and best is not None:
                    write(receipt, {
                        "passed": True,
                        "forced_best_of_attempts": True,
                        "selected": best["variant"].name,
                        "score": best["score"],
                        "reason": best["reason"],
                        "rounds": history,
                    })
                    return best["world"], best["plan"], best["variant"], best["decoded"], best["coverage"]
                if best is not None and getattr(exc, "best_candidate", None) is None:
                    exc.best_candidate = best
                raise
        step["passed"] = True
        history.append(step)
        write(receipt, {"passed": True, "selected": fingerprint, "rounds": history})
        if audit.get("checked"):
            write(attempt / "interaction-check.json", audit)
        return world, plan, variant, frames[0], coverage
