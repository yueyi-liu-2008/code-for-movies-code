"""Relocalize a level-roll Three.js camera against a generated photographic opening."""

import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from .geometry import WEB, _passage_components, build_simulation
from .node_runtime import resolve_node_binary
from .pipeline import PipelineError, read, write
from .rebuild_delta import _blocked, _blocking_boxes, _is_structural_prop_part

VERSION = 3
OBSERVATION_VERSION = 2
MAX_ROUNDS = 3
ASPECT = 16 / 9
DEFAULT_MIN_CLEARANCE = 0.08


def _scene_blocking_boxes(world, shot=None):
    entities = world.get("entities") or ()
    visible = set()
    if shot:
        if shot.get("visible_scene_ids"):
            visible = set(shot["visible_scene_ids"])
        elif world.get("scenes") and shot.get("scene_id"):
            comps = _passage_components([s["id"] for s in world["scenes"]], world.get("connections", ()))
            visible = set(comps.get(shot["scene_id"], (shot["scene_id"],)))
        elif shot.get("scene_id"):
            visible = {shot["scene_id"]}
    filtered = [
        e for e in entities
        if e.get("parts") and (not visible or e.get("scene_id") in visible)
    ]
    return _blocking_boxes(filtered, include_structural_props=True)


def _point_in_box(point, box, tol=0.02):
    _, (x, y, z), cs, sn, half = box
    sx, sy, sz = float(point[0]) - x, float(point[1]) - y, float(point[2]) - z
    lx = cs * sx - sn * sz
    ly = sy
    lz = sn * sx + cs * sz
    return abs(lx) <= half[0] + tol and abs(ly) <= half[1] + tol and abs(lz) <= half[2] + tol


def _sightline_blocked(eye, target_points, boxes):
    """True iff boxes and target_points are non-empty and EVERY target point is occluded by a box not containing it."""
    if not boxes or not target_points:
        return False
    for pt in target_points:
        occluders = [b for b in boxes if not _point_in_box(pt, b, tol=0.02)]
        if not occluders or not _blocked(eye, pt, occluders):
            return False
    return True


def _shot_sightline_targets(world, shot, camera=None):
    """Return frame-0 world target centroids for active cast/props (or [camera.target] fallback)."""
    entities = {e["id"]: e for e in (world or {}).get("entities") or ()}
    visible = set()
    if shot:
        if shot.get("visible_scene_ids"):
            visible = set(shot["visible_scene_ids"])
        elif (world or {}).get("scenes") and shot.get("scene_id"):
            comps = _passage_components([s["id"] for s in world["scenes"]], world.get("connections", ()))
            visible = set(comps.get(shot["scene_id"], (shot["scene_id"],)))
        elif shot.get("scene_id"):
            visible = {shot["scene_id"]}
    active_ids = list(
        dict.fromkeys([
            *(shot.get("identity_ids") or () if shot else ()),
            *(t["entity_id"] for t in (shot.get("tracks") or ()) if shot and t.get("entity_id")),
        ])
    )
    track_pos = {}
    for t in (shot.get("tracks") or () if shot else ()):
        eid = t.get("entity_id")
        keys = t.get("keys") or ()
        if eid and keys and keys[0].get("position") is not None:
            track_pos[eid] = keys[0]["position"]
    targets = []
    for eid in active_ids:
        ent = entities.get(eid)
        if not ent or ent.get("kind") not in ("person", "prop"):
            continue
        if visible and ent.get("scene_id") not in visible and eid not in track_pos:
            continue
        if ent.get("kind") == "prop":
            if ent.get("structure_type") in ("building", "wall_barrier", "archway"):
                continue
            if any(_is_structural_prop_part(ent, p, False) for p in ent.get("parts") or ()):
                continue
        pos = track_pos.get(eid) or ent.get("position")
        size = ent.get("size") or (0.3, 0.3, 0.3)
        if not pos or len(pos) != 3:
            continue
        frac = 0.72 if ent.get("kind") == "person" else 0.5
        targets.append([float(pos[0]), float(pos[1]) + float(size[1]) * frac, float(pos[2])])
    if not targets and camera and camera.get("target") is not None:
        targets.append([float(v) for v in camera["target"]])
    return targets


def camera_clearance_margin(eye, boxes):
    """Signed clearance outside all blocking boxes (<= 0 iff inside/on a box)."""
    if not boxes:
        return float("inf")
    ex, ey, ez = float(eye[0]), float(eye[1]), float(eye[2])
    best = float("inf")
    for _, (x, y, z), cs, sn, half in boxes:
        sx, sy, sz = ex - x, ey - y, ez - z
        lx = cs * sx - sn * sz
        ly = sy
        lz = sn * sx + cs * sz
        margin = max(abs(lx) - half[0], abs(ly) - half[1], abs(lz) - half[2])
        if margin < best:
            best = margin
    return best


def _push_out_of_boxes(eye, boxes, *, min_clearance=DEFAULT_MIN_CLEARANCE, target_points=()):
    """Generate deterministic unblocked candidate eye positions near `eye`."""
    eye_arr = np.asarray(eye, dtype=float)
    if not boxes:
        return [eye_arr]
    candidates = []
    ex, ey, ez = float(eye_arr[0]), float(eye_arr[1]), float(eye_arr[2])
    pad = min_clearance + 0.02
    if target_points and _sightline_blocked(eye_arr, target_points, boxes):
        for pt in target_points:
            pt_arr = np.asarray(pt, dtype=float)
            diff = pt_arr - eye_arr
            dist = float(np.linalg.norm(diff))
            if dist <= 1e-6:
                continue
            unit_dir = diff / dist
            lat_len = math.hypot(unit_dir[0], unit_dir[2])
            lateral = np.array([-unit_dir[2] / lat_len, 0.0, unit_dir[0] / lat_len], dtype=float) if lat_len > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=float)
            for box in boxes:
                if _point_in_box(pt_arr, box, tol=0.02):
                    continue
                _, (bx, by, bz), cs, sn, half = box
                sx, sy, sz = ex - bx, ey - by, ez - bz
                dx, dy, dz = float(diff[0]), float(diff[1]), float(diff[2])
                lo, hi = 0.0, 0.975
                hit = True
                for a, b, h in zip(
                    (cs * sx - sn * sz, sy, sn * sx + cs * sz),
                    (cs * dx - sn * dz, dy, sn * dx + cs * dz),
                    half,
                ):
                    if abs(b) < 1e-6:
                        if abs(a) > h:
                            hit = False
                            break
                    else:
                        p, q = (-h - a) / b, (h - a) / b
                        lo, hi = max(lo, min(p, q)), min(hi, max(p, q))
                        if lo >= hi:
                            hit = False
                            break
                if hit and 0.0 < hi < 0.975:
                    exit_pt = eye_arr + (hi * dist + pad) * unit_dir
                    candidates.append(exit_pt)
                    candidates.append(exit_pt + lateral * 0.35)
                    candidates.append(exit_pt - lateral * 0.35)
    for _, (x, y, z), cs, sn, half in boxes:
        sx, sy, sz = ex - x, ey - y, ez - z
        lx = cs * sx - sn * sz
        ly = sy
        lz = sn * sx + cs * sz
        pen = [half[0] - abs(lx), half[1] - abs(ly), half[2] - abs(lz)]
        if min(pen) >= -min_clearance:
            # Push along shallowest penetration axes (world-aligned from box local axes)
            for axis in sorted(range(3), key=lambda a: pen[a]):
                if axis == 0:
                    nlx = math.copysign(half[0] + pad, lx if lx != 0 else 1.0)
                    wx = x + cs * nlx + sn * lz
                    wz = z - sn * nlx + cs * lz
                    candidates.append(np.array([wx, ey, wz], dtype=float))
                elif axis == 1:
                    nly = math.copysign(half[1] + pad, ly if ly != 0 else 1.0)
                    candidates.append(np.array([ex, y + nly, ez], dtype=float))
                else:
                    nlz = math.copysign(half[2] + pad, lz if lz != 0 else 1.0)
                    wx = x + cs * lx + sn * nlz
                    wz = z - sn * lx + cs * nlz
                    candidates.append(np.array([wx, ey, wz], dtype=float))
    dirs = (
        (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0),
        (0.707, 0, 0.707), (-0.707, 0, 0.707), (0.707, 0, -0.707), (-0.707, 0, -0.707),
        (0.707, 0.5, 0), (-0.707, 0.5, 0), (0, 0.5, 0.707), (0, 0.5, -0.707),
    )
    for dist in (0.12, 0.25, 0.45):
        for dx, dy, dz in dirs:
            candidates.append(eye_arr + np.array([dx * dist, dy * dist, dz * dist], dtype=float))
    unblocked = [
        pos for pos in candidates
        if not _blocked(pos, pos, boxes) and not _sightline_blocked(pos, target_points, boxes)
    ]
    unblocked.sort(
        key=lambda pos: (
            0 if camera_clearance_margin(pos, boxes) >= min_clearance else 1,
            float(np.linalg.norm(pos - eye_arr)),
        )
    )
    return unblocked


class OpeningPhotoMismatch(PipelineError):
    """The measured photo fails its geometry checks and a visible alternate seed exists."""

    def __init__(self, selection):
        super().__init__("Opening photo and scene disagree on independently measured role contours, "
                         "withheld landmarks and rigid edges. A visible alternate seed was saved.")
        self.selection = selection


def _axes(yaw, pitch):
    if not (math.isfinite(yaw) and math.isfinite(pitch)):
        raise PipelineError("Camera orientation angles must be finite.")
    sy, cy = math.sin(yaw), math.cos(yaw)
    sp, cp = math.sin(pitch), math.cos(pitch)
    return np.array([[cy, 0., -sy], [-sy*sp, cp, -cy*sp], [-sy*cp, -sp, -cy*cp]])


def _angles(camera):
    direction = np.subtract(camera["target"], camera["position"])
    return math.atan2(-direction[0], -direction[2]), math.atan2(-direction[1], math.hypot(direction[0], direction[2]))


def _screen(xyz, eye, yaw, pitch, fov, aspect):
    xyz_arr = np.asarray(xyz, dtype=float)
    eye_arr = np.asarray(eye, dtype=float)
    if (xyz_arr.ndim != 2 or xyz_arr.shape[1] != 3 or eye_arr.shape != (3,)
            or not np.isfinite(xyz_arr).all() or not np.isfinite(eye_arr).all()
            or not (math.isfinite(yaw) and math.isfinite(pitch) and math.isfinite(fov) and math.isfinite(aspect))
            or not (0.0 < fov < 180.0) or aspect <= 0.0):
        raise PipelineError("Camera projection requires finite 3D points, eye position, angles, aspect, and FOV.")
    offset = xyz_arr - eye_arr
    if not np.isfinite(offset).all() or float(np.max(np.abs(offset), initial=0.0)) > 1e100:
        raise PipelineError("Camera projection coordinates exceed finite numerical range.")
    axes = _axes(yaw, pitch)
    # Explicit einsum contraction avoids Apple Accelerate dgemm spurious FPU warning flags on large vertex batches.
    view = np.einsum("ij,kj->ik", offset, axes)
    depth = view[:, 2]
    image = view[:, :2] / np.maximum(depth[:, None], .01)
    image *= np.array([50 / aspect, -50]) / math.tan(math.radians(fov) / 2)
    return image + 50, depth


def _solve_camera_dof(
    seed,
    xyz,
    obs,
    *,
    aspect=ASPECT,
    focus_indices=(),
    use_fov=True,
    inlier_thresh=4.0,
    min_inlier_ratio=0.65,
    max_median_err=2.6,
    max_p90_err=4.5,
    boxes=(),
    min_clearance=DEFAULT_MIN_CLEARANCE,
    target_points=(),
):
    xyz = np.asarray(xyz, dtype=float)
    obs = np.asarray(obs, dtype=float)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or obs.shape != (len(xyz), 2)
            or len(xyz) < 6 or not np.isfinite(xyz).all() or not np.isfinite(obs).all()
            or float(np.max(np.abs(xyz), initial=0.0)) > 1e100):
        raise PipelineError("Opening camera needs at least six finite 3D–2D correspondences.")
    eye = np.array(seed["position"], dtype=float)
    target = np.array(seed["target"], dtype=float)
    fov = float(seed["fov"])
    if (eye.shape != (3,) or target.shape != (3,) or not np.isfinite(eye).all()
            or not np.isfinite(target).all() or not math.isfinite(fov)):
        raise PipelineError("The authored opening camera has non-finite position, target, or field of view.")
    yaw, pitch = _angles(seed)
    distance = float(np.linalg.norm(target - eye))
    if not math.isfinite(distance) or distance <= .03 or distance > 1e100 or not 0 < fov < 179:
        raise PipelineError("The authored opening camera has invalid distance or field of view.")
    n = len(xyz)
    indices = np.arange(n)
    covered = np.percentile(obs, 90, axis=0) - np.percentile(obs, 10, axis=0)
    dof = 6 if use_fov else 5
    fov_min = max(12.0, 0.55 * fov)
    fov_max = min(115.0, 1.55 * fov)
    log_min = math.log(fov_min / fov)
    log_max = math.log(fov_max / fov)
    prior_scale = math.sqrt(0.25)

    def _fov_for(p):
        if not use_fov:
            return fov
        return float(np.clip(fov * math.exp(p[5]), fov_min, fov_max))

    def predict(p):
        return _screen(xyz, eye + p[:3] * distance, yaw + p[3], pitch + p[4], _fov_for(p), aspect)

    def jacobian(p, predicted):
        return np.stack([(predict(p + step)[0] - predicted) * 10000 for step in np.eye(dof) * .0001], axis=2)

    def optimize(sample_indices, initial):
        p = initial.copy()
        max_trans = 4.0 if use_fov else 3.0
        start_eye = eye + initial[:3] * distance
        start_margin = camera_clearance_margin(start_eye, boxes) if boxes else float("inf")
        start_sight_blocked = _sightline_blocked(start_eye, target_points, boxes) if (boxes and target_points) else False

        def _objective(p_vec, pred_pts):
            val = float(np.sum(np.hypot(np.linalg.norm((pred_pts - obs)[sample_indices], axis=1), 2)))
            if use_fov:
                val += (prior_scale * p_vec[5]) ** 2
            if boxes:
                margin = camera_clearance_margin(eye + p_vec[:3] * distance, boxes)
                if margin < min_clearance:
                    val += 12.0 * (min_clearance - margin) ** 2
            return val

        for _ in range(45):
            pred, depth = predict(p)
            error = (pred - obs)[sample_indices]
            norm = np.linalg.norm(error, axis=1)
            weights = np.minimum(1, 2 / np.maximum(norm, .01)) ** .5
            J = (jacobian(p, pred)[sample_indices] * weights[:, None, None]).reshape(-1, dof)
            rhs = (-error * weights[:, None]).reshape(-1)
            if use_fov:
                prior_row = np.zeros((1, dof), dtype=float)
                prior_row[0, 5] = prior_scale
                J = np.vstack([J, prior_row])
                rhs = np.concatenate([rhs, [-prior_scale * p[5]]])
            if not (np.isfinite(J).all() and np.isfinite(rhs).all()):
                break
            delta = np.linalg.lstsq(J, rhs, rcond=1e-7)[0]
            if not np.isfinite(delta).all():
                break
            length = np.linalg.norm(delta)
            if not math.isfinite(length) or length < 1e-6:
                break
            delta *= min(1, .45 / length)
            old = _objective(p, pred)
            for step in (1., .5, .25, .125, .0625):
                trial = p + delta * step
                if not np.isfinite(trial).all():
                    continue
                if abs(pitch + trial[4]) > math.radians(85) or np.linalg.norm(trial[:3]) > max_trans or abs(trial[3]) > math.pi * 4:
                    continue
                if use_fov and not (log_min <= trial[5] <= log_max):
                    continue
                if boxes:
                    trial_eye = eye + trial[:3] * distance
                    trial_margin = camera_clearance_margin(trial_eye, boxes)
                    if start_margin > 0.0 and trial_margin <= 0.0:
                        continue
                    if start_margin <= 0.0 and trial_margin < start_margin:
                        continue
                    if target_points and not start_sight_blocked and _sightline_blocked(trial_eye, target_points, boxes):
                        continue
                try:
                    trial_prediction, z = predict(trial)
                except PipelineError:
                    continue
                if np.min(z[sample_indices]) <= .03:
                    continue
                obj = _objective(trial, trial_prediction)
                if obj < old:
                    p = trial
                    break
            else:
                break
        return p

    rng = np.random.default_rng(6814)
    trials = [indices]
    if n > 6:
        trials += [rng.choice(n, 6, replace=False) for _ in range(min(20, 2 * n))]
    best, best_score = None, None
    for sample in trials:
        p = optimize(sample, np.zeros(dof))
        projected, depth = predict(p)
        errors = np.linalg.norm(projected - obs, axis=1)
        score = np.minimum(errors, 5).sum() + 5 * np.sum(depth <= .03)
        if boxes:
            trial_eye = eye + p[:3] * distance
            margin = camera_clearance_margin(trial_eye, boxes)
            if margin <= 0.0:
                score += 1e6
            elif margin < min_clearance:
                score += 25.0 * (min_clearance - margin)
            if target_points and _sightline_blocked(trial_eye, target_points, boxes):
                score += 1e6
        if best_score is None or score < best_score:
            best, best_score = p, score
    projected, depth = predict(best)
    inliers = indices[(np.linalg.norm(projected - obs, axis=1) <= inlier_thresh) & (depth > .03)]
    if len(inliers) < max(6, math.ceil(min_inlier_ratio * n)):
        raise PipelineError("The photograph and 3D scene do not support a common camera pose.")
    def _passes_loo(p_vec, inl_idx):
        held = []
        for excluded in inl_idx:
            tr = inl_idx[inl_idx != excluded]
            alt = optimize(tr, p_vec)
            pred_alt, _ = predict(alt)
            held.append(float(np.linalg.norm(pred_alt[excluded] - obs[excluded])))
        return held if (np.median(held) <= 3.5 and np.percentile(held, 85) <= 7) else None

    p = optimize(inliers, best)
    fitted_eye = eye + p[:3] * distance
    fitted_margin = camera_clearance_margin(fitted_eye, boxes) if boxes else float("inf")
    fitted_sight_blocked = _sightline_blocked(fitted_eye, target_points, boxes) if (boxes and target_points) else False
    if boxes and (fitted_margin < min_clearance or fitted_sight_blocked):
        best_cleared = None
        best_cleared_score = None
        best_unblocked = None
        best_unblocked_score = None
        for cand_eye in _push_out_of_boxes(fitted_eye, boxes, min_clearance=min_clearance, target_points=target_points):
            cand_margin = camera_clearance_margin(cand_eye, boxes)
            if fitted_margin > 0.0 and not fitted_sight_blocked and cand_margin < min_clearance:
                continue
            if target_points and _sightline_blocked(cand_eye, target_points, boxes):
                continue
            p_cand = p.copy()
            p_cand[:3] = (cand_eye - eye) / distance
            # Polish orientation/FOV (3-DOF or 2-DOF) with fixed unblocked eye.
            for _ in range(15):
                c_pred, _ = predict(p_cand)
                c_err = (c_pred - obs)[inliers]
                c_norm = np.linalg.norm(c_err, axis=1)
                c_w = np.minimum(1, 2 / np.maximum(c_norm, .01)) ** .5
                J_full = (jacobian(p_cand, c_pred)[inliers] * c_w[:, None, None]).reshape(-1, dof)
                J_ang = J_full[:, 3:]
                rhs_ang = (-c_err * c_w[:, None]).reshape(-1)
                if not (np.isfinite(J_ang).all() and np.isfinite(rhs_ang).all()) or J_ang.shape[1] == 0:
                    break
                d_ang = np.linalg.lstsq(J_ang, rhs_ang, rcond=1e-7)[0]
                if not np.isfinite(d_ang).all() or np.linalg.norm(d_ang) < 1e-6:
                    break
                old_ang = float(np.sum(np.hypot(c_norm, 2)))
                for step in (1., .5, .25, .125):
                    trial_c = p_cand.copy()
                    trial_c[3:] += d_ang * step
                    if abs(pitch + trial_c[4]) > math.radians(85) or abs(trial_c[3]) > math.pi * 4:
                        continue
                    if use_fov and not (log_min <= trial_c[5] <= log_max):
                        continue
                    try:
                        t_pred, t_z = predict(trial_c)
                    except PipelineError:
                        continue
                    if np.min(t_z[inliers]) <= .03:
                        continue
                    if float(np.sum(np.hypot(np.linalg.norm((t_pred - obs)[inliers], axis=1), 2))) < old_ang:
                        p_cand = trial_c
                        break
                else:
                    break
            try:
                c_proj, c_depth = predict(p_cand)
            except PipelineError:
                continue
            c_errors = np.linalg.norm(c_proj - obs, axis=1)
            c_inl = indices[(c_errors <= inlier_thresh) & (c_depth > .03)]
            if len(c_inl) < max(6, math.ceil(min_inlier_ratio * n)):
                continue
            med_e = float(np.median(c_errors[c_inl]))
            p90_e = float(np.percentile(c_errors[c_inl], 90))
            if med_e > max_median_err or p90_e > max_p90_err:
                continue
            c_j = jacobian(p_cand, c_proj)[c_inl].reshape(-1, dof)
            c_sing = np.linalg.svd(c_j, compute_uv=False)
            if (not np.isfinite(c_errors).all() or not np.isfinite(c_sing).all()
                    or len(c_sing) == 0 or c_sing[0] <= 0
                    or c_sing[-1] < c_sing[0] / 2200 or np.min(c_depth[c_inl]) <= .03):
                continue
            if _passes_loo(p_cand, c_inl) is None:
                continue
            if cand_margin >= min_clearance:
                if best_cleared_score is None or med_e < best_cleared_score:
                    best_cleared_score = med_e
                    best_cleared = p_cand
            elif cand_margin > 0.0:
                if best_unblocked_score is None or med_e < best_unblocked_score:
                    best_unblocked_score = med_e
                    best_unblocked = p_cand
        chosen_p = best_cleared if best_cleared is not None else (
            p if (fitted_margin > 0.0 and not fitted_sight_blocked) else best_unblocked
        )
        if chosen_p is None:
            raise PipelineError("The photograph and 3D scene do not support an unblocked common camera pose.")
        p = chosen_p
        fitted_eye = eye + p[:3] * distance
        projected, depth = predict(p)
        inliers = indices[(np.linalg.norm(projected - obs, axis=1) <= inlier_thresh) & (depth > .03)]
    else:
        projected, depth = predict(p)
    err = np.linalg.norm(projected - obs, axis=1)
    j = jacobian(p, projected)[inliers].reshape(-1, dof)
    singular = np.linalg.svd(j, compute_uv=False)
    if (not np.isfinite(err).all() or not np.isfinite(singular).all() or len(singular) == 0
            or singular[0] <= 0 or np.median(err[inliers]) > max_median_err
            or np.percentile(err[inliers], 90) > max_p90_err
            or singular[-1] < singular[0] / 2200 or np.min(depth[inliers]) <= .03):
        raise PipelineError("The opening camera's reprojection is inaccurate or numerically ambiguous.")
    held_out_errors = _passes_loo(p, inliers)
    if held_out_errors is None:
        raise PipelineError("Opening pose does not predict independently withheld feature measurements.")
    subject = np.intersect1d(inliers, np.asarray(focus_indices, dtype=int))
    focus_depth = float(np.median(depth[subject if len(subject) else inliers]))
    fitted_eye = eye + p[:3] * distance
    direction = _axes(yaw + p[3], pitch + p[4])[2]
    fitted_fov = _fov_for(p)
    out_fov = seed["fov"] if abs(fitted_fov - fov) < 1e-4 else round(fitted_fov, 3)
    camera = dict(seed, position=fitted_eye.tolist(), target=(fitted_eye + direction * focus_depth).tolist(), fov=out_fov)
    initial, _ = predict(np.zeros(dof))
    return camera, {
        "input_points": n, "inlier_indices": inliers.tolist(), "observed_span_percent": covered.tolist(),
        "seed_median_error_pp": round(float(np.median(np.linalg.norm(initial - obs, axis=1))), 3),
        "seed_inlier_median_error_pp": round(float(np.median(np.linalg.norm((initial - obs)[inliers], axis=1))), 3),
        "fit_median_error_pp": round(float(np.median(err[inliers])), 3),
        "fit_p90_error_pp": round(float(np.percentile(err[inliers], 90)), 3),
        "fit_condition_number": round(float(singular[0] / singular[-1]), 1),
        "leave_one_out_median_pp": round(float(np.median(held_out_errors)), 3),
        "point_errors_pp": err.round(2).tolist(), "projected_percent": projected.round(2).tolist(),
        "fitted_fov_deg": round(fitted_fov, 3), "dof": dof,
    }


def solve_camera(
    seed,
    xyz,
    observations,
    *,
    aspect=ASPECT,
    focus_indices=(),
    boxes=(),
    min_clearance=DEFAULT_MIN_CLEARANCE,
    target_points=(),
):
    """Estimate position, yaw/pitch, and bounded vertical FOV with world +Y up (5-DOF fallback)."""
    xyz, obs = np.array(xyz, dtype=float), np.array(observations, dtype=float)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or obs.shape != (len(xyz), 2)
            or len(xyz) < 6 or not np.isfinite(xyz).all() or not np.isfinite(obs).all()
            or float(np.max(np.abs(xyz), initial=0.0)) > 1e100):
        raise PipelineError("Opening camera needs at least six finite 3D–2D correspondences.")
    eye = np.array(seed["position"], dtype=float)
    target = np.array(seed["target"], dtype=float)
    fov = float(seed["fov"])
    if (eye.shape != (3,) or target.shape != (3,) or not np.isfinite(eye).all()
            or not np.isfinite(target).all() or not math.isfinite(fov)):
        raise PipelineError("The authored opening camera has non-finite position, target, or field of view.")
    distance = float(np.linalg.norm(target - eye))
    if not math.isfinite(distance) or distance <= .03 or distance > 1e100 or not 0 < fov < 179:
        raise PipelineError("The authored opening camera has invalid distance or field of view.")
    if np.linalg.matrix_rank(xyz - xyz.mean(axis=0), tol=distance * .0005) < 2:
        raise PipelineError("The identified scene features are collinear; the camera is ambiguous.")
    covered = np.percentile(obs, 90, axis=0) - np.percentile(obs, 10, axis=0)
    if max(covered) < 10 or min(covered) < 4:
        raise PipelineError("Opening correspondences occupy too little of the picture to locate the camera.")

    try:
        return _solve_camera_dof(
            seed, xyz, obs, aspect=aspect, focus_indices=focus_indices, use_fov=True,
            boxes=boxes, min_clearance=min_clearance, target_points=target_points,
        )
    except (PipelineError, np.linalg.LinAlgError):
        try:
            return _solve_camera_dof(
                seed, xyz, obs, aspect=aspect, focus_indices=focus_indices, use_fov=False,
                boxes=boxes, min_clearance=min_clearance, target_points=target_points,
            )
        except (PipelineError, np.linalg.LinAlgError) as exc:
            if len(xyz) >= 10:
                return _solve_camera_dof(
                    seed, xyz, obs, aspect=aspect, focus_indices=focus_indices,
                    use_fov=True, inlier_thresh=4.5, min_inlier_ratio=0.60,
                    max_median_err=3.0, max_p90_err=5.0,
                    boxes=boxes, min_clearance=min_clearance, target_points=target_points,
                )
            raise exc


def _scouts(camera, angles=(0, 75, -75, 180)):
    eye, aim = np.array(camera["position"]), np.array(camera["target"])
    offset = eye-aim
    result = []
    for angle in angles:
        a = math.radians(angle)
        cs, sn = math.cos(a), math.sin(a)
        new = np.array([cs*offset[0]+sn*offset[2], offset[1], -sn*offset[0]+cs*offset[2]])
        result.append(dict(camera, position=(aim+new).tolist()))
    return result


def _calibrate(scene_file, folder, requests):
    folder.mkdir(exist_ok=True)
    params, result = folder/'camera-requests.json', folder/'ray-intersections.json'
    write(params, requests)
    node = resolve_node_binary()
    if not node:
        raise PipelineError("Opening camera calibration requires Node.js.")
    run = subprocess.run([node, str(WEB/'export.cjs'), str(scene_file), str(folder), str(result), "1", str(params)],
                         capture_output=True, text=True, timeout=120)
    if run.returncode:
        raise PipelineError(f"Three.js opening calibration failed: {run.stderr[-650:]}")
    return read(result)


def _match(agent, folder, photo, cameras, entities):
    attachment = folder / "views.jpg"
    columns = 3 if len(cameras) > 4 else 2
    atlas = Image.new("RGB", (640*columns, 384*math.ceil(len(cameras)/columns)), "#f2f2f2")
    draw = ImageDraw.Draw(atlas)
    for i in range(len(cameras)):
        x, y = (i % columns)*640, (i // columns)*384
        draw.text((x+10, y+4), f"VIEW {i}", fill="black")
        with Image.open(folder/f"view-{i}.png") as image:
            atlas.paste(image.resize((640,360)), (x,y+20))
    atlas.save(attachment, quality=94)
    instructions = ("Image 2 contains candidate frame-zero calibration views. Pick the view "
                    "whose visible faces and camera side best match photograph 1. ")
    pair = {"type":"array","items":{"type":"number"}}
    fields = {"name":{"type":"string"},"view_xy":pair,"photo_xy":pair,"entity_id":{"type":"string"}}
    point = {"type":"object","properties":fields,"required":list(fields),"additionalProperties":False}
    fields = {"view":{"type":"integer","enum":list(range(len(cameras)))}, "points":{"type":"array","items":point},
              "reason":{"type":"string"}}
    if isinstance(entities, dict):
        fields["near_to_far"] = {"type":"array", "items":{"type":"string"}}
        endpoints = {"type":"array", "items":pair}
        line_fields = {"name":{"type":"string"}, "entity_id":{"type":"string"},
                       "view_ends":endpoints, "photo_ends":endpoints}
        fields["lines"] = {"type":"array","items":{"type":"object","properties":line_fields,
                           "required":list(line_fields),"additionalProperties":False}}
        instructions += (
            "Identify the photographed people from their faces, clothing, age and supplied identity descriptions "
            "before choosing the camera. Return ONLY the IDs of people who are actually visible in photograph 1 "
            "in near-to-far depth order (omit any person who is off-frame or completely hidden in photograph 1). "
            "At the selected view, each visible subject's specified ID color, facing and depth must match that same "
            "individual in the photograph. Figures exchanging places across angles retain their IDs. "
            "Give many well-distributed rigid set corners, post attachments and genuinely homologous "
            "head or torso landmarks on both people. Hands, dangling fabric, carried objects and bent limbs "
            "can move independently and are poor pose anchors. Only pair the same physical point. "
            "Also measure 3 to 6 corresponding straight edges on rigid architecture or fixed props in lines. "
            "For each give two separated points along the same physical edge in each image. "
            "It can extend outside the photograph. Include both vertical and horizontal edges if available. "
            "These constrain only the direction and transverse position of each edge; keep them separate from points. ")
    schema = {"type":"object","properties":fields,"required":list(fields),"additionalProperties":False}
    prompt = (
        "Recover the opening camera of photograph 1 from a known 3D film set. " + instructions +
        "Measure 16 to 24 identical identifiable physical features in that "
        "single calibration view and the photograph. For each pair give the local coordinates of its point "
        "within THE SELECTED VIEW ALONE (ignore labels, margins and other tiles), followed by its coordinates "
        "in the full photograph. Both are [x,y] in percentages from the top-left, 0..100 on EACH axis. "
        "Do not use mosaic coordinates. Place the point on an actual triangulated object surface; sample "
        "precise recognizable interior features, outlines just inside the foreground, 3D corners, attachments, "
        "material junctions and ground contacts. Use several parts spread over multiple visible faces and "
        "depths, and include distinct background features only when genuinely shared. Avoid sky, highlights, "
        "dust, shadows, vague texture, generic matching of screen locations, and guessed correspondences. "
        "Each point must land on the actual visible surface of the named entity in the calibration view. "
        "Prioritize static architectural and fixed set or ground landmarks first (walls, doorframes, windows, "
        "benches, kiosks, curbs, planters, columns, steps), using moving people or movable props only as "
        "secondary points when static features are sparse. "
        "Name each feature unambiguously. For entity_id use one of the known scene IDs for the surface, "
        "or empty string if uncertain. Supply fewer points if verifiable matches are lacking. "
        "Identity colors locate subjects only. Visible 3D entities: "+json.dumps(entities,ensure_ascii=False))
    return agent._request("opening-camera-features", prompt, schema, [photo, attachment], "high")


def _role_context(directory, world, shot, *, appearance=None):
    from .appearance_db import load_run_appearance, resolve_identity_color, resolve_prompt_name
    active = set(shot.get("identity_ids", ())) | {t["entity_id"] for t in shot["tracks"]}
    people = [e for e in world["entities"] if e["id"] in active and e.get("kind") == "person"]
    if len(people) < 2:
        return None
    run_root = Path(directory).parent.parent
    plan_file = run_root / "plan.json"
    script = read(plan_file) if plan_file.is_file() else {}
    identities = {x["id"]: x for x in script.get("identities", ())}
    app = appearance
    if app is None:
        if (run_root / "appearance.json").is_file() or plan_file.is_file():
            app = load_run_appearance(run_root, world=world, plan=script)
    return {
        "people": [
            {
                "id": e["id"],
                "color": resolve_identity_color(e, app),
                "name": resolve_prompt_name(e, app) or e.get("label", e["id"]),
                "appearance": (
                    (app.get("identities", {}).get(e["id"], {}).get("appearance") if isinstance(app, dict) else None)
                    or identities.get(e["id"], {}).get("appearance", "")
                ),
            }
            for e in people
        ],
        "shot": shot.get("description", ""),
    }


def _role_scouts(initial):
    cameras = _scouts(initial, (0, 45, 90, 135, 160, 180, 205, 225, 270, 315))
    for index in (0, 4, 5, 6):
        c = cameras[index]
        aim = np.asarray(c["target"])
        eye = (np.asarray(c["position"]) - aim) * .72 + aim
        cameras.append(dict(c, position=eye.tolist()))
    return cameras


def _save_overlay(photo, folder, report):
    # The same world-space matches can be inspected directly on the immutable opening photo.
    # Dots show Codex's observations and crosses show the fitted Three.js projection.
    with Image.open(photo) as source:
        overlay = source.convert("RGB")
        overlay.thumbnail((960, 540), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(overlay)
        for i in report["inlier_indices"]:
            observed, prediction = [np.array(pair)*overlay.size/100 for pair in
                                    (report["matches"][i]["photo_xy"], report["projected_percent"][i])]
            x, y = observed
            px, py = prediction
            draw.line([tuple(observed), tuple(prediction)], fill="#ffffff")
            draw.ellipse((x-3,y-3,x+3,y+3), outline="#fff000",width=2)
            draw.line([(px-4,py),(px+4,py)],fill="#00ffbb",width=2)
            draw.line([(px,py-4),(px,py+4)],fill="#00ffbb",width=2)
            draw.text((x+4,y+3),str(i),fill="#ffffff",stroke_width=1,stroke_fill="#111111")
        overlay.save(folder/"reprojection.jpg",quality=92)


def _ray_matches(agent, scene_file, cameras, photo, entities, folder):
    folder.mkdir(exist_ok=True, parents=True)
    cache = folder / "matches.json"
    if cache.exists():
        prior = read(cache)
        return prior["selected"], prior["matches"]
    specimens = folder / "views"
    observation_file = folder / "observations.json"
    if not observation_file.exists():
        _calibrate(scene_file, specimens, [{"camera": camera, "still": True} for camera in cameras])
        observations = _match(agent, specimens, photo, cameras, entities)
        write(observation_file, observations)
    observations = read(observation_file)
    selected = observations["view"]
    points, names = [], set()
    for pair in observations["points"]:
        name = pair["name"].strip()
        if not name or name in names:
            continue
        if not all(len(pair[k]) == 2 and all(type(x) in (float,int) and math.isfinite(x) and 0 <= x <= 100
                                            for x in pair[k]) for k in ("view_xy","photo_xy")):
            continue
        if any(math.dist(pair["view_xy"], p["view_xy"]) < 1 or math.dist(pair["photo_xy"], p["photo_xy"]) < 1 for p in points):
            continue
        names.add(name)
        points.append(pair)
    if not points:
        write(cache, {"selected": selected, "matches": []})
        return selected, []
    rays = [{"xy":p["view_xy"],"entity":p["entity_id"]} for p in points]
    lines = []
    for line in observations.get("lines", ()):
        ends = [np.asarray(line[k], dtype=float) for k in ("view_ends", "photo_ends")]
        if not all(x.shape == (2, 2) and np.isfinite(x).all() and np.min(x)>=0 and
                   np.max(x)<=100 and np.linalg.norm(x[1]-x[0])>=7 for x in ends):
            continue
        lines.append(line)
        rays.extend({"xy": xy, "entity": line["entity_id"]} for xy in line["view_ends"])
    query = [{"camera": cameras[selected],"points":rays}]
    samples = _calibrate(scene_file, folder/'rays', query)[0]
    matches = [{**p,**hit} for p,hit in zip(points,samples) if hit]
    measured_lines = []
    for i, line in enumerate(lines):
        a, b = samples[len(points)+2*i:len(points)+2*i+2]
        if a and b and a["entity"] == b["entity"] == line["entity_id"]:
            measured_lines.append({**line, "world_ends": [a["world"],b["world"]]})
    if isinstance(entities, dict):
        order = observations.get("near_to_far", [])
        people = {person["id"] for person in entities["people"]}
        if len(set(order)) != len(order) or set(order) - people:
            raise PipelineError("The opening photograph does not identify the participants' viewing order.")
        cam = cameras[selected]
        forward = _axes(*_angles(cam))[2]
        depths = []
        for eid in order:
            anchors = [m["world"] for m in matches if m["entity"] == eid]
            if not anchors:
                continue
            depths.append(float(np.median((np.asarray(anchors)-cam["position"]) @ forward)))
        if len(depths) >= 2 and any(left > right+.12 for left,right in zip(depths, depths[1:])):
            raise PipelineError("Camera landmarks contradict the identified foreground and background subjects.")
    write(cache, {"selected": selected, "matches": matches, "lines": measured_lines})
    return selected, matches


def _verification_points(matches):
    """Reserve spatially distributed second-observation landmarks before solving a refinement."""
    count = min(6, len(matches) - 6, max(4, len(matches) // 3))
    if count < 4:
        return []
    xy = np.asarray([m["photo_xy"] for m in matches])
    center = np.mean(xy, axis=0)
    chosen = [int(np.argmin(np.linalg.norm(xy - center, axis=1)))]
    while len(chosen) < count:
        distances = np.linalg.norm(xy[:, None, :] - xy[chosen][None, :, :], axis=2)
        chosen.append(int(np.argmax(distances.min(axis=1))))
    if min(np.ptp(xy[chosen], axis=0)) < 4:
        return []
    return [matches[i] for i in chosen]


def _training_points(matches, reserved):
    def overlaps(a, b):
        return a["name"].strip().casefold() == b["name"].strip().casefold() or math.dist(
            a["photo_xy"], b["photo_xy"]) < 2.5
    return [m for m in matches if not any(overlaps(m, anchor) for anchor in reserved)]


def _score(camera, anchors):
    world = np.asarray([a["world"] for a in anchors])
    xy, depth = _screen(world, np.asarray(camera["position"]), *_angles(camera), camera["fov"], ASPECT)
    errors = np.linalg.norm(xy - [a["photo_xy"] for a in anchors], axis=1)
    errors[depth <= .03] = 150
    median, p80 = np.percentile(errors, [50, 80])
    return {"median_pp": round(float(median), 3), "p80_pp": round(float(p80), 3),
            "score_pp": round(float(.6*median + .4*p80), 3), "errors_pp": errors.round(3).tolist()}


def _verify_roles(camera, matches, observations, lines):
    """Check each visible participant independently and report rigid edge alignment."""
    eye = np.asarray(camera["position"])
    orientation = _angles(camera)
    raw_order = observations.get("near_to_far", [])
    order = [eid for eid in raw_order if any(m["entity"] == eid for m in matches)]
    validation = {}
    for eid in order:
        anchors = [m for m in matches if m["entity"] == eid]
        xy, depths = _screen(np.array([m["world"] for m in anchors]), eye, *orientation, camera["fov"], ASPECT)
        error = np.linalg.norm(xy - [m["photo_xy"] for m in anchors], axis=1)
        if not np.any((depths > .03) & (error <= 4)):
            raise PipelineError(f"The selected camera has no verified photographic anchor on {eid}.")
        validation[eid] = {"median_depth_m": float(np.median(depths)), "best_error_pp": round(float(min(error)), 2)}
    if len(order) >= 2 and any(validation[a]["median_depth_m"] > validation[b]["median_depth_m"]+.12 for a,b in zip(order,order[1:])):
        raise PipelineError("Selected camera inverts the photographed depth order.")
    edge_errors = {}
    for line in lines:
        p, q = np.asarray(line["photo_ends"])
        normal = np.array([q[1]-p[1],p[0]-q[0]]) / np.linalg.norm(q-p)
        xy, depths = _screen(np.array(line["world_ends"]), eye, *orientation, camera["fov"], ASPECT)
        if np.all(depths > .03):
            edge_errors[line["name"]] = round(float(np.mean(np.abs((xy - p) @ normal))), 2)
    return {"near_to_far": order, "people": validation, "rigid_edge_errors_pp": edge_errors}


def _fit_round(seed, matches, track_ids, *, boxes=(), min_clearance=DEFAULT_MIN_CLEARANCE, target_points=()):
    focus = max(sorted(track_ids), key=lambda entity: sum(m["entity"] == entity for m in matches), default=None)
    focus_indices = [i for i, m in enumerate(matches) if m["entity"] == focus]
    camera, stats = solve_camera(
        seed, [m["world"] for m in matches], [m["photo_xy"] for m in matches],
        focus_indices=focus_indices, boxes=boxes, min_clearance=min_clearance, target_points=target_points,
    )
    if len(focus_indices) >= 3:
        camera["focus_entity_id"] = focus
    else:
        camera.pop("focus_entity_id", None)
    return {"camera": camera, "matches": matches, **stats}


def _verified_authored_pose(camera, evidence):
    # The planner may already have the right camera. It must satisfy the same
    # reconstructed geometry as a solved pose before its validation score counts.
    matches = evidence["matches"]
    xyz = np.asarray([m["world"] for m in matches])
    xy = np.asarray([m["photo_xy"] for m in matches])
    projection, depth = _screen(xyz, np.asarray(camera["position"]), *_angles(camera), camera["fov"], ASPECT)
    errors = np.linalg.norm(projection - xy, axis=1)
    inliers = np.flatnonzero((errors <= 4) & (depth > .03))
    if len(inliers) < max(6, math.ceil(.65 * len(matches))) or np.median(errors[inliers]) > 2.6:
        return None
    median = round(float(np.median(errors[inliers])), 3)
    return {"camera": camera, "matches": matches, "inlier_indices": inliers.tolist(), "input_points": len(xy),
            "fit_median_error_pp": median, "fit_p90_error_pp": round(float(np.percentile(errors[inliers], 90)), 3),
            "seed_inlier_median_error_pp": median, "seed_median_error_pp": round(float(np.median(errors)), 3),
            "point_errors_pp": errors.round(2).tolist(), "projected_percent": projection.round(2).tolist(),
            "pose_source": "authored camera verified against the photograph"}


def _approximate_6dof_fit(seed, matches, track_ids, *, boxes=(), min_clearance=DEFAULT_MIN_CLEARANCE, target_points=()):
    """Best-inlier bounded 6-DOF fallback requiring >= 5 static/mixed landmarks within 6%."""
    static = [m for m in matches if m.get("entity") not in track_ids]
    pools = [static, matches] if len(static) >= 6 and len(static) < len(matches) else [static if len(static) >= 6 else matches]
    for pool in pools:
        if len(pool) < 6:
            continue
        xyz = np.array([m["world"] for m in pool], dtype=float)
        obs = np.array([m["photo_xy"] for m in pool], dtype=float)
        if not (np.isfinite(xyz).all() and np.isfinite(obs).all()):
            continue
        covered = np.percentile(obs, 90, axis=0) - np.percentile(obs, 10, axis=0)
        if max(covered) < 10 or min(covered) < 4:
            continue
        try:
            cam, stats = _solve_camera_dof(
                seed, xyz, obs, use_fov=True,
                inlier_thresh=6.0, min_inlier_ratio=min(0.55, 5.0 / len(pool)),
                max_median_err=4.5, max_p90_err=7.5,
                boxes=boxes, min_clearance=min_clearance, target_points=target_points,
            )
        except (PipelineError, np.linalg.LinAlgError):
            continue
        if len(stats.get("inlier_indices", [])) < 5:
            continue
        return {
            "camera": cam,
            "matches": pool,
            **stats,
            "pose_source": "approximate_6dof_fit",
            "selected_round": 1,
            "stop_reason": "approximate_6dof_fit",
            "rounds": [{"round": 1, "method": "approximate_6dof_fit", "candidate_camera": cam,
                        "accepted": True, "selected_for_export": True}],
        }
    return None


def _refine_local(
    initial,
    scout,
    matches,
    track_ids,
    bounds,
    vertices,
    *,
    _allow_static_subset=True,
    boxes=(),
    min_clearance=DEFAULT_MIN_CLEARANCE,
    target_points=(),
):
    """Use one semantic observation, then compare local 3D camera proposals on fixed evidence."""
    from .camera_local_refine import propose, silhouette_error
    if _allow_static_subset and track_ids:
        static_matches = [m for m in matches if m.get("entity") not in track_ids]
        if len(static_matches) >= 8:
            static_obs = np.array([m["photo_xy"] for m in static_matches], dtype=float)
            covered = np.percentile(static_obs, 90, axis=0) - np.percentile(static_obs, 10, axis=0)
            if max(covered) >= 10 and min(covered) >= 4:
                try:
                    return _refine_local(
                        initial, scout, static_matches, track_ids, bounds, vertices,
                        _allow_static_subset=False, boxes=boxes, min_clearance=min_clearance,
                        target_points=target_points,
                    )
                except (PipelineError, np.linalg.LinAlgError):
                    pass
    holdout = _verification_points(matches)
    training = _training_points(matches, holdout)
    if len(training) < 6:
        holdout, training = [], matches
    def _call_fit_round():
        if boxes:
            return _fit_round(
                scout, training, track_ids, boxes=boxes, min_clearance=min_clearance, target_points=target_points
            )
        return _fit_round(scout, training, track_ids)

    try:
        first = _call_fit_round()
    except (PipelineError, np.linalg.LinAlgError):
        if not holdout:
            raise
        # Sparse or noisy observations sometimes need every valid landmark to
        # establish a pose. solve_camera verifies this case with leave-one-out.
        holdout, training = [], matches
        first = _call_fit_round()

    def evaluate(camera):
        metrics = _score(camera, holdout) if holdout else None
        outline = silhouette_error(camera, bounds, vertices)
        if metrics is None:
            return {"silhouette_mae_pp": outline, "score_pp": outline}
        metrics["landmark_score_pp"] = metrics["score_pp"]
        metrics["silhouette_mae_pp"] = outline
        if outline is not None:
            metrics["score_pp"] = round(.65 * metrics["landmark_score_pp"] + .35 * outline, 3)
        return metrics

    def improves(old, new):
        if new["score_pp"] is None or old["score_pp"] is None:
            return False
        if new["score_pp"] + .08 > old["score_pp"]:
            return False
        if holdout and (new["median_pp"] > old["median_pp"] + .45 or new["p80_pp"] > old["p80_pp"] + .65):
            return False
        if bounds and (new["silhouette_mae_pp"] is None or old["silhouette_mae_pp"] is None):
            return False
        return not bounds or new["silhouette_mae_pp"] <= old["silhouette_mae_pp"] + .3

    camera = first["camera"]
    baseline, best_score = evaluate(initial), evaluate(camera)
    selected = 1
    rounds = [{"round": 1, "method": "landmark_pose", "training_points": len(training),
               "accepted": True, "candidate_camera": camera, "candidate": best_score}]
    if (
        holdout
        and (
            not boxes
            or (
                camera_clearance_margin(initial["position"], boxes) > 0.0
                and not _sightline_blocked(initial["position"], target_points, boxes)
                and (
                    camera_clearance_margin(camera["position"], boxes) < min_clearance
                    or _sightline_blocked(camera["position"], target_points, boxes)
                    or camera_clearance_margin(initial["position"], boxes) >= min_clearance
                )
            )
        )
        and _verified_authored_pose(initial, first) is not None
        and improves(best_score, baseline)
    ):
        camera, best_score, selected = initial, baseline, 0
        rounds[0]["accepted"] = False
    reason = "round_limit"
    for number in range(2, MAX_ROUNDS + 1):
        if best_score["score_pp"] is None:
            reason = "no_independent_refinement_signal"
            break
        candidate = propose(camera, training, bounds, vertices, number - 1)
        if boxes:
            cand_margin = camera_clearance_margin(candidate["position"], boxes)
            inc_margin = camera_clearance_margin(camera["position"], boxes)
            cand_sight_blocked = _sightline_blocked(candidate["position"], target_points, boxes)
            if cand_margin <= 0.0 or cand_sight_blocked or (
                cand_margin < min_clearance and (inc_margin >= min_clearance or cand_margin < inc_margin)
            ):
                resolved = None
                c0_pos = np.asarray(camera["position"], dtype=float)
                c0_tgt = np.asarray(camera["target"], dtype=float)
                c1_pos = np.asarray(candidate["position"], dtype=float)
                c1_tgt = np.asarray(candidate["target"], dtype=float)
                for alpha in (0.5, 0.25):
                    mid_pos = (1.0 - alpha) * c0_pos + alpha * c1_pos
                    mid_margin = camera_clearance_margin(mid_pos, boxes)
                    if mid_margin > 0.0 and not _sightline_blocked(mid_pos, target_points, boxes) and (
                        mid_margin >= min_clearance
                        or (inc_margin < min_clearance and mid_margin >= inc_margin)
                    ):
                        mid_tgt = (1.0 - alpha) * c0_tgt + alpha * c1_tgt
                        resolved = {**candidate, "position": mid_pos.tolist(), "target": mid_tgt.tolist()}
                        break
                if resolved is not None:
                    candidate = resolved
                else:
                    score = evaluate(candidate)
                    rounds.append({
                        "round": number, "method": "local_reprojection", "incumbent_round": selected,
                        "incumbent": best_score, "candidate": score, "candidate_camera": candidate,
                        "accepted": False, "blocked_by_architecture": True, "training_points": len(training),
                    })
                    continue
        score = evaluate(candidate)
        accepted = improves(best_score, score)
        rounds.append({"round": number, "method": "local_reprojection", "incumbent_round": selected,
                       "incumbent": best_score, "candidate": score, "candidate_camera": candidate,
                       "accepted": accepted, "training_points": len(training)})
        if accepted:
            camera, best_score, selected = candidate, score, number
        if holdout and best_score["median_pp"] <= 1 and best_score["p80_pp"] <= 1.8 and (
                not bounds or (best_score["silhouette_mae_pp"] is not None and best_score["silhouette_mae_pp"] <= 1)):
            reason = "verification_target_met"
            break
    for row in rounds:
        row["selected_for_export"] = row["round"] == selected
    world = np.asarray([m["world"] for m in training])
    measured = np.asarray([m["photo_xy"] for m in training])
    projection, depth = _screen(world, np.array(camera["position"]), *_angles(camera), camera["fov"], ASPECT)
    error = np.linalg.norm(projection - measured, axis=1)
    inliers = np.flatnonzero((error <= 4) & (depth > .03))
    # A proposal can improve a subset of the silhouette while losing the known geometry.
    if len(inliers) < max(6, math.ceil(.65 * len(training))):
        return _retained_first(first, rounds, holdout, baseline, reason="local_pose_lost_support")
    return {**first, "camera": camera, "inlier_indices": inliers.tolist(),
            "projected_percent": projection.round(2).tolist(), "point_errors_pp": error.round(2).tolist(),
            "fit_median_error_pp": round(float(np.median(error[inliers])), 3),
            "fit_p90_error_pp": round(float(np.percentile(error[inliers], 90)), 3),
            "initial_solver_leave_one_out_median_pp": first["leave_one_out_median_pp"],
            "rounds": rounds, "selected_round": selected, "stop_reason": reason,
            "verification_points": holdout, "authored_camera_verification": baseline,
            "selected_camera_verification": best_score}


def _retained_first(first, rounds, holdout, baseline, reason):
    for row in rounds:
        row["selected_for_export"] = row["round"] == 1
    return {**first, "selected_round": 1, "rounds": rounds, "stop_reason": reason,
            "verification_points": holdout, "authored_camera_verification": baseline,
            "selected_camera_verification": rounds[0]["candidate"]}


def fit_opening_camera(agent, world, plan, photo, directory, *, appearance=None):
    """Associate landmarks once, then refine the camera locally against the immutable photo."""
    from .appearance_db import load_run_appearance, resolve_identity_color
    photo, directory = Path(photo), Path(directory)
    app = appearance
    if app is None:
        run_root = directory.parent.parent
        if (run_root / "appearance.json").is_file():
            app = load_run_appearance(run_root, world=world)
        elif isinstance(plan, dict) and plan.get("identities"):
            app = plan["identities"]
    simulation = build_simulation(world, plan, appearance=app)
    first = simulation["shots"][0]
    boxes = _scene_blocking_boxes(simulation.get("world", world), first)
    target_points = _shot_sightline_targets(simulation.get("world", world), first, first["camera"][0])
    roles = _role_context(directory, world, first, appearance=app)
    photo_bytes = photo.read_bytes()
    def fingerprint(version):
        inputs = [version, simulation]
        if roles:
            inputs.extend(["identity-order-1", roles])
        key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode())
        key.update(photo_bytes)
        return key.hexdigest()

    input_hash = fingerprint(VERSION)
    folder = directory / "opening-camera" / input_hash[:24]
    folder.mkdir(exist_ok=True, parents=True)
    report_file = folder / "fit.json"
    if report_file.exists():
        report = read(report_file)
        if not boxes or (
            not _blocked(report["camera"]["position"], report["camera"]["position"], boxes)
            and not _sightline_blocked(report["camera"]["position"], target_points, boxes)
        ):
            if not (folder / "reprojection.jpg").exists():
                _save_overlay(photo, folder, report)
            return report["camera"], report
    scene_file = folder / "scene.json"
    write(scene_file, simulation)
    track_ids = {t["entity_id"] for t in first["tracks"]}
    entities = [[e["id"], e.get("label", ""), resolve_identity_color(e, app) or ""] for e in world["entities"]
                if e["id"] in track_ids or e["scene_id"] in first["visible_scene_ids"]]

    # The photo and the four scout views have the same meaning across optimizer versions.
    evidence = directory / "opening-camera" / fingerprint(OBSERVATION_VERSION)[:24] / "round-01"
    cached = any((evidence / name).is_file() for name in ("observations.json", "matches.json"))
    initial = first["camera"][0]
    scouts = _role_scouts(initial) if roles else _scouts(initial)
    if roles:
        entities = {**roles, "visible_geometry": entities}
        # Corrected cut photos have a known seed pose. Matching still has to prove what
        # the image actually shows, including an independent homologous view/point check.
        if (photo.parent / "choice.json").is_file():
            entities["candidate_view_context"] = (
                "VIEW 0 exactly reproduces the white model supplied to generate the photograph. "
                "Inspect this candidate first. Independently verify both individuals, foreground/back, "
                "visible props, and fixed edges. Pick another view if the photo actually changed viewpoint.")

    if roles and not cached:
        from .opening_recovery import relocate_observation
        cached = bool(relocate_observation(directory, photo, simulation, evidence, appearance=app))
    selected_view, matches = _ray_matches(agent, scene_file, scouts, photo, entities, evidence)
    from .camera_silhouette import photo_bounds
    bounds = photo_bounds(photo, matches, track_ids.union(first.get("identity_ids", [])), folder / "silhouettes")
    vertices = {}
    if bounds:
        vertices = _calibrate(scene_file, folder / "geometry-bounds", [{
            "camera": initial, "bounds_entities": list(bounds)}])[0]
        bounds = {entity: box for entity, box in bounds.items() if vertices.get(entity)}
    refined_best = None
    try:
        best = _refine_local(
            initial, scouts[selected_view], matches, track_ids, bounds, vertices,
            boxes=boxes, target_points=target_points,
        )
        refined_best = best
        if roles:
            best["identity_validation"] = _verify_roles(best["camera"], matches,
                read(evidence/"observations.json"), read(evidence/"matches.json").get("lines", ()))
    except (PipelineError, np.linalg.LinAlgError) as error:
        write(folder / "unresolved.json", {"error": str(error), "observation_path": str(evidence)})
        if not roles:
            approx = _approximate_6dof_fit(
                scouts[selected_view], matches, track_ids, boxes=boxes, target_points=target_points
            )
            if approx is None:
                raise
            best = approx
        else:
            from .opening_recovery import choose_recovery_camera
            source_meta = read(directory / "opening-source.json") if (directory / "opening-source.json").is_file() else {}
            is_opening = source_meta.get("entry_transition") == "opening"
            obs_file = evidence / "observations.json"
            obs_order = read(obs_file).get("near_to_far", ()) if obs_file.is_file() else ()
            anchored_people = [eid for eid in obs_order if any(m["entity"] == eid for m in matches)]
            fallback_best = refined_best or _approximate_6dof_fit(
                scouts[selected_view], matches, track_ids, boxes=boxes, target_points=target_points
            )
            if (is_opening or len(anchored_people) < 2) and refined_best is not None and len(anchored_people) < 2:
                best = refined_best
                best["identity_validation"] = {
                    "skipped_reason": str(error),
                    "anchored_people": anchored_people,
                }
            else:
                try:
                    selection = choose_recovery_camera(world, plan, directory, photo, appearance=app)
                except PipelineError:
                    if fallback_best is None:
                        raise error
                    best = fallback_best
                else:
                    if not selection["approximate_photo_fit"]:
                        if is_opening and fallback_best is not None:
                            best = fallback_best
                            best["identity_validation"] = {
                                "skipped_reason": str(error),
                                "anchored_people": anchored_people,
                            }
                        else:
                            raise OpeningPhotoMismatch(selection) from error
                    else:
                        camera = selection["camera"]
                        xy, depth = _screen(np.asarray([m["world"] for m in matches]), np.asarray(camera["position"]),
                                            *_angles(camera), camera["fov"], ASPECT)
                        err = np.linalg.norm(xy - [m["photo_xy"] for m in matches], axis=1)
                        best = {"camera": camera, "matches": matches, "pose_source": "approximate photographed layout",
                                "selected_round": 1, "stop_reason": "independent layout, role and rigid edge verification",
                                "identity_validation": selection, "point_errors_pp": err.round(3).tolist(),
                                "fit_median_error_pp": round(float(np.median(err)),3),
                                "fit_p90_error_pp": round(float(np.percentile(err,90)),3),
                                "projected_percent": xy.round(3).tolist(),
                                "inlier_indices": np.flatnonzero((err<=4)&(depth>.03)).tolist(),
                                "rounds": [{"round": 1, "method": "rendered_role_silhouettes_and_rigid_edges",
                                            "candidate_camera": camera, "accepted": True, "selected_for_export": True}]}
    if boxes and (
        camera_clearance_margin(best["camera"]["position"], boxes) < DEFAULT_MIN_CLEARANCE
        or _sightline_blocked(best["camera"]["position"], target_points, boxes)
    ):
        cur_margin = camera_clearance_margin(best["camera"]["position"], boxes)
        cur_sight_blocked = _sightline_blocked(best["camera"]["position"], target_points, boxes)
        pushed = False
        for cand_eye in _push_out_of_boxes(
            best["camera"]["position"], boxes, min_clearance=DEFAULT_MIN_CLEARANCE, target_points=target_points
        ):
            cand_margin = camera_clearance_margin(cand_eye, boxes)
            if cur_margin > 0.0 and not cur_sight_blocked and cand_margin < DEFAULT_MIN_CLEARANCE:
                continue
            if _sightline_blocked(cand_eye, target_points, boxes):
                continue
            cand_cam = {**best["camera"], "position": cand_eye.tolist()}
            verified = _verified_authored_pose(cand_cam, {"matches": matches})
            if verified is not None:
                best = {**best, **verified, "pose_source": "pushed_out_unblocked_pose"}
                pushed = True
                break
        if not pushed and (cur_margin <= 0.0 or cur_sight_blocked):
            if (
                not _blocked(initial["position"], initial["position"], boxes)
                and not _sightline_blocked(initial["position"], target_points, boxes)
            ):
                verified = _verified_authored_pose(initial, {"matches": matches})
                if verified is not None:
                    best = {**best, **verified}
                    pushed = True
            if not pushed:
                raise PipelineError("The photograph and 3D scene do not support an unblocked common camera pose.")
    report = {"version": VERSION, "fingerprint": input_hash, "opening_image": str(photo),
              "lens": "authored vertical field of view, world +Y, camera roll zero",
              "observation_path": str(evidence), "observation_cached": cached,
              "semantic_observation_batches": 1, "refinement_model_calls": 0,
              "photo_bounds": bounds, "source_view": selected_view,
              **best, "report_path": str(report_file)}
    # The scout mosaic is a matching aid; keep the actual full-canvas image for
    # each proposed pose so bbox, silhouette and viewpoint can be assessed separately.
    candidates = [row for row in report["rounds"] if "candidate_camera" in row]
    stills = folder / "candidates"
    requests = [{"camera": row["candidate_camera"], "still": True} for row in candidates]
    _calibrate(scene_file, stills, requests)
    for index, row in enumerate(candidates):
        row["candidate_frame"] = str(stills / f"view-{index}.png")
    for row in report["rounds"]:
        write(folder / f"round-{row['round']:02}" / "selection.json", row)
    _save_overlay(photo, folder, report)
    write(report_file, report)
    return report["camera"], report
