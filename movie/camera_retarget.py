"""Move the first authored shot to a measured Three.js camera; world Y stays up."""

from copy import deepcopy
import math

from .block_agent import _sample
from .geometry import _passage_components
from .pipeline import InvalidModelData
from .rebuild_delta import _blocked, _blocking_boxes


def _angles(eye, target):
    x, y, z = [b - a for a, b in zip(eye, target)]
    if math.hypot(x, y, z) < 1e-6:
        raise InvalidModelData("A camera cannot look at its own position.")
    return math.atan2(x, z), math.atan2(y, math.hypot(x, z))


def _tracking_displacements(shot, camera):
    """Factor out world translation only when the authored shot follows a moving focus."""
    zero = [[0., 0., 0.] for _ in camera]
    if max(math.dist(k["position"], camera[0]["position"]) for k in camera) < 1e-6:
        return zero
    aims = [[b - a for a, b in zip(camera[0]["target"], k["target"])] for k in camera]
    travel = sum(math.dist(v, [0, 0, 0]) ** 2 for v in aims)
    if travel < 1e-8:
        return zero
    best, best_error = zero, travel * .25
    for track in shot.get("tracks", []):
        keys = track["keys"]
        origin = _sample(keys, camera[0]["frame"])[0]
        motion = [[b - a for a, b in zip(origin, _sample(keys, k["frame"])[0])] for k in camera]
        error = sum(math.dist(v, w) ** 2 for v, w in zip(aims, motion))
        if error < best_error:
            best, best_error = motion, error
    return best


def _validate_path(camera, staging, scene_id):
    if not staging:
        return
    connected = _passage_components([s["id"] for s in staging["scenes"]], staging.get("connections", []))
    visible = connected[scene_id]
    boxes = _blocking_boxes(
        (e for e in staging["entities"] if e["scene_id"] in visible),
        include_structural_props=True,
    )
    previous = camera[0]["position"]
    for key in camera:
        eye = key["position"]
        if _blocked(eye, eye, boxes) or _blocked(previous, eye, boxes):
            raise InvalidModelData(f"The photo-conditioned camera intersects modeled architecture at frame {key['frame']}.")
        previous = eye


def retarget_first_shot(plan, fitted_camera, *, staging=None):
    """Return a copied plan starting at the fitted camera, preserving every explicit cut.

    Keep the moving focus in the world coordinate system. Rotate and scale the camera
    rail in the horizontal plane about its subject; retain vertical travel and zoom
    ratios. The fitted optical axis can be off-center relative to the actual subject.
    """
    fitted = {k: fitted_camera[k] for k in ("position", "target", "fov")}
    for key in ("position", "target"):
        if len(fitted[key]) != 3 or not all(math.isfinite(n) for n in fitted[key]):
            raise InvalidModelData("The fitted camera needs finite world-space eye and target coordinates.")
    if not 0 < fitted["fov"] < 180:
        raise InvalidModelData("The fitted camera needs a valid vertical field of view.")
    fitted_yaw, fitted_pitch = _angles(fitted["position"], fitted["target"])
    result = deepcopy(plan)
    shot = result["shots"][0]
    camera = shot["camera"]
    old = camera[0]
    if all(old[k] == v for k, v in fitted.items()):
        _validate_path(camera, staging, shot["scene_id"])
        return result
    old_eye, focus = old["position"], old["target"]
    old_yaw, old_pitch = _angles(old_eye, focus)
    eye = fitted["position"]
    old_x, old_z = old_eye[0] - focus[0], old_eye[2] - focus[2]
    new_x, new_z = eye[0] - focus[0], eye[2] - focus[2]
    radius, new_radius = math.hypot(old_x, old_z), math.hypot(new_x, new_z)
    if min(radius, new_radius) > 1e-5:
        angle = math.atan2(new_x, new_z) - math.atan2(old_x, old_z)
        scale = new_radius / radius
    else:
        # A top-down camera's ground-plane bearing is undetermined.
        angle = fitted_yaw - old_yaw
        scale = math.dist(eye, fitted["target"]) / math.dist(old_eye, focus)
    c, s = math.cos(angle), math.sin(angle)
    zoom = math.tan(math.radians(fitted["fov"] / 2)) / math.tan(math.radians(old["fov"] / 2))
    shift = _tracking_displacements(shot, camera)
    tripod = all(math.dist(k["position"], old_eye) < 1e-6 for k in camera)
    original_distance = math.dist(old_eye, focus) if tripod else math.dist(eye, focus)
    if original_distance < 1e-6:
        raise InvalidModelData("The fitted camera sits at the planned focus; the move cannot be transferred.")
    ref_yaw, ref_pitch = (old_yaw, old_pitch) if tripod else _angles(eye, focus)
    aim_scale = math.dist(eye, fitted["target"]) / original_distance
    transformed = []
    for k, travel in zip(camera, shift):
        dx, dy, dz = [b - a - t for a, b, t in zip(old_eye, k["position"], travel)]
        pos = [eye[0] + travel[0] + scale * (c * dx + s * dz),
               eye[1] + travel[1] + scale * dy,
               eye[2] + travel[2] + scale * (-s * dx + c * dz)]
        # On a tripod transfer the author's pan/tilt angles. For a traveling
        # camera continue to look at the actual moving subject or world landmark.
        base_eye = k["position"] if tripod else pos
        yaw, pitch = _angles(base_eye, k["target"])
        yaw += fitted_yaw - ref_yaw
        pitch += fitted_pitch - ref_pitch
        if abs(pitch) > math.pi / 2 + 1e-8:
            raise InvalidModelData("The transferred tilt would flip the camera across the vertical axis.")
        depth = math.dist(base_eye, k["target"]) * aim_scale
        horizontal = depth * math.cos(pitch)
        target = [pos[0] + horizontal * math.sin(yaw), pos[1] + depth * math.sin(pitch),
                  pos[2] + horizontal * math.cos(yaw)]
        fov = math.degrees(2 * math.atan(zoom * math.tan(math.radians(k["fov"] / 2))))
        transformed.append({**k, "position": pos, "target": target, "fov": fov})
    transformed[0].update(deepcopy(fitted))
    _validate_path(transformed, staging, shot["scene_id"])
    shot["camera"] = transformed
    return result
