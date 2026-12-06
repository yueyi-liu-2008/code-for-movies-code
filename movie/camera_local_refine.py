"""Local pose refinement from matched landmarks and visible foreground extents."""

import math

import numpy as np

from .opening_camera import ASPECT, _angles, _axes, _screen


def _bbox_inputs(bounds, vertices):
    objects = []
    for entity, target in bounds.items():
        points = np.asarray(vertices.get(entity, ()), dtype=float)
        box = np.asarray(target, dtype=float)
        if (points.ndim == 2 and points.shape[1] == 3 and len(points) >= 4
                and box.shape == (4,) and np.isfinite(points).all() and np.isfinite(box).all()
                and (box[:2] < box[2:]).all() and np.min(box) >= 0 and np.max(box) <= 100):
            objects.append((points, box))
    return objects


def _box_residuals(objects, eye, yaw, pitch, fov):
    residuals = []
    for points, measured in objects:
        xy, depth = _screen(points, eye, yaw, pitch, fov, ASPECT)
        if np.min(depth) <= .03:
            return None
        # Match visible in-frame extents in the same units as the photo segmentation.
        projected = np.clip(np.r_[np.min(xy, axis=0), np.max(xy, axis=0)], 0., 100.)
        residuals.extend(projected - measured)
    return np.asarray(residuals)


def silhouette_error(camera, bounds, vertices):
    """Mean absolute error of four visible bounding edges (percentage points), or None."""
    objects = _bbox_inputs(bounds, vertices)
    if not objects:
        return None
    diff = _box_residuals(objects, np.asarray(camera["position"]), *_angles(camera), camera["fov"])
    return None if diff is None else float(np.mean(np.abs(diff)))


def propose(camera, training, bounds, vertices, step):
    """Refine an existing pose within a small translation/rotation trust region.

    Training rows contain world and photo_xy coordinates. Held-out verification
    features are deliberately not inputs. Every matrix operation runs locally.
    """
    if len(training) < 6:
        return camera
    world = np.asarray([row["world"] for row in training], dtype=float)
    measured = np.asarray([row["photo_xy"] for row in training], dtype=float)
    eye = np.asarray(camera["position"], dtype=float)
    target = np.asarray(camera["target"], dtype=float)
    yaw, pitch = _angles(camera)
    radius = float(np.linalg.norm(target - eye))
    fov = camera["fov"]
    if radius <= .03 or not np.isfinite(world).all() or not np.isfinite(measured).all():
        return camera
    objects = _bbox_inputs(bounds, vertices)
    if _box_residuals(objects, eye, yaw, pitch, fov) is None:
        objects = []
    # Use separate averages so a densely tessellated mesh or more point matches
    # never outweigh the other measurement merely through the size of its array.
    edge_weight = min(1.15, .55 + .25 * max(1, step))
    sizes = [np.full(2 * len(world), 1. / (2 * len(world)))]
    if objects:
        sizes.append(np.full(4 * len(objects), edge_weight / (4 * len(objects))))
    weights = np.concatenate(sizes)

    def residual(p):
        position = eye + radius * p[:3]
        a, b = yaw + p[3], pitch + p[4]
        xy, depth = _screen(world, position, a, b, fov, ASPECT)
        edges = _box_residuals(objects, position, a, b, fov)
        if np.min(depth) <= .03 or edges is None:
            return None
        return np.concatenate(((xy - measured).ravel(), edges))

    p = np.zeros(5)
    actual = residual(p)
    if actual is None:
        return camera
    point_count = len(world) * 2
    baseline = float(np.median(np.linalg.norm(actual[:point_count].reshape(-1, 2), axis=1)))
    for _ in range(12):
        h = 1e-4
        probes = [residual(p + axis) for axis in h * np.eye(5)]
        if any(value is None for value in probes):
            break
        jac = (np.asarray(probes).T - actual[:, None]) / h
        # Pseudo-Huber IRLS discounts depth/shape errors in the modeled geometry.
        inv_scale = np.sqrt(weights / np.hypot(1.5, actual))
        jac = jac * inv_scale[:, None]
        gradient = jac.T @ (actual * inv_scale)
        delta = np.linalg.solve(jac.T @ jac + np.eye(5) * .3, -gradient)
        if np.linalg.norm(delta) < 1e-5:
            break
        cost = weights @ np.hypot(1.5, actual)
        for rate in (1., .5, .25, .125, .0625):
            trial = p + rate * delta
            if (np.linalg.norm(trial[:3]) > .20 or np.linalg.norm(trial[3:]) > .14
                    or abs(pitch + trial[4]) > math.radians(85)):
                continue
            candidate = residual(trial)
            if candidate is None:
                continue
            point_median = np.median(np.linalg.norm(candidate[:point_count].reshape(-1, 2), axis=1))
            if point_median <= baseline + .8 and weights @ np.hypot(1.5, candidate) < cost - 1e-7:
                actual, p = candidate, trial
                break
        else:
            break
    if not np.any(p):
        return camera
    position = eye + radius * p[:3]
    direction = _axes(yaw + p[3], pitch + p[4])[2]
    # The target is a Three.js look-at point, not a scene object to move.
    return {**camera, "position": position.tolist(), "target": (position + radius * direction).tolist()}
