"""Local photographic bounds for camera fitting, labeled by known feature points."""

from collections import defaultdict
import platform
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageFilter


def _assign_bounds(masks, matches, entity_ids):
    """Match only complete, distinguishable instances with widely separated features."""
    points = defaultdict(list)
    for match in matches:
        xy = np.asarray(match["photo_xy"], dtype=float)
        if match["entity"] and xy.shape == (2,) and np.isfinite(xy).all():
            points[match["entity"]].append(xy)
    points = {name: np.array(xys) for name, xys in points.items() if len(xys) >= 2 and name != "__ground__"}
    candidates = defaultdict(list)
    mattes = [np.asarray(mask.convert("L")) >= 128 for mask in masks]
    for index, matte in enumerate(mattes):
        h, w = matte.shape
        ys, xs = np.nonzero(matte)
        if len(xs) < 0.0015 * w * h:
            continue
        bounds = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) / [w, h, w, h] * 100
        if min(bounds[:2]) < 1 or max(bounds[2:]) > 99:
            continue  # A truncated instance cannot measure its projected full mesh.
        # Rays for the complete 3D mesh cannot explain an occluded photo contour.
        # A second instance obscuring part of this box makes the extent unreliable.
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        other_mattes = [other for j, other in enumerate(mattes) if j != index]
        if any(other[y1:y2, x1:x2].mean() > .10 for other in other_mattes):
            continue
        silhouette = Image.fromarray(matte).convert("L")
        if other_mattes:
            touching = np.asarray(silhouette.filter(ImageFilter.MaxFilter(3))) > 0
            if any(np.any(touching & other) for other in other_mattes):
                continue
        # Permit a small rounding tolerance for numbered features near an edge.
        expanded = np.asarray(silhouette.filter(ImageFilter.MaxFilter(9))) > 0
        supported = []
        reliable = None
        for name, xys in points.items():
            pixels = np.rint(xys / 100 * [w - 1, h - 1]).astype(int).clip([0, 0], [w - 1, h - 1])
            inside = expanded[pixels[:, 1], pixels[:, 0]]
            if inside.sum() >= 2 and inside.mean() >= .4:
                supported.append(name)
                ratios = np.ptp(xys[inside], axis=0) / np.maximum(bounds[2:] - bounds[:2], .01)
                if name in entity_ids and inside.mean() >= .72 and inside.sum() >= 3 and min(ratios) >= .12:
                    reliable = name
        if reliable is not None and supported == [reliable]:
            candidates[reliable].append(bounds.tolist())
    return {name: boxes[0] for name, boxes in candidates.items() if len(boxes) == 1}


def photo_bounds(photo, matches, entity_ids, folder):
    """Return whole-instance [left,top,right,bottom] in frame percentages, or {}."""
    if not entity_ids or platform.system() != "Darwin" or not shutil.which("swift"):
        return {}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=folder) as temporary:
            work = Path(temporary)
            image_file = work / "opening.png"
            with Image.open(photo) as source:
                picture = source.convert("RGB")
                picture.thumbnail((960, 540), Image.Resampling.LANCZOS)
                picture.save(image_file)
            subprocess.run(["swift", str(Path(__file__).with_name("foreground_masks.swift")), str(image_file)],
                           check=True, capture_output=True, timeout=90)
            masks = []
            for path in sorted(work.glob("opening.instance-*.pgm")):
                with Image.open(path) as matte:
                    masks.append(matte.convert("L"))
            return _assign_bounds(masks, matches, entity_ids)
    except (OSError, subprocess.SubprocessError):
        return {}
