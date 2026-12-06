"""Reproject segmented photographic layers into the existing guide projection."""

import json
from pathlib import Path

from .pipeline import read, write


def collect(agent, guide, photo, judgment, folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    index = folder / "layers.json"
    if index.exists():
        saved = read(index)
        if saved.get("input_fingerprint") == judgment["fingerprint"]:
            return saved
    point = {"type": "array", "items": {"type": "number"}}
    text = {"type": "string"}

    def obj(fields):
        return {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        }

    pair = obj({"name": text, "guide": point, "image": point})
    points = {"type": "array", "items": pair}
    subject = obj({"id": text, "usable": {"type": "boolean"}, "points": points})
    material = obj(
        {
            "surface": text,
            "guide_polygon": {"type": "array", "items": point},
            "brightness_percent": {"type": "number"},
        }
    )
    schema = obj(
        {
            "background": points,
            "material_boundaries": {"type": "array", "items": material},
            "objects": {"type": "array", "items": subject},
            "evidence": text,
        }
    )
    prompt = (
        "Image 1 is a rendered 3D layout. Image 2 is its photoreal material donor. Recover separate "
        "photographic layers. All coordinates [x,y] in percent of original width/height from top-left. "
        "For background, mark 8–16 pairs of real corresponding feature points covering broad terrain "
        "edges, wall/ground/sky lines and salient landmarks, including their frame-edge intersections. "
        "Exclude movable foreground subjects. On long smooth silhouettes or ridges, sample a few "
        "points along the same shape in both images. Prefer corresponding physical features. "
        "For each named subject item, separately pair about 8–16 precisely identifiable physical points "
        "distributed across ALL visible surfaces, inside and at their extremities; include distinct "
        "corners/junctions, ground contacts, near/far outlines and other sharp details. We can project "
        "each surface and silhouette independently. Set usable false only if an entire major visible "
        "surface lacks photographic texture in the donor, category is different, or orientation reverses. "
        "If a large contiguous surface has a guide-visible edge but its donor material is continuous "
        "across that boundary, describe that region with a guide-space closed polygon (ordered vertices, "
        "including image edge corners if applicable), and its subtle brightness difference versus its "
        "surroundings as a signed percentage, usually +/-8 to 18%. Reuse the underlying donor surface "
        "texture to delineate the guide edge. Return empty material_boundaries if unnecessary. "
        "Do not conflate a foreground subject boundary with an environment material boundary. "
        "Major visible subjects and previous observations: "
        + json.dumps(judgment["observation"], ensure_ascii=False)
    )
    data = agent._request("opening-photo-layers", prompt, schema, [guide, photo], "high")
    data["input_fingerprint"] = judgment["fingerprint"]
    write(index, data)
    return data


def _instances(guide, donor, folder):
    import platform
    import shutil
    import subprocess
    import tempfile
    from PIL import Image

    if platform.system() != "Darwin" or not shutil.which("swift"):
        raise OSError("Photographic layer rescue requires Apple Vision on macOS 14+.")
    with tempfile.TemporaryDirectory(dir=folder) as work:
        workspace = Path(work)
        paths = []
        for label, path in (("guide", guide), ("donor", donor)):
            destination = workspace / f"{label}.png"
            with Image.open(path) as image:
                pic = image.convert("RGB")
                pic.thumbnail((960, 540), Image.Resampling.LANCZOS)
                pic.save(destination)
            paths.append(destination)
            shutil.copyfile(destination, folder / destination.name)
        subprocess.run(
            ["swift", str(Path(__file__).with_name("foreground_masks.swift")), *map(str, paths)],
            check=True,
            capture_output=True,
            timeout=90,
        )
        pairs = []
        for path in paths:
            instances = []
            for mask in sorted(workspace.glob(f"{path.stem}.instance-*.pgm")):
                shutil.copyfile(mask, folder / mask.name)
                with Image.open(mask) as pic:
                    instances.append(pic.convert("L"))
            if not instances:
                raise ValueError(f"No distinct subject could be segmented in {path.name}.")
            pairs.append(instances)
        return pairs


def _select(masks, expected, used):
    w, h = masks[0].size
    l, t, r, b = [v * dim / 100 for v, dim in zip(expected, (w, h, w, h))]
    ranks = []
    for i, mask in enumerate(masks):
        if i in used:
            continue
        bounds = mask.point(lambda v: 255 if v >= 128 else 0).getbbox()
        if bounds:
            x, y, xr, yb = bounds
            intersection = max(0, min(r, xr) - max(l, x)) * max(0, min(b, yb) - max(t, y))
            union = (r - l) * (b - t) + (xr - x) * (yb - y) - intersection
            ranks.append((intersection / max(union, 1), i))
    if not ranks or max(ranks)[0] < 0.60:
        raise ValueError("Instance mask cannot be associated with the observed subject box.")
    _, index = max(ranks)
    used.add(index)
    return masks[index]


def _warp_grid(pairs, x, y):
    """Smooth inverse landmark map. Coordinates share one percent-of-canvas convention."""
    import numpy as np

    guide = np.asarray([p[0] for p in pairs], dtype=float) / 100
    image = np.asarray([p[1] for p in pairs], dtype=float) / 100
    if len(guide) < 4 or not np.isfinite(guide).all() or not np.isfinite(image).all():
        raise ValueError("Insufficient finite photographic correspondences.")

    def basis(points):
        r2 = ((points[..., None, :] - guide) ** 2).sum(axis=-1)
        return r2 * np.log(np.maximum(r2, 1e-12))

    design = np.column_stack((np.ones(len(guide)), guide))
    kernel = basis(guide) + 0.00009 * np.eye(len(guide))
    system = np.block([[kernel, design], [design.T, np.zeros((3, 3))]])
    weights = np.linalg.lstsq(system, np.vstack((image, np.zeros((3, 2)))), rcond=None)[0]
    result = []
    for start in range(0, x.shape[0], 32):
        values = np.stack((x[start : start + 32], y[start : start + 32]), axis=-1)
        mapped = (
            np.einsum("...i,ij->...j", basis(values), weights[:-3])
            + np.einsum("...i,ij->...j", values, weights[-2:])
            + weights[-3]
        )
        if not np.isfinite(mapped).all():
            raise ValueError("Background mapping contains invalid coordinates.")
        result.append(mapped)
    return np.concatenate(result)


def _sample(source, coords):
    import numpy as np

    h, w = source.shape[:2]
    u = np.clip(coords[:, :, 0] * w - 0.5, 0, w - 1.0001)
    v = np.clip(coords[:, :, 1] * h - 0.5, 0, h - 1.0001)
    x, y = u.astype(int), v.astype(int)
    a, b = (u - x)[:, :, None], (v - y)[:, :, None]
    return (
        (1 - a) * (1 - b) * source[y, x]
        + a * (1 - b) * source[y, x + 1]
        + (1 - a) * b * source[y + 1, x]
        + a * b * source[y + 1, x + 1]
    )


def _fill_background(frame, missing, occupied, guide):
    """Transfer nearby background pixels with matching guide material across small disocclusions."""
    import numpy as np
    from PIL import ImageFilter

    guide_rgb = np.asarray(guide.filter(ImageFilter.GaussianBlur(2)), dtype=float)
    y, x = np.nonzero(missing & ~occupied)
    if not len(y):
        return frame
    best = np.full(len(x), np.inf)
    colors = np.zeros((len(x), 3))
    h, w = missing.shape
    for radius in (2, 4, 7, 10, 15, 20, 28, 38, 50, 68, 88, 115, 145):
        for angle in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            dx, dy = int(round(radius * np.cos(angle))), int(round(radius * np.sin(angle)))
            sx, sy = np.clip(x + dx, 0, w - 1), np.clip(y + dy, 0, h - 1)
            valid = ~(missing[sy, sx] | occupied[sy, sx])
            difference = ((guide_rgb[sy, sx] - guide_rgb[y, x]) ** 2).sum(axis=1)
            score = difference + 0.08 * radius**2
            choose = valid & (score < best)
            best[choose] = score[choose]
            colors[choose] = frame[sy[choose], sx[choose]]
    if not np.isfinite(best).all():
        raise ValueError("Disoccluded background is too large for reliable material transfer.")
    frame[y, x] = colors
    return frame


def _rigid_layer(source, target_mask, donor_mask):
    """Transport an intact photographic instance by a single scale and translation."""
    import numpy as np
    from PIL import Image

    bounds = lambda m: m.point(lambda v: 255 if v >= 128 else 0).getbbox()
    left, top, right, bottom = bounds(target_mask)
    l, t, r, b = bounds(donor_mask)
    sx, sy = (right - left) / (r - l), (bottom - top) / (b - t)
    if max(sx, sy) / min(sx, sy) > 1.16 or not 0.60 <= sx <= 1.8 or not 0.60 <= sy <= 1.8:
        raise ValueError("Subject projections do not admit a single shape-preserving scale.")
    scale = float(np.sqrt(sx * sy))
    cx, cy = (left + right) * 0.5, (top + bottom) * 0.5
    px, py = (l + r) * 0.5, (t + b) * 0.5
    transform = (1 / scale, 0, px - cx / scale, 0, 1 / scale, py - cy / scale)
    # Premultiplying keeps backdrop pixels from entering the matte during interpolation.
    rgba = Image.fromarray(source).convert("RGBA")
    rgba.putalpha(donor_mask)
    layer = rgba.convert("RGBa").transform(
        target_mask.size, Image.Transform.AFFINE, transform, Image.Resampling.BICUBIC
    )
    result = np.asarray(layer, dtype=float)
    return result[:, :, :3], result[:, :, 3:4] / 255


def compose(agent, guide, photo, judgment, folder, *, projective=False):
    """Fix the spatial layout with visible photographic layers; preserve a diagnostic on unsupported input."""
    import subprocess
    from PIL import Image, ImageDraw, ImageFilter

    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / "opening-frame.png"
    report = folder / "composition.json"
    policy = [2, judgment["fingerprint"], projective]
    if report.exists():
        cached = read(report)
        if (
            cached.get("policy") == policy
            and not cached.get("retryable")
            and (not cached["created"] or target.exists())
        ):
            return target if cached["created"] else None
    try:
        import numpy as np
        from .opening_registration import project_subject

        guide_masks, film_masks = _instances(guide, photo, folder)
        if projective:
            # The semantic correspondences come from the identical original pair.
            description = collect(agent, guide, photo, judgment, folder.parent)
        else:
            description = collect(agent, guide, photo, judgment, folder)
        rows = {row["id"]: row for row in judgment["observation"]["anchors"]}
        objects = description["objects"]
        if not objects or {o["id"] for o in objects} != set(rows) or not all(o["usable"] for o in objects):
            raise ValueError("Not all visible subjects have usable donor surfaces.")
        gb, pb = set(), set()
        pairs = []
        with Image.open(folder / "donor.png") as image:
            source = np.asarray(image.convert("RGB"))
        h, w = source.shape[:2]
        for obj in objects:
            row = rows[obj["id"]]
            g = _select(guide_masks, row["guide_box"], gb)
            p = _select(film_masks, row["image_box"], pb)
            if g.size != (w, h) or p.size != (w, h):
                raise ValueError("Guide and photographic layer aspect ratios disagree.")
            pairs.append((g, p, obj))
        background = [(p["guide"], p["image"]) for p in description["background"]]
        if len(background) < 3:
            raise ValueError("No reliable background correspondences.")
        for corner in ((0, 0), (100, 0), (0, 100), (100, 100)):
            if all(np.linalg.norm(np.asarray(corner) - a) > 1 for a, _ in background):
                background.append((corner, corner))
        yy, xx = np.mgrid[:h, :w]
        xx, yy = (xx + 0.5) / w, (yy + 0.5) / h
        opaque = np.zeros((h, w), dtype=bool)
        for _, p, _ in pairs:
            opaque |= np.asarray(p.filter(ImageFilter.MaxFilter(5))) > 14
        coordinates = _warp_grid(background, xx, yy)
        # Fit the background while leaving the photograph's image edges fixed. The smooth
        # field is tapered outside the observed feature strip to avoid clamped-pixel borders.
        cx, cy = coordinates[:, :, 0], coordinates[:, :, 1]
        excess = (cx < 0) | (cx > 1) | (cy < 0) | (cy > 1)
        if excess.mean() > 0.12:
            raise ValueError("Background registration exposes too much missing photograph.")
        coordinates[:, :, 0] = np.where(cx < 0, -cx, np.where(cx > 1, 2 - cx, cx))
        coordinates[:, :, 1] = np.where(cy < 0, -cy, np.where(cy > 1, 2 - cy, cy))
        frame = _sample(source, coordinates)
        projected_hole = _sample(np.repeat(opaque[:, :, None], 3, axis=2), coordinates)[:, :, 0] > 0.015
        layers, projections = [], []
        for g, p, obj in pairs:
            if projective:
                color, alpha, projection = project_subject(source, g, p, obj["points"])
                projections.append({"id": obj["id"], **projection})
                if projection["created"]:
                    layers.append((color, alpha))
                    continue
            layers.append(_rigid_layer(source, g, p))
        if projective and not any(p["created"] for p in projections):
            raise ValueError("No single projective map improves the measured subject landmarks.")
        occupied = np.maximum.reduce([alpha[:, :, 0] for _, alpha in layers]) > 0.99
        with Image.open(folder / "guide.png") as guide_image:
            frame = _fill_background(frame, projected_hole, occupied, guide_image.convert("RGB"))
        for surface in description["material_boundaries"]:
            poly = surface["guide_polygon"]
            if not 3 <= len(poly) <= 128 or not all(
                len(p) == 2 and all(0 <= v <= 100 for v in p) for p in poly
            ):
                raise ValueError("Invalid guide surface contour.")
            mask = Image.new("L", (w, h))
            ImageDraw.Draw(mask).polygon(
                [(round(x * w / 100), round(y * h / 100)) for x, y in poly], fill=255
            )
            gain = np.clip(1.8 * surface["brightness_percent"], -25, 25) / 100
            frame *= 1 + gain * np.asarray(mask.filter(ImageFilter.GaussianBlur(1.4)))[:, :, None] / 255
        for rgb, alpha in layers:
            frame = rgb + frame * (1 - alpha)
        temporary = target.with_suffix(".partial.png")
        Image.fromarray(np.clip(frame, 0, 255).astype("uint8")).save(temporary)
        temporary.replace(target)
        write(
            report,
            {
                "policy": policy,
                "created": True,
                "size": [w, h],
                "objects": [o["id"] for o in objects],
                "background_points": len(description["background"]),
                "material_regions": len(description["material_boundaries"]),
                "subject_projections": projections,
            },
        )
        return target
    except (ValueError, OSError, ImportError, subprocess.SubprocessError) as exc:
        write(
            report,
            {
                "policy": policy,
                "created": False,
                "error": str(exc),
                "retryable": not isinstance(exc, ValueError),
            },
        )
        return None


def polish(generator, guide, aligned, verdict, output):
    """One bounded local-appearance edit with the guide and the already aligned photograph."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        return output
    sources = [guide, aligned]
    if output.with_suffix(".atlas.json").exists() and hasattr(generator, "resume"):
        return generator.resume(sources, output)
    boxes = [(a["id"], a["guide_box"]) for a in verdict["observation"]["anchors"]]
    prompt = (
        "Edit locally in Image 2, the finished photographic base, with Image 1 as the exact geometry / "
        "camera reference. These images are already registered. Keep every background pixel and each "
        "subject's exact screen bounds, contact position, lens, and framing of Image 2. Use the same "
        "identity, colors and realistic materials as Image 2. Within the existing subject silhouette, "
        "reconstruct the actual visible surfaces perceived by the higher/lower or more oblique view in "
        "Image 1. Match each rendered plane junction, proportions of face versus side, landmark spacing, "
        "and all visible top surfaces to Image 1. Match the view of the subject in Image 1 even if this "
        "requires redrawing the subject inside its silhouette in Image 2. Form clean, natural real-world "
        "parts. Return one seamless photographic film frame. Keep this full-frame silhouette bounding box "
        "[left,top,right,bottom] in percent: "
        + json.dumps(boxes, ensure_ascii=False)
        + ". Differences to repair: "
        + verdict["observation"]["evidence"]
        + ". Specific requested change: "
        + verdict["observation"]["fix"]
    )
    return generator.generate(prompt, sources, output)


def intact(agent, photo, report):
    """Check the final photographic pixels for editing artifacts independently of composition."""
    import hashlib

    report = Path(report)
    digest = hashlib.sha256(Path(photo).read_bytes()).hexdigest()
    if report.exists():
        saved = read(report)
        if saved.get("fingerprint") == digest:
            return saved["passed"]
    fields = {"passed": {"type": "boolean"}, "evidence": {"type": "string"}}
    schema = {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }
    prompt = (
        "Inspect this individual finished photographic opening at normal viewing size. Check for "
        "visible editing defects: melted or folded components, doubled outlines, implausible anatomy "
        "or structural distortion, pasted seams/holes through a subject or skyline, stretched border "
        "strips, or large duplicated texture fragments. Legitimate perspective foreshortening, "
        "ordinary photographic blur, and tiny resampling fringes are acceptable. Report concrete "
        "observed evidence. Pass only if the subject and background look usable in a finished film."
    )
    answer = agent._request("opening-photo-integrity", prompt, schema, [photo], "high")
    write(report, {"fingerprint": digest, **answer})
    return answer["passed"]
