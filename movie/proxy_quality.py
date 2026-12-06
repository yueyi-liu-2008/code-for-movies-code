"""Check the spatial information in a rendered guide before sending it to H3."""

import io
import math
import re
from itertools import accumulate
from pathlib import Path

from PIL import Image, ImageChops

from .media import FPS, ffmpeg
from .screen_guidance import _palette

GRID = (64, 36)
GRID_CELLS = GRID[0] * GRID[1]
FLASH_MIN_AREA = math.ceil(0.03 * GRID_CELLS)
FLASH_MIN_CONTRAST = 9


class ProxyQualityError(ValueError):
    """An unsubmitted guide cannot convey the planned shot to the video model."""

    def __init__(self, message, *, best_candidate=None):
        super().__init__(message)
        self.best_candidate = best_candidate


def score_proxy_quality(quality_rows, *, interaction_passed=True, extra_error=""):
    """Score a rendered white-model guide (higher is better) for best-of-attempts fallback."""
    score = 1000.0
    rows = list(quality_rows or ())
    any_row_failed = False
    for row in rows:
        if not isinstance(row, dict):
            continue
        start = int(row.get("start_frame", 0) or 0)
        end = int(row.get("end_frame", 0) or 0)
        total_frames = max(1, end - start)
        flat = int(row.get("flat_frames", 0) or 0)
        low_detail = int(row.get("low_detail_frames", 0) or 0)
        flash_count = int(row.get("flash_count", 0) or 0)
        flash_peak = row.get("flash_peak") if isinstance(row.get("flash_peak"), dict) else {}
        peak_area = float(flash_peak.get("area_percent", 0.0) or 0.0)
        score -= 600.0 * (flat / total_frames)
        score -= 300.0 * (low_detail / total_frames)
        score -= 10.0 * flash_count
        score -= 4.0 * peak_area
        if "cast_error" in row:
            score -= 200.0
            any_row_failed = True
        if "lens_error" in row:
            score -= 150.0
            any_row_failed = True
        if "alignment_error" in row:
            score -= 80.0
            any_row_failed = True
        if not row.get("passed", True):
            any_row_failed = True
    if not interaction_passed:
        score -= 100.0
    elif extra_error and not any_row_failed:
        score -= 25.0
    return round(score, 3)


def _impossible_wide(shot, entities):
    script = shot.get("description", "").lower()
    if not re.search(r"\bwide (?:shot|view)|\bmedium.long\b|\bfull.body\b|\bestablishing shot\b|全景|中远景|全身", script):
        return False
    named = set(shot.get("identity_ids", ()))
    heights = [e["size"][1] for e in entities if e["id"] in named and e.get("size")]
    if not heights or not shot.get("camera"):
        return False
    # At the look target, even the smallest named subject could not fit.
    # Long-distance telephoto lenses can deliver a real wide composition.
    for key in shot["camera"]:
        angle = key.get("fov", 45)
        if not 0 < angle <= 6 or "position" not in key or "target" not in key:
            return False
        span = 2 * math.dist(key["position"], key["target"]) * math.tan(math.radians(angle) / 2)
        if span >= 0.30 * min(heights):
            return False
    return True


def _multi_region_low_detail(rgb):
    """Detect smooth blank gradients or corner slivers using a 4x3 tile contrast and edge check."""
    w, h = GRID
    tile_w, tile_h = w // 4, h // 3
    active_regions = 0
    for ty in range(3):
        y0, y1 = ty * tile_h, (ty + 1) * tile_h
        for tx in range(4):
            x0, x1 = tx * tile_w, (tx + 1) * tile_w
            r_min = g_min = b_min = 255
            r_max = g_max = b_max = 0
            for y in range(y0, y1):
                row = y * w
                for x in range(x0, x1):
                    idx = (row + x) * 3
                    r, g, b = rgb[idx], rgb[idx + 1], rgb[idx + 2]
                    if r < r_min:
                        r_min = r
                    if r > r_max:
                        r_max = r
                    if g < g_min:
                        g_min = g
                    if g > g_max:
                        g_max = g
                    if b < b_min:
                        b_min = b
                    if b > b_max:
                        b_max = b
            if max(r_max - r_min, g_max - g_min, b_max - b_min) > 9:
                active_regions += 1

    boundary_edges = 0
    for y in range(h):
        row = y * w
        for x in range(w):
            idx = (row + x) * 3
            r, g, b = rgb[idx], rgb[idx + 1], rgb[idx + 2]
            if x + 1 < w:
                n = idx + 3
                if max(abs(r - rgb[n]), abs(g - rgb[n + 1]), abs(b - rgb[n + 2])) >= 8:
                    boundary_edges += 1
            if y + 1 < h:
                n = idx + w * 3
                if max(abs(r - rgb[n]), abs(g - rgb[n + 1]), abs(b - rgb[n + 2])) >= 8:
                    boundary_edges += 1
    return (active_regions < 2 and boundary_edges < 10), active_regions, boundary_edges


def check_opening_alignment(
    proxy_or_frame0,
    opening_image,
    *,
    camera_report=None,
    max_seed_median_error_pp=None,
    min_edge_cosine=0.55,
    min_edge_corr=0.05,
):
    """Verify proxy frame 0 aligns structurally with the opening frame."""
    if isinstance(proxy_or_frame0, Image.Image):
        frame0_img = proxy_or_frame0.convert("RGB")
    else:
        src = Path(proxy_or_frame0)
        if src.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            with Image.open(src) as img:
                frame0_img = img.convert("RGB")
        else:
            try:
                raw = ffmpeg(
                    "-v", "error", "-xerror", "-i", src, "-map", "0:v:0", "-an",
                    "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1",
                )
            except RuntimeError as exc:
                raise ProxyQualityError(f"Proxy frame 0 could not be decoded for opening alignment: {exc}") from exc
            if isinstance(raw, str):
                raise ProxyQualityError("Proxy frame 0 decode returned text instead of PNG bytes.")
            with Image.open(io.BytesIO(raw)) as img:
                frame0_img = img.convert("RGB")
    try:
        from .opening_alignment import structural_layout_metrics

        metrics = structural_layout_metrics(frame0_img, opening_image)
    except (OSError, ValueError) as exc:
        raise ProxyQualityError(f"Opening alignment image is unreadable: {exc}") from exc

    reasons = []
    if metrics["aspect_ratio_diff"] > 0.015:
        reasons.append(f"aspect_diff={metrics['aspect_ratio_diff']:.4f} > 0.015")
    if metrics["candidate_luma_span"] <= 9:
        reasons.append(f"luma_span={metrics['candidate_luma_span']} <= 9")
    if metrics["edge_cosine"] < min_edge_cosine:
        reasons.append(f"edge_cosine={metrics['edge_cosine']:.3f} < {min_edge_cosine:.2f}")
    if metrics["edge_corr"] < min_edge_corr:
        reasons.append(f"edge_corr={metrics['edge_corr']:.3f} < {min_edge_corr:.2f}")
    seed_err = None
    fit_err = None
    if isinstance(camera_report, dict):
        fit_err = camera_report.get("fit_median_error_pp")
        seed_err = camera_report.get("seed_median_error_pp")
        if fit_err is not None and fit_err > 4.5:
            reasons.append(f"fit_median_error_pp={fit_err:g} > 4.5")
        if max_seed_median_error_pp is not None and seed_err is not None and seed_err > max_seed_median_error_pp:
            reasons.append(f"seed_median_error_pp={seed_err:g} > {max_seed_median_error_pp:g}")
    if reasons:
        raise ProxyQualityError(
            "Frame 0 of white guide disagrees with opening frame (" + ", ".join(reasons) + ")."
        )
    return {"passed": True, **metrics, "seed_median_error_pp": seed_err, "fit_median_error_pp": fit_err}


def _flat_frame(rgb):
    # Ignore minor compression noise, allowing 1% outliers at either end of each
    # channel. A static frame with visible surfaces and edges still passes.
    histogram = Image.frombytes("RGB", (64, 36), rgb).histogram()
    tail = 64 * 36 // 100
    for offset in (0, 256, 512):
        channel = histogram[offset : offset + 256]
        low, high = 0, 255
        left, right = channel[low], channel[high]
        while left <= tail:
            low += 1
            left += channel[low]
        while right <= tail:
            high -= 1
            right += channel[high]
        if high - low > 9:
            return False
    return True


def _cast_colors(world, shot, *, appearance=None):
    named = set(shot.get("identity_ids", ()))
    people = [e["id"] for e in world["entities"] if e.get("kind") == "person" and e["id"] in named]
    if len(people) < 2:
        return [], [], {}
    palette = _palette(world, [shot], appearance=appearance)
    people = [eid for eid in people if eid in palette]
    props = [e["id"] for e in world["entities"] if e["kind"] == "prop" and e["id"] in palette]
    return people, props, palette


def _color_cover(image, palette):
    """Fraction of decoded screen pixels matching each unambiguous saturated identity hue."""
    h, s, v = image.convert("HSV").split()
    mask = ImageChops.darker(s.point(lambda n: 255 if n >= 65 else 0),
                             v.point(lambda n: 255 if n >= 34 else 0))
    histogram = h.histogram(mask)
    area = image.width * image.height
    return {eid: sum(histogram[(hue+i) % 256] for i in range(-7, 8)) / area
            for eid, (hue, _) in palette.items()}


def _covering_prop(cover, people, props):
    if not props or max(cover[eid] for eid in people) >= .01:
        return None
    eid = max(props, key=cover.get)
    return eid if cover[eid] >= .8 else None


def check_opening_cast(image, world, shot, fit, *, appearance=None):
    """Verify photographed actor landmarks survive occlusion in the actual fitted guide."""
    people, props, palette = _cast_colors(world, shot, appearance=appearance)
    points = {eid: [] for eid in people}
    for match in fit.get("matches", []):
        eid = match.get("entity_id")
        xy = match.get("photo_xy")
        if eid in points and isinstance(xy, (list, tuple)) and len(xy) == 2:
            points[eid].append(xy)
    seen = [eid for eid in people if points[eid]]
    # Sparse or distant figures do not establish that a prominent actor is needed.
    if len(seen) < 2 or not any(max(max(axis) - min(axis) for axis in zip(*points[eid])) >= 12 for eid in seen):
        return None
    with Image.open(image) as frame:
        cover = _color_cover(frame.convert("RGB").resize(GRID, Image.Resampling.BOX), palette)
    occluder = _covering_prop(cover, seen, props)
    if occluder:
        raise ProxyQualityError(f"The fitted opening loses photographed actors {', '.join(seen)} behind "
                                f"{occluder} ({cover[occluder]:.0%} of frame, each person below 1%). "
                                "Clear the staging or choose a visible camera before submitting to H3.")
    return {eid: round(100 * cover[eid], 2) for eid in seen}


def _largest_region(cells):
    """Area and contrast of the largest four-connected region in the sampled frame."""
    width, _ = GRID
    largest = (0, 0)
    while cells:
        pending = [cells.popitem()]
        size = energy = 0
        while pending:
            cell, contrast = pending.pop()
            size += 1
            energy += contrast
            adjacent = [cell - width, cell + width]
            if cell % width:
                adjacent.append(cell - 1)
            if cell % width < width - 1:
                adjacent.append(cell + 1)
            for other in adjacent:
                if other in cells:
                    pending.append((other, cells.pop(other)))
        largest = max(largest, (size, energy))
    return largest


def _luma_frame(rgb):
    gray = Image.frombytes("RGB", GRID, rgb).convert("L")
    # Cumulative counts retain brightness changes while a subject translating
    # across a constant background leaves the histogram essentially unchanged.
    return gray.tobytes(), list(accumulate(gray.histogram()))


def _flash_observations(before, middle, after, frame, fps):
    regions = {"bright": {}, "dark": {}}
    for i, (previous, current, following) in enumerate(zip(before[0], middle[0], after[0])):
        rise, fall = current - previous, current - following
        contrast = min(abs(rise), abs(fall))
        if contrast >= FLASH_MIN_CONTRAST and rise * fall > 0 and 4 * abs(previous - following) < 3 * contrast:
            regions["bright" if rise > 0 else "dark"][i] = contrast
    observations = []
    for polarity, cells in regions.items():
        if not cells:
            continue
        area, local_energy = _largest_region(cells)
        if area >= FLASH_MIN_AREA:
            # Require a matching one-frame change in the distribution of luma.
            # Wide moving objects can vacate and refill stationary screen cells
            # even when their measured area and appearance stay constant.
            direction = 1 if polarity == "bright" else -1
            energy = sum(max(0, min(direction * (left - center), direction * (right - center)))
                         for left, center, right in zip(before[1], middle[1], after[1]))
            if energy < local_energy * 0.35:
                continue
        observations.append((area, {"frame": frame, "time_seconds": round(frame / fps, 4),
                                    "area_percent": round(100 * area / GRID_CELLS, 2), "polarity": polarity}))
    return observations


def inspect_proxy(
    video,
    simulation,
    *,
    appearance=None,
    opening_image=None,
    min_edge_cosine=0.55,
    min_edge_corr=0.05,
):
    frames = simulation["frames"]
    try:
        rgb = ffmpeg("-v", "error", "-xerror", "-i", video, "-map", "0:v:0", "-an",
                     "-vf", "scale=64:36:flags=area", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1")
    except RuntimeError as exc:
        raise ProxyQualityError(f"White guide could not be decoded: {exc}") from exc
    frame_size = GRID_CELLS * 3
    if len(rgb) != frames * frame_size:
        raise ProxyQualityError(f"White guide decoded {len(rgb) // frame_size} frames; expected {frames}.")
    colors = appearance if appearance is not None else (
        simulation.get("identity_colors") or simulation.get("prop_colors")
    )
    result = []
    for shot in simulation["shots"]:
        start, end = shot["start_frame"], shot["end_frame"]
        flat = 0
        low_detail = 0
        min_regions = 12
        people, props, palette = _cast_colors(simulation.get("world", {"entities": []}), shot, appearance=colors)
        # Wide views and prop inserts can legitimately leave ensemble members tiny or offscreen.
        insert_or_wide = re.search(r"\b(close[ -]?up|insert|macro|wide|distant|establishing)\b|特写|远景|全景",
                                   shot.get("description", ""), re.I)
        check_cast = len(people) >= 2 and props and not insert_or_wide
        checked_cast_frames, occlusion_counts = 0, {}
        prior = current = None
        peak_area, peak = 0, None
        flash_events = []
        for frame in range(start, end):
            pixels = rgb[frame * frame_size : (frame + 1) * frame_size]
            if _flat_frame(pixels):
                flat += 1
            is_low, active_reg, _ = _multi_region_low_detail(pixels)
            if is_low:
                low_detail += 1
            if active_reg < min_regions:
                min_regions = active_reg
            if check_cast and ((frame - start) % max(1, simulation.get("fps", FPS) // 4) == 0 or frame == end-1):
                cover = _color_cover(Image.frombytes("RGB", GRID, pixels), palette)
                checked_cast_frames += 1
                eid = _covering_prop(cover, people, props)
                if eid:
                    occlusion_counts[eid] = occlusion_counts.get(eid, 0) + 1
            following = _luma_frame(pixels)
            if prior is not None:
                signals = _flash_observations(prior, current, following, frame - 1, simulation.get("fps", FPS))
                if signals:
                    area, observation = max(signals, key=lambda row: row[0])
                    if area > peak_area:
                        peak_area, peak = area, observation
                    if area >= FLASH_MIN_AREA:
                        flash_events.append(observation)
            prior, current = current, following
        # A single-color title/black frame can be explicitly scripted. A fade
        # in or out of an otherwise composed shot still needs visible imagery.
        explicit_blank = re.fullmatch(
            r"(?:(?:hold on|cut to|frame of|frame is) (?:pure |solid |full )?(?:black|white)"
            r"|(?:a )?solid.colou?r (?:frame|card|screen)|(?:纯黑|纯白|纯色)(?:画面|屏幕|底板))[.!。]?",
            shot.get("description", "").strip(), re.I)
        total_frames = max(1, end - start)
        check = {"start_frame": start, "end_frame": end, "flat_frames": flat,
                 "low_detail_frames": low_detail, "active_regions_min": min_regions,
                 "flash_count": len(flash_events), "flash_peak": peak, "flash_events": flash_events,
                 "passed": not flash_events and (bool(explicit_blank) or (flat < 0.85 * total_frames and low_detail < 0.85 * total_frames))}
        if checked_cast_frames:
            check["cast_samples"] = checked_cast_frames
            for eid, count in occlusion_counts.items():
                if count >= .8 * checked_cast_frames:
                    check.update(passed=False, cast_error=f"{eid} covers at least 80% of the screen while "
                                 f"each scripted person is below 1% in {count}/{checked_cast_frames} sampled frames")
        if _impossible_wide(shot, simulation.get("world", {}).get("entities", ())):
            check.update(passed=False, lens_error="Near-field narrow angle cannot frame the requested wide view.")
        result.append(check)
    if opening_image is not None and result:
        try:
            align = check_opening_alignment(
                video,
                opening_image,
                min_edge_cosine=min_edge_cosine,
                min_edge_corr=min_edge_corr,
            )
            result[0]["opening_alignment"] = align
        except ProxyQualityError as exc:
            result[0]["passed"] = False
            result[0]["alignment_error"] = str(exc)
    return result


def lens_repairs(shots, quality):
    """Only reinterpret narrow values after the actual rendered shot was empty."""
    repairs = []
    for index, (shot, check) in enumerate(zip(shots, quality)):
        if check["passed"] or (check.get("flash_count") and not check.get("lens_error")
                               and check["flat_frames"] < 0.85 * (check["end_frame"] - check["start_frame"])):
            continue
        for key in shot["camera"]:
            old = key.get("fov")
            if isinstance(old, (float, int)) and 0 < old <= 6:
                degrees = math.degrees(old)
                new = round(degrees, 3) if 12 <= degrees <= 115 else 45.0
                repairs.append({"shot": index, "frame": key["frame"], "old": old, "new": new})
    return repairs


def apply_lenses(shots, repairs, *, match_old=False):
    for row in repairs:
        key = next(k for k in shots[row["shot"]]["camera"] if k["frame"] == row["frame"])
        if match_old and key.get("fov") != row["old"]:
            return False
        key["fov"] = row["new"]
    return True


def failure(quality):
    flashes = []
    for i, row in enumerate(quality, 1):
        if row.get("flash_count"):
            peak = row["flash_peak"]
            flashes.append(f"shot {i}, {row['flash_count']} flashing frames; largest {peak['polarity']} "
                           f"region at frame {peak['frame']} ({peak['time_seconds']} s, {peak['area_percent']}%)")
    if flashes:
        return "White guide contains an isolated brightness jump within a shot: " + "; ".join(flashes) + "."
    return "White guide framing failed for " + ", ".join(
        f"shot {i} (frames {row['start_frame']}–{row['end_frame'] - 1}, {row['flat_frames']} flat"
        + (f", {row['low_detail_frames']} low-detail" if row.get("low_detail_frames") else "")
        + (f", {row['lens_error']}" if "lens_error" in row else "")
        + (f", {row['cast_error']}" if "cast_error" in row else "")
        + (f", {row['alignment_error']}" if "alignment_error" in row else "") + ")"
        for i, row in enumerate(quality, 1) if not row["passed"]
    ) + ". Reframe the visible subject and clear the camera's view before H3 submission."
