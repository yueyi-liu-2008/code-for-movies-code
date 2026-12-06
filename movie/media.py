"""Extract ordered evidence for vision review, and assemble accepted clips."""
import math
import re
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageStat

FPS = 24


def ffmpeg(*args):
    executable = shutil.which("ffmpeg")
    if not executable:
        raise RuntimeError("FFmpeg is required to read and assemble videos.")
    result = subprocess.run([executable, "-nostdin", "-hide_banner", *map(str, args)],
                            capture_output=True)
    if result.returncode:
        error = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"FFmpeg failed: {error[-1100:]}")
    return result.stdout


def inspect_video(video):
    raw = ffmpeg("-v", "error", "-xerror", "-progress", "pipe:1", "-nostats", "-i", video,
                 "-vf", f"fps={FPS},scdet=t=10,metadata=mode=print:key=lavfi.scd.time:file=-",
                 "-an", "-f", "null", "-").decode()
    counts = re.findall(r"(?m)^frame=\s*(\d+)\s*$", raw)
    count = int(counts[-1]) if counts else 0
    cuts = sorted({round(float(value) * FPS) for value in re.findall(
        r"lavfi\.scd\.time=([0-9.]+)", raw)})
    return count, cuts


def verify_extra_cuts(video, proposed, detected):
    """Check hard cuts inferred between sparse photos against consecutive film frames."""
    extra = set(proposed) - set(detected)
    if not extra:
        return sorted(set(proposed)), []
    width, height = 96, 54
    raw = ffmpeg("-v", "error", "-i", video, "-vf", f"fps={FPS},scale={width}:{height}",
                 "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
    stride = width * height * 3
    frames = [Image.frombytes("RGB", (width, height), raw[i:i+stride]) for i in range(0, len(raw), stride)]
    scores = [0.0] + [statistics.mean(ImageStat.Stat(ImageChops.difference(a, b)).mean)
                      for a, b in zip(frames, frames[1:])]
    confirmed = set(proposed) - extra
    evidence = []
    for cut in sorted(extra):
        if not 0 < cut < len(scores):
            continue
        reference = [scores[i] for i in range(max(1, cut-3), min(len(scores), cut+4)) if i != cut]
        background = statistics.median(reference) if reference else 0.0
        jump = scores[cut]
        accepted = jump >= max(6., 1.8 * background)
        if accepted:
            confirmed.add(cut)
        evidence.append({"frame": cut, "frame_difference": round(jump, 2),
                         "neighbor_difference": round(background, 2), "confirmed": accepted})
    return sorted(confirmed), evidence


def evidence_frames(plan, detected, count):
    frames = set(range(0, count, 6))
    frames.update((0, count - 2, count - 1))
    expected = [shot["start_frame"] for shot in plan["shots"][1:]]
    for cut in [*expected, *detected]:
        frames.update(range(cut - 2, cut + 3))
    boundaries = [*expected, plan["duration"] * FPS]
    for shot, end in zip(plan["shots"], boundaries):
        frames.add(end - 1)  # Last frame that can be directly compared when H3 overruns the guide.
        active = [track for track in shot.get("tracks", []) if (track.get("action") or "").strip()]
        if active:
            start = shot["start_frame"]
            beats = {start, (start + end - 1) // 2, end - 1}
            beats.update(key["frame"] for track in active for key in track["keys"])
            for focus in beats:
                frames.update(range(focus - 6, focus + 7, 2))
    return sorted(frame for frame in frames if 0 <= frame < count)


def extract(video, frames, directory):
    if not frames:
        return {}
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        terms = [f"eq(n,{frame})" for frame in frames]
        # A long flat sum exceeds FFmpeg's expression parser depth on dense timelines.
        while len(terms) > 1:
            paired = [f"({left}+{right})" for left, right in zip(terms[::2], terms[1::2])]
            if len(terms) % 2:
                paired.append(terms[-1])
            terms = paired
        ffmpeg("-v", "error", "-xerror", "-i", video,
               "-vf", f"fps={FPS},select='{terms[0]}'", "-fps_mode", "passthrough",
               "-an", "-threads", "1", Path(tmp) / "%05d.png")
        paths = {}
        for frame, source in zip(frames, sorted(Path(tmp).glob("*.png"))):
            destination = directory / f"{frame:04d}.png"
            source.replace(destination)
            paths[frame] = destination
        return paths


def evidence(video, proxy, plan, directory):
    count, detected = inspect_video(video)
    if count <= 0:
        raise RuntimeError("The downloaded clip has no decodable video frames.")
    sampled = evidence_frames(plan, detected, count)
    shots = extract(video, sampled, directory / "output")
    if not shots:
        raise RuntimeError("The downloaded clip has no decodable video frames.")
    proxy_shots = extract(proxy, list(shots), directory / "proxy") if proxy else {}
    attachments = []
    # Each timeline panel shows the output and its proxy side by side.
    cols, group_size = (2, 6) if proxy else (3, 9)
    cell_w, cell_h = 360, 224
    visible = list(shots)
    for offset in range(0, len(visible), group_size):
        group = visible[offset:offset + group_size]
        canvas = Image.new("RGB", (cell_w * cols, cell_h * (
            len(group) if proxy else math.ceil(len(group) / cols))), "#15171b")
        draw = ImageDraw.Draw(canvas)
        for index, frame in enumerate(group):
            entries = (("H3", shots[frame]), ("PROXY", proxy_shots.get(frame))) if proxy else (
                ("H3", shots[frame]),)
            for lane, (label, image_path) in enumerate(entries):
                x = (lane if proxy else index % cols) * cell_w
                y = (index if proxy else index // cols) * cell_h
                if image_path is not None:
                    with Image.open(image_path) as source:
                        source.thumbnail((cell_w, cell_h - 22))
                        canvas.paste(source, (x + (cell_w - source.width) // 2, y + 22))
                draw.text((x + 5, y + 4), f"{label}  frame {frame}  {frame / FPS:.3f}s",
                          fill="white")
        path = directory / f"timeline-{offset // group_size + 1:02d}.jpg"
        canvas.save(path, quality=88)
        attachments.append(path)
    return {"sampled_frames": visible, "detected_cut_candidates": detected, "frame_count": count,
            "fps": FPS, "panels": [path.name for path in attachments]}, attachments


def _review_frames(manifest, plan, budget, has_proxy):
    """Keep cut pairs and endpoints, then cover motion and the span of each clip."""
    frames = sorted(set(manifest["sampled_frames"]))
    chosen = {frames[0], frames[-1]}
    cuts = {s["start_frame"] for s in plan["shots"][1:]} | set(manifest.get("detected_cut_candidates", []))
    for cut in cuts:
        left = [f for f in frames if f < cut]
        right = [f for f in frames if f >= cut]
        if left and right:
            chosen.update((left[-1], right[0]))
    limit = plan["duration"] * manifest["fps"]
    if has_proxy and frames[-1] >= limit:
        paired = [f for f in frames if f < limit]
        if paired:
            chosen.add(paired[-1])
    available = set(frames)
    action_regions = []
    for index, shot in enumerate(plan["shots"]):
        start = shot["start_frame"]
        end = plan["shots"][index + 1]["start_frame"] if index + 1 < len(plan["shots"]) else limit
        active = [track for track in shot.get("tracks", []) if track.get("action")]
        if active:
            keys = {k["frame"] for t in active for k in t["keys"] if start < k["frame"] < end - 1}
            if not keys:
                keys = {(start + end - 1) // 2}
            action_regions.append((start, end, keys))
    active_frames = {min(frames, key=lambda f: abs(f-key))
                     for _, _, keys in action_regions for key in keys}
    # Reserve one short motion pair per active shot, while spreading the other frames across the clip.
    limit_frames = {"lean": 12, "balanced": 16}[budget]
    spread_count = max(len(chosen), limit_frames - len(action_regions))
    def spacing(f):
        return min(abs(f-g) for g in chosen) * (1.45 if f in active_frames else 1)
    while len(chosen) < spread_count and available - chosen:
        chosen.add(max(sorted(available - chosen), key=spacing))
    for start, end, keys in action_regions:
        in_shot = [f for f in frames if start <= f < end]
        covered = [f for f in in_shot if f in chosen]
        if not covered:
            continue
        focus = min(covered, key=lambda f: (min(abs(f-k) for k in keys), f))
        neighbors = [f for f in in_shot if f != focus]
        if neighbors:
            chosen.add(min(neighbors, key=lambda f: (abs(abs(f-focus) - 3), f)))
    while len(chosen) < limit_frames and available - chosen:
        chosen.add(max(sorted(available - chosen), key=spacing))
    # Longer clips can have several cuts and action pairs. Keep those anchors without
    # leaving multi-second holes in the remaining visual coverage.
    maximum_gap = math.ceil(1.75 * manifest["fps"])
    ordered = sorted(chosen)
    for left, right in zip(ordered, ordered[1:]):
        divisions = math.ceil((right - left) / maximum_gap)
        for index in range(1, divisions):
            target = left + (right - left) * index / divisions
            chosen.add(min(frames, key=lambda f: abs(f - target)))
    return sorted(chosen)


def _review_tile(canvas, draw, source, label, cell):
    x, y, w, h = cell
    if source is not None:
        with Image.open(source) as image:
            image.thumbnail((w - 2, h - 16), Image.Resampling.LANCZOS)
            canvas.paste(image, (x + (w-image.width)//2, y + 15 + (h-16-image.height)//2))
    draw.text((x + 3, y + 1), label, fill="white")


def compact_review_evidence(context, images, destination, *, budget="lean"):
    """Build inference-only, timestamped contact sheets while preserving archived evidence."""
    if budget not in ("lean", "balanced"):
        raise ValueError("Unknown review evidence budget.")
    manifest = context["evidence"]
    panel_count = len(manifest.get("panels", []))
    paths = [Path(p) for p in images]
    if not panel_count or len(paths) < panel_count or not manifest.get("sampled_frames") or not manifest.get("fps"):
        return context, paths
    timeline = paths[0].parent
    if [p.name for p in paths[:panel_count]] != manifest["panels"]:
        return context, paths
    has_proxy = bool(context.get("has_proxy"))
    selected = _review_frames(manifest, context["plan"], budget, has_proxy)
    sources = [(frame, timeline / "output" / f"{frame:04d}.png",
                timeline / "proxy" / f"{frame:04d}.png") for frame in selected]
    if any(not original.is_file() for _, original, _ in sources):
        return context, paths
    if has_proxy and not any(proxy.is_file() for _, _, proxy in sources):
        return context, paths
    refs = [dict(ref) for ref in context.get("references", [])]
    opening = dict(context.get("opening_frame") or {})
    labels = {}
    if opening.get("attachment"):
        labels[opening["attachment"]] = "Opening"
    for index, ref in enumerate(refs, 1):
        if ref.get("attachment"):
            labels[ref["attachment"]] = f"Reference {index}"
    if set(labels) != set(range(panel_count + 1, len(paths) + 1)):
        return context, paths

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    sheets = []
    per_page = 4 if has_proxy else 8
    for start in range(0, len(sources), per_page):
        group = sources[start:start+per_page]
        rows = len(group) if has_proxy else (len(group)+1)//2
        canvas = Image.new("RGB", (512, 128 * rows), "#16181c")
        draw = ImageDraw.Draw(canvas)
        for i, (frame, original, proxy) in enumerate(group):
            row = i if has_proxy else i//2
            column = 0 if has_proxy else i%2
            _review_tile(canvas, draw, original, f"H3 f{frame}", (256*column, 128*row, 256, 128))
            if has_proxy:
                guide = proxy if proxy.is_file() else None
                if guide:
                    label = f"Guide f{frame}"
                elif frame >= context["plan"]["duration"] * manifest["fps"]:
                    label = "Guide ended"
                else:
                    label = "Guide unavailable"
                _review_tile(canvas, draw, guide, label, (256, 128*row, 256, 128))
        path = destination / f"review-{len(sheets)+1:02d}.jpg"
        canvas.save(path, quality=88)
        sheets.append(path)
    compact = {**context, "references": refs, "evidence": {
        **manifest, "sampled_frames": selected, "panels": [path.name for path in sheets],
        "layout": "Frames in order. H3 beside matching guide. f is the zero-based frame number."}}
    if opening:
        compact["opening_frame"] = opening
    if labels:
        cols = 2 if len(labels) <= 6 else 3
        rows = math.ceil(len(labels)/cols)
        w, h = 512//cols, min(192,512//rows)
        canvas = Image.new("RGB",(512,rows*h),"#16181c")
        draw = ImageDraw.Draw(canvas)
        for tile, (old, label) in enumerate(sorted(labels.items()), 1):
            x, y = ((tile-1)%cols)*w, ((tile-1)//cols)*h
            _review_tile(canvas, draw, paths[old-1], label, (x, y, w, h))
        for obj in [opening, *refs]:
            old = obj.get("attachment")
            if old in labels:
                obj.update(attachment=len(sheets)+1, tile=labels[old])
        path = destination / "review-references.jpg"
        canvas.save(path, quality=90)
        sheets.append(path)
    return compact, sheets


def save_reference(frame, destination, bbox=None):
    with Image.open(frame) as source:
        image = source.convert("RGB")
    if bbox:
        x, y, w, h = bbox
        width, height = image.size
        image = image.crop((round(x * width), round(y * height),
                            round((x + w) * width), round((y + h) * height)))
    width, height = image.size
    if not width or not height:
        raise ValueError("Reference crop is empty.")
    scale = max(1, 256 / min(width, height))
    image = image.resize((max(256, round(width * scale)), max(256, round(height * scale))))
    if max(image.size) / min(image.size) > 2.5:
        width, height = image.size
        canvas = Image.new("RGB", (max(width, math.ceil(height / 2.5)),
                                   max(height, math.ceil(width / 2.5))), "#333333")
        canvas.paste(image, ((canvas.width - width) // 2, (canvas.height - height) // 2))
        image = canvas
    if max(image.size) > 1440:
        image.thumbnail((1440, 1440))
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, quality=92)


def join(clips, output, *, durations=None):
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        tmp = Path(tmp)
        if durations is not None:
            if len(durations) != len(clips):
                raise ValueError("durations must match clips length.")
            if not clips:
                raise ValueError("No clips to join.")
            inputs = []
            filters = []
            for index, (source, duration) in enumerate(zip(clips, durations)):
                target_frames = max(1, round(float(duration) * FPS))
                count, _ = inspect_video(source)
                inputs.extend(["-i", str(source.resolve())])
                if count > target_frames:
                    filters.append(
                        f"[{index}:v]fps={FPS},trim=end_frame={target_frames},setpts=PTS-STARTPTS[v{index}]"
                    )
                else:
                    filters.append(f"[{index}:v]fps={FPS},setpts=PTS-STARTPTS[v{index}]")
            streams = "".join(f"[v{i}]" for i in range(len(clips)))
            filter_complex = ";".join(filters) + f";{streams}concat=n={len(clips)}:v=1:a=0[v]"
            temporary = tmp / "film.mp4"
            ffmpeg("-v", "error", *inputs, "-filter_complex", filter_complex, "-map", "[v]",
                   "-an", "-r", FPS, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", temporary)
            temporary.replace(output)
            return
        for index, source in enumerate(clips):
            local = tmp / f"{index:04d}.mp4"
            local.symlink_to(source.resolve())
        listing = tmp / "concat.txt"
        listing.write_text("".join(f"file '{i:04d}.mp4'\n" for i in range(len(clips))))
        temporary = tmp / "film.mp4"
        ffmpeg("-v", "error", "-f", "concat", "-safe", "1", "-i", listing,
               "-map", "0:v:0", "-an", "-r", FPS, "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", temporary)
        temporary.replace(output)
