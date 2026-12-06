"""Start an independent run at a segment boundary, keeping the accepted prefix."""

from datetime import datetime
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .pipeline import read, valid_plan, write


def _local_file(directory, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid run-relative filename {relative}")
    path = (directory / relative).resolve()
    if directory not in path.parents or not path.is_file():
        raise ValueError(f"Missing run-local file {relative}")
    return path


def copy_opening_evidence(previous, target):
    """Transfer the measured landmarks and their editable coordinate system for local re-fitting."""
    origin = previous / "opening-camera"
    files = sorted(origin.glob("*/scene.json"))
    for observation in sorted(origin.glob("*/round-*/observations.json")):
        files.append(observation)
        matches = observation.with_name("matches.json")
        if matches.is_file():
            files.append(matches)
    for file in files:
        dest = target / "opening-camera" / file.relative_to(origin)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(file, dest)
    return [file.relative_to(previous) for file in files]


def prepare_restart(source, output, start):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or source in output.parents:
        raise ValueError("Use a new output directory outside the source run.")
    plan = valid_plan(read(source / "plan.json"))
    if not 2 <= start <= len(plan["segments"]):
        raise ValueError("Restart at a planned segment after the opening.")
    progress = read(source / "progress.json")
    references = {r["file"] for r in progress.get("initial_references", [])}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".restart-") as temporary:
        stage = Path(temporary) / "run"
        stage.mkdir()
        for filename in ("story.txt", "plan.json"):
            shutil.copy2(source / filename, stage / filename)
        for optional in ("appearance.json", "references.json", "people.json"):
            if (source / optional).is_file():
                shutil.copy2(source / optional, stage / optional)
        if (source / "references.json").is_file():
            ref_list = read(source / "references.json")
            if isinstance(ref_list, list):
                for ref in ref_list:
                    if isinstance(ref, dict) and ref.get("file"):
                        references.add(ref["file"])
        if (source / "appearance.json").is_file():
            app_data = read(source / "appearance.json")
            if isinstance(app_data, dict):
                for section in ("identities", "scenes"):
                    bucket = app_data.get(section, {})
                    if isinstance(bucket, dict):
                        for rec in bucket.values():
                            if isinstance(rec, dict):
                                for ref in rec.get("appearance_refs", ()):
                                    if isinstance(ref, dict) and ref.get("file"):
                                        references.add(ref["file"])

        prefix = []
        for index in range(1, start):
            name = f"segment-{index:02d}"
            accepted = read(source / name / "accepted.json")
            video = Path(name) / accepted["video"]
            _local_file(source, video)
            shutil.copytree(source / name, stage / name)
            references.update(ref["file"] for ref in accepted["references"])
            prefix.append(str(video))
        for rel in references:
            origin = _local_file(source, rel)
            path = stage / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin, path)

        # The first take of this segment was composed against the retained prefix.
        # A later take may instead depend on geometry from a rejected candidate.
        rel_attempt = Path(f"segment-{start:02d}") / "attempt-01"
        previous = source / rel_attempt
        target = stage / rel_attempt
        target.mkdir(parents=True)
        carried = []

        def carry(relative):
            origin = _local_file(source, relative)
            destination = stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin, destination)
            carried.append(str(relative))

        if (previous / "camera-source-plan.json").is_file():
            carry(rel_attempt / "camera-source-plan.json")
            receipt = previous / "opening-source.json"
            if receipt.is_file():
                opening = read(receipt)
                if (source / opening["file"]).is_file():
                    carry(rel_attempt / receipt.name)
                    carry(opening["file"])
                    for rel in opening["image_sources"]:
                        if not (stage / rel).is_file():
                            carry(rel)
                    # Reuse only landmark observations of this exact still. No fitted
                    # camera, rendered guide, H3 request, video or review is copied.
                    carried.extend(str(rel_attempt / name) for name in copy_opening_evidence(previous, target))

        progress.pop("film", None)
        progress["segments"] = [s for s in progress["segments"] if s["segment"] < start]
        progress["report_date"] = datetime.now().isoformat(timespec="seconds")
        write(stage / "progress.json", progress)
        write(stage / "restart.json", {"source": str(source), "from_segment": start,
                                      "preserved_videos": prefix, "preparation_files": carried})
        stage.rename(output)
    return output


def compare_videos(left, right, output, *, labels, frozen_label):
    """Show the complete right-hand video with the original timeline on each side."""
    from PIL import Image, ImageDraw, ImageFont
    from .media import FPS, ffmpeg, inspect_video

    if output.exists():
        return output
    left_frames, _ = inspect_video(left)
    right_frames, _ = inspect_video(right)
    if min(left_frames, right_frames) < 1:
        raise ValueError("Cannot compare an empty video.")
    width, height, bar = 768, 432, 48
    with TemporaryDirectory(dir=output.parent) as temporary:
        folder = Path(temporary)
        candidates = ["/System/Library/Fonts/STHeiti Medium.ttc",
                      "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
        fontfile = next((f for f in candidates if Path(f).is_file()), None)
        if fontfile:
            heading = ImageFont.truetype(fontfile, 24)
            small = ImageFont.truetype(fontfile, 19)
            captions, frozen = labels[0], frozen_label[0]
        else:
            heading = small = ImageFont.load_default()
            captions, frozen = labels[1], frozen_label[1]
        for frame in range(2):
            img = Image.new("RGB", (2 * width, bar), "#17232c")
            draw = ImageDraw.Draw(img)
            for column, title in enumerate(captions):
                draw.text((column * width + 17, 8), title, font=heading, fill="white")
            if frame:
                note = frozen.format(left_frames/FPS)
                note_x = width - 17 - draw.textlength(note, font=small)
                draw.text((note_x, 11), note, font=small, fill="#c8d8df")
            img.save(folder / f"bar-{frame}.png")
        layout = (f"setpts=PTS-STARTPTS,fps={FPS},scale={width}:{height}:flags=lanczos:"
                  f"force_original_aspect_ratio=decrease:force_divisible_by=2,"
                  f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1")
        hold_seconds = max(0, right_frames - left_frames + 1) / FPS
        filters = (f"[0:v]{layout},tpad=stop_mode=clone:stop_duration={hold_seconds:.6f},"
                   f"trim=end_frame={right_frames}[left];"
                   f"[1:v]{layout},trim=end_frame={right_frames}[right];"
                   f"[left][right]hstack=shortest=1[body];"
                   f"[2:v][3:v]overlay=enable='gte(t,{left_frames/FPS:.6f})'[bar];"
                   f"[bar][body]vstack=shortest=1[out]")
        result = folder / "out.mp4"
        ffmpeg("-v", "error", "-i", left, "-i", right,
               "-framerate", FPS, "-loop", 1, "-i", folder/"bar-0.png",
               "-framerate", FPS, "-loop", 1, "-i", folder/"bar-1.png",
               "-filter_complex", filters, "-map", "[out]", "-map", "1:a?",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", 17, "-pix_fmt", "yuv420p",
               "-c:a", "copy", "-movflags", "+faststart", result)
        if inspect_video(result)[0] != right_frames:
            raise ValueError("The comparison must include the complete returned video.")
        result.replace(output)
    return output


def take_generator(attempt):
    """Use the generator bound to the attempt when the run crosses providers."""
    for path in (attempt / "submission.json", attempt / "conditions.json",
                 attempt.parent.parent / "progress.json"):
        if not path.is_file():
            continue
        source = read(path)
        model = source.get("video_model") or source.get("model")
        if isinstance(model, str) and model:
            if "seedance" in model.lower():
                return model, "Seedance 2.5" if "2-5" in model else "Seedance", "seedance"
            if "h3" in model.lower():
                return model, "H3", "h3"
    return None, "H3", "h3"


def compare_take(guide, video, destination, prefix=""):
    _, name, slug = take_generator(video.parent)
    return compare_videos(guide, video, destination / f"{prefix}guide-vs-{slug}.mp4",
                          labels=((f"实际传给 {name} 的白模", f"{name} 新成片"),
                                  (f"Submitted guide for {name}", f"{name} returned video")),
                          frozen_label=("白模在 {:.2f} 秒结束，停留末帧",
                                        "Guide ends at {:.2f}s, holding last frame"))


def publish_restart_comparison(directory):
    origin = directory / "restart.json"
    if not origin.exists():
        return
    index = read(origin)["from_segment"]
    segment = directory / f"segment-{index:02d}"
    video = segment / read(segment / "accepted.json")["video"]
    guide = video.parent / read(video.parent / "conditions.json")["proxy"]
    return compare_take(guide, video, directory, prefix=f"segment-{index:02d}-")
