"""Preview a downloaded video take together with the already accepted prefix."""

import argparse
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image

from .media import FPS, ffmpeg, inspect_video
from .pipeline import read, write
from .restart import compare_take, take_generator


def _has_audio(path):
    probe = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                            "-map", "0:a:0", "-frames:a", "1", "-f", "null", "-"], capture_output=True)
    if probe.returncode and b"matches no streams" not in probe.stderr:
        raise RuntimeError(probe.stderr.decode(errors="replace")[-600:])
    return probe.returncode == 0


def join_with_source_audio(clips, output):
    if output.is_file():
        return
    with Image.open(BytesIO(ffmpeg("-v", "error", "-i", clips[0], "-frames:v", 1,
                                   "-f", "image2pipe", "-vcodec", "png", "pipe:1"))) as picture:
        w, h = picture.size
    sound = [_has_audio(path) for path in clips]
    inputs, ops, labels = [], [], []
    total = 0
    for i, path in enumerate(clips):
        inputs.extend(("-i", path))
        nframes = inspect_video(path)[0]
        if not nframes:
            raise ValueError(f"No usable video frames in {path}")
        total += nframes
        ops.append(f"[{i}:v:0]setpts=PTS-STARTPTS,fps={FPS},scale={w}:{h}:force_original_aspect_ratio=decrease,"
                   f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p[v{i}]")
        labels.append(f"[v{i}]")
        if any(sound):
            audio = (f"[{i}:a:0]aresample=48000:async=1:first_pts=0,aformat=channel_layouts=stereo,apad"
                     if sound[i] else "anullsrc=r=48000:cl=stereo")
            ops.append(f"{audio},atrim=end_sample={nframes * (48000 // FPS)},asetpts=N/SR/TB[a{i}]")
            labels.append(f"[a{i}]")
    audio_label = "[a]" if any(sound) else ""
    ops.append(f"{''.join(labels)}concat=n={len(clips)}:v=1:a={int(any(sound))}[v]{audio_label}")
    audio_output = ["-map", "[a]", "-c:a", "aac", "-b:a", "160k"] if any(sound) else ["-an"]
    with TemporaryDirectory(dir=output.parent) as temp:
        result = Path(temp) / "film.mp4"
        ffmpeg("-v", "error", *inputs, "-filter_complex", ";".join(ops), "-map", "[v]", *audio_output,
               "-c:v", "libx264", "-crf", 17, "-preset", "veryfast", "-movflags", "+faststart", result)
        if inspect_video(result)[0] != total:
            raise ValueError("The assembled preview differs in duration from its source takes.")
        result.replace(output)


def publish_attempt_preview(directory, index, attempt_number):
    directory = Path(directory).resolve()
    segment = directory / f"segment-{index:02d}"
    attempt = segment / f"attempt-{attempt_number:02d}"
    task_id = read(attempt / "submission.json").get("task_id")
    if not task_id:
        raise ValueError("The selected attempt has no generation task ID.")
    result = attempt / "video.mp4"
    guide = attempt / read(attempt / "conditions.json")["proxy"]
    if not all(file.is_file() for file in (result, guide)):
        raise ValueError("Both the submitted guide and the downloaded video are required.")
    clips = []
    for i in range(1, index):
        previous = directory / f"segment-{i:02d}"
        clips.append(previous / read(previous / "accepted.json")["video"])
    dest = attempt / "delivery"
    dest.mkdir(exist_ok=True)
    model, name, _ = take_generator(attempt)
    comparison = compare_take(guide, result, dest)
    film = dest / "film-with-original-audio.mp4"
    join_with_source_audio([*clips, result], film)
    accepted = segment / "accepted.json"
    accepted_video = (segment / read(accepted)["video"]) if accepted.exists() else None
    write(dest / "sources.json", {"task_id": task_id, "model": model, "generator": name, "segment": index, "attempt": attempt_number,
          "review_state": "accepted" if accepted_video == result else "preview",
          "kept_segments": [str(p.relative_to(directory)) for p in clips],
          "guide": str(guide.relative_to(directory)), "returned_video": str(result.relative_to(directory))})
    return comparison, film


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--segment", type=int, required=True)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    for output in publish_attempt_preview(args.run, args.segment, args.attempt):
        print(output)
