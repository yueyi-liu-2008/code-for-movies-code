"""Render one accepted guide and run the normal opening, H3, visual review and world feedback."""

import copy
import filecmp
from datetime import datetime
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .appearance_db import build_appearance_db, load_run_appearance, normalize_legacy_world
from .geometry import discard_simulation
from .h3 import MODEL
from .media import FPS
from .opening_images import IMAGE_EFFORT, IMAGE_MODEL
from .people import appearance_library
from .pipeline import PipelineError, normalize_prep, read, valid_world, validate_retrieval_output, write


def _merged_plan(guide, source):
    duration = source["duration"]
    if guide["fps"] != FPS or guide["frames"] != duration * FPS:
        raise ValueError("Approved guide and H3 plan must have the same duration and frame rate.")
    if [(s["start_frame"], s["scene_id"]) for s in guide["shots"]] != [
            (s["start_frame"], s["scene_id"]) for s in source["shots"]]:
        raise ValueError("Approved guide and H3 plan must have the same shots, cuts and scene IDs.")
    plan = copy.deepcopy(source)
    plan["setup"] = {"scenes": [], "entities": []}
    if "connections" in guide["world"]:
        plan["setup"]["connections"] = []
    plan["references"] = []
    opening = plan.setdefault("opening_frame", {"description": plan["shots"][0]["description"]})
    opening["reference_ids"] = []
    for shot, rendered in zip(plan["shots"], guide["shots"]):
        actions = {t["entity_id"]: t.get("action", "") for t in shot["tracks"]}
        shot["camera"] = copy.deepcopy(rendered["camera"])
        shot["tracks"] = [{**copy.deepcopy(t), "action": actions.get(t["entity_id"]) or t.get("action", "")}
                          for t in rendered["tracks"]]
        if "identity_ids" in rendered:
            shot["identity_ids"] = list(rendered["identity_ids"])
    return plan


def prepare_retake(directory, guide_path, plan_path, library_path):
    """Snapshot the approved inputs once. A repeated command continues the same output."""
    marker = directory / "retake.json"
    inputs = {"guide": str(guide_path.resolve()), "plan": str(plan_path.resolve()), "library": str(library_path.resolve())}
    if marker.exists():
        if read(marker)["inputs"] != inputs:
            raise PipelineError("This output belongs to a different approved-clip job.")
        return
    if any(p.name not in (".run.lock", ".retake-inputs.json") for p in directory.iterdir()):
        pending = directory / ".retake-inputs.json"
        if not pending.is_file() or read(pending) != inputs:
            raise PipelineError("Choose a fresh output directory for the approved-clip job.")
    pending = directory / ".retake-inputs.json"
    if pending.is_file() and read(pending) != inputs:
        raise PipelineError("This directory is preparing a different approved-clip job.")
    write(pending, inputs)

    library = library_path.resolve()
    snapshot = None
    if library.is_file():
        if library.name != "accepted.json" or not library.parent.name.startswith("segment-"):
            raise ValueError("The library must be a movie directory or a segment's accepted.json.")
        snapshot = read(library)
        library = library.parent.parent
    source_plan = read(library / "plan.json")
    identities = source_plan.get("identities", [])
    existing = read(library / "progress.json") if (library / "progress.json").exists() else {}
    provider = existing.get("provider", "atlas" if existing else "minimax")
    if provider not in ("atlas", "minimax"):
        raise ValueError(f"Unknown movie provider {provider!r}")
    atlas = provider == "atlas"
    video_provider = existing.get("video_provider") or ("atlas" if atlas else "ark")
    if video_provider == "ark":
        from .ark_video import MODEL as ark_model, RESOLUTION as ark_resolution
        video_region = existing.get("video_region", "火山方舟")
        video_model = existing.get("video_model", ark_model)
        video_resolution = existing.get("video_resolution", ark_resolution)
    elif video_provider == "metaso":
        from .metaso_video import MODEL as metaso_model, metaso_resolution
        video_region = existing.get("video_region", "秘塔 Metaso")
        video_model = existing.get("video_model", metaso_model)
        video_resolution = existing.get("video_resolution", metaso_resolution())
    elif video_provider == "shuyan":
        video_region = existing.get("video_region", "海南数眼")
        video_model = existing.get("video_model", "MiniMax-H3")
        video_resolution = existing.get("video_resolution", "768P")
    elif video_provider == "atlas":
        video_region = existing.get("video_region", "Atlas Cloud")
        video_model = existing.get("video_model", "minimax/h3-fast")
        video_resolution = existing.get("video_resolution", "480P")
    else:
        video_region = existing.get("video_region", existing.get("region", "cn"))
        video_model = existing.get("video_model", MODEL)
        video_resolution = existing.get("video_resolution", "480P")
    opening_provider = existing.get("opening_provider") or ("atlas" if atlas and video_provider != "ark" else "ark")
    if opening_provider == "ark":
        from .ark_opening import MODEL as ark_opening_model
        opening_model = existing.get("opening_model", ark_opening_model)
        opening_effort = existing.get("opening_effort", "2048x1152")
    elif opening_provider == "atlas":
        opening_model = existing.get("opening_model", "openai/gpt-image-2")
        opening_effort = existing.get("opening_effort", "medium")
    else:
        opening_model = existing.get("opening_model", IMAGE_MODEL)
        opening_effort = existing.get("opening_effort", IMAGE_EFFORT)
    guide = read(guide_path)
    pure_world, _ = normalize_legacy_world(guide["world"], identities=identities)
    world = valid_world(pure_world, connected="connections" in pure_world, strict_pure=True)
    plan = _merged_plan(guide, read(plan_path))
    normalize_prep(copy.deepcopy(plan), plan, world, [], False, identities=identities, connected="connections" in world)
    refs = snapshot["references"] if snapshot is not None else read(library / "references.json")
    originals = []
    for i, ref in enumerate(refs):
        source = (library / ref["file"]).resolve(strict=True)
        local = Path("library-refs") / f"{i:04d}{source.suffix.lower()}"
        (directory / local).parent.mkdir(exist_ok=True)
        shutil.copyfile(source, directory / local)
        imported = {**ref, "id": f"library-{ref['id']}", "library_reference_id": ref["id"],
                    "library_file": ref["file"], "file": str(local)}
        if ref.get("source"):
            imported["source"] = str((library / ref["source"]).resolve())
        originals.append(imported)
    source_history = {}
    if snapshot is not None:
        subjects = snapshot.get("people", []) + snapshot.get("props", [])
    elif (library / "people.json").exists():
        subjects = read(library / "people.json")
    else:
        app_lib = load_run_appearance(library, plan=source_plan)
        subjects = list(app_lib.get("identities", {}).values())
    for item in subjects:
        source_history[item["id"]] = list(item.get("dynamic_scenes", []))
    source_appearance = load_run_appearance(library, world=guide["world"], plan=source_plan, references=originals, people=subjects)
    write(directory / "appearance.json", source_appearance)
    story = (library / "story.txt").read_text(encoding="utf-8")
    (directory / "story.txt").write_text(story, encoding="utf-8")
    write(directory / "plan.json", source_plan)
    write(directory / "progress.json", {
        "provider": provider,
        "region": video_region if video_provider == "ark" else ("Atlas Cloud" if atlas else existing.get("region", "cn")),
        "model": video_model if video_provider == "ark" else ("minimax/h3-fast" if atlas else MODEL),
        "resolution": video_resolution if video_provider == "ark" else "480P",
        "video_provider": video_provider,
        "video_region": video_region,
        "video_model": video_model,
        "video_resolution": video_resolution,
        "opening_provider": opening_provider,
        "opening_model": opening_model,
        "opening_effort": opening_effort,
        "ratio": "16:9",
        "audio_policy": "preserve_accepted_tracks",
        "segments": [],
        "report_date": datetime.now().isoformat(timespec="seconds"),
    })
    write(marker, {"inputs": inputs, "world": world, "plan": plan, "identities": identities,
                   "references": originals, "identity_history": source_history})
    pending.unlink(missing_ok=True)


def run_retake(movie):
    directory = movie.directory
    job = read(directory / "retake.json")
    home = directory / "segment-02"
    home.mkdir(exist_ok=True)
    accepted = home / "accepted.json"
    if not accepted.is_file():
        plan, refs, world, identities = job["plan"], job["references"], job["world"], job["identities"]
        approved = home / "approved-plan.json"
        if approved.is_file():
            plan = read(approved)
        else:
            retrieval = validate_retrieval_output(
                movie.agent.retrieve(directory, refs, plan, world, identities, home / "retrieval",
                                     transition="cut", purpose="prepare")
            )
            plan["references"] = retrieval["video"]
            plan["opening_frame"]["reference_ids"] = [ref["reference_id"] for ref in retrieval["opening"]]
            write(approved, plan)
        result = movie.generate_segment(2, plan, home, world, refs, transition="cut", prior_frame=None,
                                        identities=identities, identity_history=job["identity_history"],
                                        approved_plan=plan, max_attempts=1)
        write(accepted, result)
    else:
        result = read(accepted)
    discard_simulation(home / f"attempt-{result['attempt']:02d}")
    clip = home / result["video"]
    film = directory / "film.mp4"
    if not film.is_file() or not filecmp.cmp(clip, film, shallow=False):
        with TemporaryDirectory(dir=directory) as temp:
            published = Path(temp) / "film.mp4"
            shutil.copyfile(clip, published)
            published.replace(film)
    pure_world, _ = normalize_legacy_world(result["world"], identities=job["identities"], references=result["references"])
    valid_world(pure_world, connected="connections" in pure_world, strict_pure=True)
    write(directory / "world.json", pure_world)
    write(directory / "references.json", result["references"])
    history = job["identity_history"]
    for subject in result["people"] + result["props"]:
        history.setdefault(subject["id"], []).extend({**s, "clip": str(clip.relative_to(directory))}
                                                    for s in subject["dynamic_scenes"])
    existing_appearance = (
        load_run_appearance(
            directory,
            world=pure_world,
            plan={"identities": job["identities"]},
            references=result["references"],
        )
        if (directory / "appearance.json").is_file()
        else None
    )
    app_db = build_appearance_db(
        pure_world,
        result["references"],
        history,
        job["identities"],
        existing=existing_appearance,
    )
    write(directory / "appearance.json", app_db)
    write(directory / "people.json", appearance_library(pure_world, result["references"], history, job["identities"], appearance=app_db))
    movie.progress.pop("audio", None)
    movie.progress.update(film=film.name, audio_policy="preserve_accepted_tracks", segments=[{"segment": 2, "entry_transition": "cut",
                          "attempt": result["attempt"], "grade": result["grade"], "video": str(clip.relative_to(directory))}])
    write(movie.progress_path, movie.progress)
    return film
