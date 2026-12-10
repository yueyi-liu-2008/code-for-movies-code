"""Run Code for Movies from a story or continue an existing run."""
import argparse
import fcntl
import getpass
import json
import os
import re
import shutil
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .agent import CodexAgent, GoogleHarnessAgent
from .appearance_db import (
    FORBIDDEN_WORLD_APPEARANCE_KEYS,
    find_forbidden_keys,
    load_run_appearance,
    normalize_legacy_world,
)
from .geometry import render_detailed
from .h3 import MODEL, H3Client
from .media import save_reference
from .opening_images import IMAGE_EFFORT, IMAGE_MODEL
from .pipeline import InvalidModelData, Movie, PipelineError, read, valid_plan, valid_world, write
from .restart import prepare_restart, publish_restart_comparison

ROOT = Path(__file__).resolve().parent.parent


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Generate a movie from one story.")
    run.add_argument("story", nargs="?")
    run.add_argument("--story-file", type=Path)
    run.add_argument("--output", type=Path)
    run.add_argument("--region", choices=("cn", "intl"), default="cn")
    run.add_argument("--provider", choices=("atlas", "minimax"), default="minimax",
                     help="Use Atlas for text, opening images and H3, or the direct MiniMax video service.")
    run.add_argument("--video-provider", "--h3-provider", dest="video_provider",
                     choices=("ark", "metaso", "shuyan", "atlas", "minimax"), default="ark",
                     help="Video generation backend (default: Volcengine Ark Seedance 2.5).")
    run.add_argument("--opening-provider", choices=("ark", "atlas", "codex"), default=None,
                     help="Opening still generator (default: Ark Seedream 5.0 Pro unless --provider atlas).")
    run.add_argument("--references", type=Path, help="Optional JSON list of seed reference metadata.")
    run.add_argument("--plan-file", type=Path, help="Use a previously approved story plan.")
    run.add_argument("--granularity", default="medium",
                     help="White-box structural silhouette granularity (low, medium, high, or numeric).")
    retake = commands.add_parser("regenerate-clip", help="Generate one H3 clip from an approved white guide.")
    retake.add_argument("--guide", type=Path, required=True, help="Approved renderer scene.json.")
    retake.add_argument("--plan", type=Path, required=True, help="Existing H3 attempt's plan.json.")
    retake.add_argument("--library", type=Path, required=True, help="Movie run or a preceding segment's accepted.json.")
    retake.add_argument("--output", type=Path, required=True, help="New job directory, or the same job on resume.")
    retake.add_argument("--video-provider", "--h3-provider", dest="video_provider",
                        choices=("ark", "metaso", "shuyan", "atlas", "minimax"), default=None,
                        help="Override the video generation backend for this retake.")
    retake.add_argument("--opening-provider", choices=("ark", "atlas", "codex"), default=None,
                        help="Override the opening image generator for this retake.")
    resume = commands.add_parser("resume", help="Continue from saved requests and world revisions.")
    resume.add_argument("directory", type=Path)
    resume.add_argument("--video-provider", "--h3-provider", dest="video_provider",
                        choices=("ark", "metaso", "shuyan", "atlas", "minimax"), default=None,
                        help="Route new video jobs to the selected provider.")
    resume.add_argument("--opening-provider", choices=("ark", "atlas", "codex"), default=None,
                        help="Route new opening images to the selected provider.")
    resume.add_argument("--ark-cast-opening", type=Path,
                        help="Use this segment's first-party Seedream opening receipt, replacing its portrait references.")
    resume.add_argument("--task-id", help="Recover an existing task ID after an uncertain submission.")
    restart = commands.add_parser("restart-from", help="Keep an accepted prefix and regenerate the rest in a new run.")
    restart.add_argument("directory", type=Path)
    restart.add_argument("--segment", type=int, required=True)
    restart.add_argument("--output", type=Path, required=True)
    restart.add_argument("--prepare-only", action="store_true", help="Prepare the independent run for later resume.")
    restart.add_argument("--video-provider", "--h3-provider", dest="video_provider",
                         choices=("ark", "metaso", "shuyan", "atlas", "minimax"), default=None,
                         help="Route restarted video jobs to the selected provider.")
    restart.add_argument("--opening-provider", choices=("ark", "atlas", "codex"), default=None,
                         help="Route restarted opening images to the selected provider.")
    render = commands.add_parser("render-world", help="Render the detailed world without substitutions.")
    render.add_argument("directory", type=Path)
    render.add_argument("--segment", type=int, required=True)
    render.add_argument("--output", type=Path, required=True)
    render.add_argument("--world", type=Path, help="Render an edited world JSON instead of the accepted snapshot.")
    rebuild = commands.add_parser("rebuild-world", help="Rebuild connected geometry from accepted footage locally.")
    rebuild.add_argument("directory", type=Path)
    rebuild.add_argument("--from-segment", type=int, default=2)
    rebuild.add_argument("--output", type=Path, required=True)
    viewer = commands.add_parser("view-world", help="Export a draggable 3D view of the saved world.")
    viewer.add_argument("directory", type=Path)
    viewer.add_argument("--output", type=Path)
    refine = commands.add_parser("refine-world", help="Add editable detail to an existing world and export a viewer.")
    refine.add_argument("directory", type=Path, help="Completed movie run.")
    refine.add_argument("--output", type=Path, required=True, help="New directory for the detailed JSON and viewer.")
    refine.add_argument("--granularity", default=None,
                        help="Override structural silhouette granularity (low, medium, high, or numeric).")
    from .eval_benchmark import add_eval_arguments, add_judge_arguments
    from .genericity_audit import add_audit_arguments
    add_eval_arguments(commands.add_parser("eval", help="Run automated benchmark evaluation."))
    add_eval_arguments(commands.add_parser("benchmark", help="Alias for eval."))
    add_judge_arguments(commands.add_parser("judge", help="Judge a generated film against a benchmark item."))
    add_audit_arguments(commands.add_parser("audit-genericity", help="Run static genericity audit on movie/."))
    add_audit_arguments(commands.add_parser("audit", help="Alias for audit-genericity."))
    return parser.parse_args(argv)


def seed_references(index, destination):
    if index is None:
        return []
    entries = read(index)
    if not isinstance(entries, list):
        raise ValueError("Seed references manifest must be a JSON list.")
    validated = []
    seen_kinds = {}
    seen_views = set()
    seen_colors = {}
    color_owners = {}
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError("Each seed reference entry must be a JSON object.")
        kind = item.get("kind")
        if kind not in ("identity", "scene"):
            raise ValueError("Seed reference kind must be identity or scene.")
        for field in ("target_id", "view", "file"):
            value = item.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Seed reference {field} must be a nonempty string.")
        target_id = item["target_id"].strip()
        view = item["view"].strip()
        file_rel = item["file"].strip()
        source_path = (index.parent / file_rel).resolve()
        if not source_path.is_file():
            raise ValueError(f"Missing seed reference image file: {file_rel}")
        if target_id in seen_kinds and seen_kinds[target_id] != kind:
            raise ValueError(f"Conflicting reference kinds for target_id {target_id!r}.")
        seen_kinds[target_id] = kind
        view_key = (target_id, view.casefold())
        if view_key in seen_views:
            raise ValueError(f"Duplicate seed reference view {view!r} for {target_id!r}.")
        seen_views.add(view_key)
        raw_color = item.get("identity_color") if "identity_color" in item else item.get("color")
        norm_color = None
        if raw_color is not None:
            if not isinstance(raw_color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", raw_color.strip()):
                raise ValueError(f"Invalid identity_color {raw_color!r} for {target_id!r}.")
            norm_color = raw_color.strip().lower()
            if norm_color in ("#ffffff", "#000000"):
                raise ValueError(f"Forbidden neutral identity_color {norm_color!r} for {target_id!r}.")
            if target_id in seen_colors and seen_colors[target_id] != norm_color:
                raise ValueError(f"Conflicting identity_color for target_id {target_id!r}.")
            if norm_color in color_owners and color_owners[norm_color] != target_id:
                raise ValueError(f"Duplicate identity_color {norm_color!r} across distinct targets.")
            seen_colors[target_id] = norm_color
            color_owners[norm_color] = target_id
        validated.append((item, kind, target_id, view, source_path, norm_color))

    refs = []
    for item, kind, target_id, view, source_path, norm_color in validated:
        ref_id = f"seed-{len(refs) + 1:02d}"
        local = destination / "refs" / f"{ref_id}.jpg"
        save_reference(source_path, local)
        record = {
            "id": ref_id,
            "kind": kind,
            "target_id": target_id,
            "view": view,
            "reason": item.get("reason", "Supplied reference"),
            "file": str(local.relative_to(destination)),
        }
        if norm_color is not None:
            record["identity_color"] = norm_color
        refs.append(record)
    return refs


def init(args):
    story = args.story
    if args.story_file:
        if story:
            raise ValueError("Provide a story or --story-file.")
        story = args.story_file.read_text(encoding="utf-8")
    if story is None and not sys.stdin.isatty():
        story = sys.stdin.read()
    if not story or not story.strip():
        raise ValueError("Provide a nonempty story.")
    from .structure_geometry import normalize_granularity
    granularity = normalize_granularity(getattr(args, "granularity", "medium"), default="medium")
    directory = args.output or ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    try:
        (directory / "story.txt").write_text(story.strip() + "\n", encoding="utf-8")
        if args.plan_file:
            write(directory / "plan.json", valid_plan(read(args.plan_file)))
        provider = getattr(args, "provider", "minimax")
        atlas = provider == "atlas"
        video_provider = getattr(args, "video_provider", None) or "ark"
        opening_provider = getattr(args, "opening_provider", None) or ("atlas" if atlas else "ark")
        if opening_provider == "ark":
            from .ark_opening import MODEL as ARK_OPENING_MODEL
            opening_model, opening_effort = ARK_OPENING_MODEL, "2048x1152"
        elif opening_provider == "atlas":
            opening_model, opening_effort = "openai/gpt-image-2", "medium"
        else:
            opening_model, opening_effort = IMAGE_MODEL, IMAGE_EFFORT
        if video_provider == "ark":
            from .ark_video import RESOLUTION as ARK_RESOLUTION, ark_video_model
            region, model, resolution = "火山方舟", ark_video_model(), ARK_RESOLUTION
        elif video_provider == "metaso":
            from .metaso_video import MODEL as METASO_MODEL, metaso_resolution
            region, model, resolution = "秘塔 Metaso", METASO_MODEL, metaso_resolution()
        elif video_provider == "shuyan":
            region, model, resolution = "海南数眼", "MiniMax-H3", "768P"
        elif video_provider == "atlas":
            region, model, resolution = "Atlas Cloud", "minimax/h3-fast", "480P"
        else:
            region, model, resolution = args.region, MODEL, "480P"
        initial_refs = seed_references(args.references, directory)
        initial_colors = {
            ref["target_id"]: ref["identity_color"]
            for ref in initial_refs
            if ref.get("identity_color")
        }
        write(directory / "progress.json", {
            "provider": provider,
            "region": region,
            "model": model,
            "resolution": resolution,
            "video_provider": video_provider,
            "video_region": region,
            "video_model": model,
            "video_resolution": resolution,
            "opening_provider": opening_provider,
            "opening_model": opening_model,
            "opening_effort": opening_effort,
            "ratio": "16:9", "audio": False, "granularity": granularity, "stage_initial_proxy": False, "segments": [],
            "initial_references": initial_refs,
            **({"initial_identity_colors": initial_colors} if initial_colors else {}),
            "report_date": datetime.now().isoformat(timespec="seconds"),
        })
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return directory


@contextmanager
def lock(directory):
    with (directory / ".run.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PipelineError(f"A process is already working in {directory}.") from None
        yield


def recover(directory, task_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", task_id):
        raise ValueError("Invalid H3 task ID.")
    journals = list(directory.glob("segment-*/attempt-*/submission.json"))
    values = [(path, read(path)) for path in journals]
    if any(value.get("task_id") == task_id for _, value in values):
        return
    matches = [path for path, data in values if data.get("state") in ("creating", "uncertain")]
    if len(matches) != 1:
        raise PipelineError("Expected exactly one attempt with an uncertain submission.")
    write(matches[0], {"state": "submitted", "task_id": task_id})


def select_video_provider(directory, progress, provider):
    if not provider or progress.get("video_provider") == provider:
        return
    for journal in sorted(directory.glob("segment-*/attempt-*/submission.json")):
        if (journal.parent.parent / "accepted.json").is_file():
            continue
        data = read(journal)
        if data.get("state") != "rejected" or data.get("task_id"):
            raise PipelineError(f"Resolve the existing H3 task before switching video providers: {journal}")
        previous = progress.get("video_provider") or progress.get("provider", "minimax")
        archive = journal.with_name(f"submission-{previous}.json")
        if not archive.exists():
            write(archive, data)
    if provider == "ark":
        from .ark_video import RESOLUTION, ark_video_model
        region, video_model, resolution = "火山方舟", ark_video_model(), RESOLUTION
    elif provider == "metaso":
        from .metaso_video import MODEL as METASO_MODEL, metaso_resolution
        region, video_model, resolution = "秘塔 Metaso", METASO_MODEL, metaso_resolution()
    elif provider == "shuyan":
        region, video_model, resolution = "海南数眼", "MiniMax-H3", "768P"
    elif provider == "atlas":
        region, video_model, resolution = "Atlas Cloud", "minimax/h3-fast", "480P"
    else:
        region, video_model, resolution = progress.get("region", "cn"), MODEL, "480P"
    progress.update(video_provider=provider, video_region=region, video_model=video_model,
                    video_resolution=resolution)
    write(directory / "progress.json", progress)


def select_opening_provider(directory, progress, opening_provider):
    if not opening_provider or progress.get("opening_provider") == opening_provider:
        return
    if opening_provider == "ark":
        from .ark_opening import MODEL as ARK_OPENING_MODEL
        opening_model, opening_effort = ARK_OPENING_MODEL, "2048x1152"
    elif opening_provider == "atlas":
        opening_model, opening_effort = "openai/gpt-image-2", "medium"
    else:
        opening_model, opening_effort = IMAGE_MODEL, IMAGE_EFFORT
    progress.update(opening_provider=opening_provider, opening_model=opening_model,
                    opening_effort=opening_effort)
    write(directory / "progress.json", progress)


def report(directory, failure=None):
    progress = read(directory / "progress.json")
    audio = "保留接受原片音轨" if progress.get("audio_policy") == "preserve_accepted_tracks" else "交付无声"
    lines = ["# Code for Movies 实验记录", "",
             f"- 运行目录 `{directory}`",
             f"- 创建时间 {progress['report_date']}",
             "- 白模建模与审片 Neon Gemini 4 (low) · Google Harness",
             f"- 视频 {progress['region']} · {progress['model']} · {progress['resolution']} · 16:9 · {audio}"]
    if progress.get("video_provider"):
        lines.append(f"- 后续视频提交 {progress['video_region']} · {progress['video_model']} · {progress['video_resolution']}")
    origin = directory / "restart.json"
    if origin.is_file():
        restart = read(origin)
        lines.append(f"- 从片段 {restart['from_segment']} 重新生成。此前 {len(restart['preserved_videos'])} 段"
                     f"沿用 `{restart['source']}` 的已接受成片和参考库。")
    usage_path = directory / "agent-usage.jsonl"
    if usage_path.is_file():
        totals = {}
        planners = set()
        missing = 0
        for row in usage_path.read_text(encoding="utf-8").splitlines():
            request = json.loads(row)
            if request.get("stage") == "story-plan" and request.get("model"):
                planners.add(request["model"])
            usage = request.get("usage") or {}
            if usage.get("total_tokens") is None:
                missing += 1
            else:
                stage = request["stage"]
                totals[stage] = totals.get(stage, 0) + usage["total_tokens"]
        if planners:
            lines.append(f"- 故事拆镜请求模型 {'、'.join(sorted(planners))}")
        lines.append(f"- Google Harness 各子系统已计量 {sum(totals.values()):,} token。")
        lines.extend(f"  - {stage} · {total:,} token" for stage, total in totals.items())
        if missing:
            lines.append(f"- 另有 {missing} 次请求未取得服务端用量。")
    if progress.get("opening_model"):
        opening_label = "Seedream" if str(progress["opening_model"]).startswith("doubao-seedream-") else "GPT Image"
        lines.append(f"- 首帧生图 {progress['opening_model']} · {progress['opening_effort']} · {opening_label}")
    for segment in progress["segments"]:
        grade = segment["grade"]
        entry = {"opening": "开场", "continue": "同镜头顺接", "cut": "切镜"}.get(segment.get("entry_transition"))
        label = f"（{entry}）" if entry else ""
        errors = "，".join(f"{item['error_seconds']:+.3f}s" for item in grade["cut_errors"]) or "无配对切点"
        alignment = {"matched": "与白模相符", "mismatch": "与白模有偏差", "unverifiable": "无足够画面依据核验"}.get(
            grade.get("spatial_alignment"))
        lines.append(f"- 片段 {segment['segment']}{label}采用第 {segment['attempt']} 版"
                     f"。计划切点帧 {grade['expected_cuts']}，观察切点帧 {grade['observed_cuts']}"
                     f"。切点偏差 {errors}。审片{'通过' if grade['pass'] else '未通过'}。"
                     + (f"空间关系{alignment}。" if alignment else ""))
    if progress["segments"]:
        first_passes = sum(segment["attempt"] == 1 for segment in progress["segments"])
        lines.append(f"- 一次生成后采用 {first_passes}/{len(progress['segments'])} 段。")
    for journal in sorted(directory.glob("segment-*/attempt-*/submission.json")):
        value = read(journal)
        actual = journal.parent / "video.mp4"
        task = value.get("task_id", "尚无任务 ID")
        state = "已下载" if actual.exists() else value["state"]
        lines.append(f"- {journal.parent.parent.name}/{journal.parent.name} · {task} · {state}")
    if progress.get("film"):
        lines.append(f"- 成片 `{directory / progress['film']}`")
    if failure:
        lines.append(f"- 当前状态 {failure}")
    target = directory / f"code-for-movies-experiment-{directory.name}.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def render_world(args):
    home = args.directory / f"segment-{args.segment:02d}"
    accepted = read(home / "accepted.json")
    attempt = home / f"attempt-{accepted['attempt']:02d}"
    plan = read(attempt / "plan.json")
    review_path = attempt / "review.json"
    if args.segment == 1 and review_path.is_file():
        plan = read(review_path).get("observed_camera_plan", plan)
    raw_world = read(args.world) if args.world else accepted["world"]
    appearance = load_run_appearance(args.directory, world=raw_world)
    world, _ = normalize_legacy_world(raw_world)
    valid_world(world, connected=bool(world.get("connections")), strict_pure=True)
    scenes = {scene["id"] for scene in world["scenes"]}
    entities = {entity["id"] for entity in world["entities"]}
    if any(shot["scene_id"] not in scenes for shot in plan["shots"]):
        raise PipelineError("The accepted model does not contain all scenes in that segment.")
    for shot in plan["shots"]:
        shot["tracks"] = [track for track in shot["tracks"] if track["entity_id"] in entities]
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=False)
    print(render_detailed(world, plan, target, appearance=appearance))


def main():
    args = options()
    try:
        if args.command in ("audit-genericity", "audit"):
            from .genericity_audit import run_audit_cli
            return run_audit_cli(args)
        if args.command in ("eval", "benchmark"):
            from .eval_benchmark import run_eval_cli
            return run_eval_cli(args)
        if args.command == "judge":
            from .eval_benchmark import run_judge_cli
            return run_judge_cli(args)
        if args.command == "refine-world":
            from .structure_geometry import normalize_granularity, refine_structures
            from .viewer import export_world_viewer
            from .pipeline import valid_world
            source, output = args.directory.resolve(), args.output.resolve()
            plan_path, path = source / "plan.json", source / "references.json"
            raw_world = read(source / "world.json")
            if (source / "appearance.json").is_file() and find_forbidden_keys(raw_world, FORBIDDEN_WORLD_APPEARANCE_KEYS):
                raise InvalidModelData("Pure-geometry world.json must not contain appearance keys.")
            plan_data = read(plan_path) if plan_path.is_file() else {}
            identities = plan_data.get("identities", [])
            references = read(path) if path.is_file() else []
            app_db = load_run_appearance(source, world=raw_world, plan=plan_data, references=references)
            pure_world, _ = normalize_legacy_world(raw_world, identities=identities, references=references)
            target_granularity = (
                normalize_granularity(args.granularity)
                if getattr(args, "granularity", None) is not None
                else None
            )
            if pure_world.get("granularity") is not None:
                pure_world["granularity"] = normalize_granularity(pure_world["granularity"])
            for ent in pure_world.get("entities", ()):
                if ent.get("granularity") is not None:
                    ent["granularity"] = normalize_granularity(ent["granularity"])
            world = refine_structures(pure_world, granularity=target_granularity)
            connected = bool(world.get("connections")) or ("connections" in world and len(world.get("scenes", ())) > 1)
            valid_world(world, connected=connected, strict_pure=True)
            output.mkdir(parents=True, exist_ok=False)
            write(output / "world.json", world)
            write(output / "appearance.json", app_db)
            print(export_world_viewer(source, output / "white-model-viewer.html", world=world, appearance=app_db))
            return 0
        if args.command == "view-world":
            from .viewer import export_world_viewer
            output = args.output or args.directory / "white-model-viewer.html"
            print(export_world_viewer(args.directory, output))
            return 0
        if args.command == "render-world":
            render_world(args)
            return 0
        if args.command == "rebuild-world":
            from .rebuild import rebuild_world
            source, output = args.directory.resolve(), args.output.resolve()
            if source == output or source in output.parents or output in source.parents:
                raise PipelineError("Choose a separate rebuild directory outside the source run.")
            output.mkdir(parents=True, exist_ok=True)
            with lock(output):
                agent_cls = CodexAgent if CodexAgent is not GoogleHarnessAgent else GoogleHarnessAgent
                agent = agent_cls(metrics_path=output / "agent-usage.jsonl")
                print(rebuild_world(source, output, agent, from_segment=args.from_segment))
            return 0
        if not shutil.which("ffmpeg"):
            raise PipelineError("FFmpeg is required and was not found on PATH.")
        if args.command == "restart-from":
            directory = prepare_restart(args.directory, args.output, args.segment)
            if args.prepare_only:
                print(directory, flush=True)
                return 0
        elif args.command == "regenerate-clip":
            directory = args.output.resolve()
            directory.mkdir(parents=True, exist_ok=True)
        else:
            directory = init(args) if args.command == "run" else args.directory.resolve()
        print(f"运行目录 {directory}", flush=True)
        with lock(directory):
            if args.command == "regenerate-clip":
                from .retake import prepare_retake
                prepare_retake(directory, args.guide, args.plan, args.library)
            failure = None
            try:
                if args.command == "resume" and args.task_id:
                    recover(directory, args.task_id)
                progress = read(directory / "progress.json")
                select_video_provider(directory, progress, getattr(args, "video_provider", None))
                select_opening_provider(directory, progress, getattr(args, "opening_provider", None))
                cast_receipt = getattr(args, "ark_cast_opening", None)
                if cast_receipt is not None:
                    path = cast_receipt.resolve(strict=True)
                    segment_dir = path.parent.parent.parent
                    if (progress.get("video_provider") != "ark" or segment_dir.parent != directory or
                            not re.fullmatch(r"segment-\d+", segment_dir.name) or
                            not re.fullmatch(r"attempt-\d+", path.parent.parent.name)):
                        raise ValueError("Select the Seedream opening receipt from this run's target Ark segment.")
                    journal = path.parent.parent / "submission.json"
                    if journal.exists() and read(journal).get("state") != "rejected":
                        raise PipelineError("A submitted task already has fixed references.")
                    progress.setdefault("ark_cast_openings", {})[segment_dir.name] = str(path.relative_to(directory))
                    write(directory / "progress.json", progress)
                if (directory / "retake.json").is_file() and (directory / "segment-02/accepted.json").is_file():
                    from .retake import run_retake
                    print(f"成片 {run_retake(Movie(directory, None, None))}", flush=True)
                    return 0
                if progress.get("film") and (directory / progress["film"]).is_file():
                    publish_restart_comparison(directory)
                    print(f"成片 {directory / progress['film']}", flush=True)
                    return 0
                video_provider = progress.get("video_provider") or progress.get("provider", "minimax")
                opening_provider = progress.get("opening_provider")
                if not opening_provider:
                    if progress.get("provider") == "atlas" and video_provider != "ark":
                        opening_provider = "atlas"
                    elif video_provider == "ark":
                        opening_provider = "ark"
                    elif shutil.which(os.environ.get("CODEX_BIN", "codex")):
                        opening_provider = "codex"
                    else:
                        opening_provider = "ark"

                atlas_client_key = None
                if opening_provider == "atlas" or video_provider == "atlas":
                    from .atlas_cloud import atlas_key
                    atlas_client_key = atlas_key()

                if opening_provider == "ark":
                    from .ark_opening import ArkOpeningImages
                    images = ArkOpeningImages()
                elif opening_provider == "atlas":
                    from .atlas_images import AtlasImages
                    images = AtlasImages(api_key=atlas_client_key)
                else:
                    images = None

                if video_provider == "ark":
                    from .ark_video import ArkVideoClient
                    from .video_upload import resolve_video_url
                    service = ArkVideoClient(video_resolver=resolve_video_url)
                elif video_provider == "metaso":
                    from .metaso_video import MetasoH3Client
                    service = MetasoH3Client()
                elif video_provider == "shuyan":
                    from .shuyan_video import ShuyanH3Client
                    service = ShuyanH3Client()
                elif video_provider == "atlas":
                    from .atlas_video import AtlasH3Client
                    service = AtlasH3Client(api_key=atlas_client_key)
                else:
                    if not os.environ.get("MINIMAX_API_KEY"):
                        if not sys.stdin.isatty():
                            raise PipelineError("Set MINIMAX_API_KEY before starting or resuming a run.")
                        os.environ["MINIMAX_API_KEY"] = getpass.getpass("MiniMax API Key: ")
                    service = H3Client(region=progress.get("region", "cn"), model=progress.get("model", MODEL))
                agent_cls = CodexAgent if CodexAgent is not GoogleHarnessAgent else GoogleHarnessAgent
                agent = agent_cls(metrics_path=directory / "agent-usage.jsonl",
                                  min_clip_seconds=getattr(service, "min_clip_seconds", 4))
                movie = Movie(directory, agent, service, image_generator=images)
                if (directory / "retake.json").exists():
                    from .retake import run_retake
                    film = run_retake(movie)
                else:
                    film = movie.run()
                    publish_restart_comparison(directory)
                print(f"成片 {film}", flush=True)
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                failure = str(exc)
                raise
            except KeyboardInterrupt:
                failure = "已中断，可续跑"
                raise
            finally:
                print(f"实验记录 {report(directory, failure)}", flush=True)
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        print(f"流程暂停：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
