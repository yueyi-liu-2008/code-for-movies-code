"""Automated benchmark runner, check_cuts integration, and independent multimodal judge."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable

from PIL import Image, ImageDraw

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from movie.agent import (
    MODEL,
    REASONING_EFFORT,
    GoogleHarnessAgent,
    InvalidStructuredOutput,
    _validate,
)
from movie.genericity_audit import discover_benchmark_dir
from movie.media import FPS, extract, inspect_video
from movie.pipeline import InvalidModelData, PipelineError, read, write
from movie.structure_geometry import normalize_granularity

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMAS_DIR = Path(__file__).resolve().parent / "schemas"
VALID_TRACKS = frozenset({"A_occlusion", "B_cut", "C_world", "D_time", "E_composite"})
REQUIRED_ITEM_FIELDS = ("id", "track", "duration", "cut_times", "prompt", "must", "hard_fail", "judge_focus")
VALID_JUDGE_RESULTS = frozenset({"PASS", "FAIL", "UNCLEAR"})

_TRACK_SECTION_TITLES = {
    "A_occlusion": "遮挡轨专用附加指令",
    "B_cut": "切镜轨专用附加指令",
    "C_world": "世界轨专用附加指令",
    "D_time": "跨时间轨专用附加指令",
}


def _reject_constant(constant: str) -> None:
    raise ValueError(f"Nonfinite JSON number: {constant}")


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def resolve_benchmark_paths(
    *,
    benchmark_dir: Path | str | None = None,
    items_path: Path | str | None = None,
) -> tuple[Path | None, Path]:
    """Resolve (benchmark_dir, items_jsonl_path) without hardcoding benchmark directory names."""
    resolved_bench = discover_benchmark_dir(benchmark_dir, items_path)
    if items_path is not None:
        resolved_items = Path(items_path).expanduser().resolve()
    elif resolved_bench is not None:
        resolved_items = (resolved_bench / "eval" / "items.jsonl").resolve()
    else:
        raise FileNotFoundError(
            "Unable to locate benchmark directory; pass --benchmark-dir or --items "
            "(or set CODE_MOVIES_BENCHMARK_DIR)."
        )
    if resolved_bench is None:
        candidate = resolved_items.parent.parent
        if candidate.is_dir():
            resolved_bench = candidate
    return resolved_bench, resolved_items


def parse_item_ids(raw_ids: list[str] | str | None) -> list[str] | None:
    if raw_ids is None:
        return None
    if isinstance(raw_ids, str):
        parts = [raw_ids]
    else:
        parts = list(raw_ids)
    tokens: list[str] = []
    seen: set[str] = set()
    for part in parts:
        for item_id in str(part).split(","):
            clean = item_id.strip()
            if clean and clean not in seen:
                seen.add(clean)
                tokens.append(clean)
    if not tokens:
        raise ValueError("--ids must specify at least one non-empty item ID.")
    return tokens


def _validate_item_id(item_id: Any, *, context: str = "Benchmark item") -> str:
    if not isinstance(item_id, str) or not item_id.strip():
        raise InvalidModelData(f"{context} has invalid id.")
    if item_id != item_id.strip():
        raise InvalidModelData(f"{context} id {item_id!r} must not have leading or trailing whitespace.")
    if (
        "\x00" in item_id
        or "/" in item_id
        or "\\" in item_id
        or ".." in item_id
        or item_id == "."
        or Path(item_id).is_absolute()
        or Path(item_id).name != item_id
    ):
        raise InvalidModelData(f"{context} id {item_id!r} contains unsafe path characters.")
    return item_id


def _safe_item_dir(out_root: Path, item_id: str) -> Path:
    clean_id = _validate_item_id(item_id, context="Benchmark item")
    root_resolved = out_root.expanduser().resolve()
    item_dir = (root_resolved / clean_id).resolve()
    if item_dir.parent != root_resolved:
        raise InvalidModelData(f"Benchmark item id {item_id!r} escapes output directory {root_resolved}.")
    return item_dir


def load_benchmark_items(items_path: Path | str, *, ids: list[str] | str | None = None) -> list[dict[str, Any]]:
    """Load and strictly validate benchmark items.jsonl."""
    path = Path(items_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark items file not found: {path}")

    raw_text = path.read_text(encoding="utf-8")
    non_blank = [(idx, ln) for idx, ln in enumerate(raw_text.splitlines(), start=1) if ln.strip()]
    if not non_blank:
        raise InvalidModelData(f"Benchmark items file is empty: {path}")

    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for lineno, line in non_blank:
        try:
            row = json.loads(line, parse_constant=_reject_constant)
        except ValueError as exc:
            raise InvalidModelData(f"Malformed JSON in {path} line {lineno}: {exc}") from exc
        if not isinstance(row, dict):
            raise InvalidModelData(f"Benchmark row at {path}:{lineno} must be a JSON object.")

        missing = [field for field in REQUIRED_ITEM_FIELDS if field not in row]
        if missing:
            raise InvalidModelData(f"Benchmark row at {path}:{lineno} missing fields: {', '.join(missing)}")

        item_id = _validate_item_id(row["id"], context=f"Benchmark row at {path}:{lineno}")
        if item_id in seen_ids:
            raise InvalidModelData(f"Duplicate benchmark item id {item_id!r} in {path}.")
        seen_ids.add(item_id)

        track = row["track"]
        if not isinstance(track, str) or track not in VALID_TRACKS:
            raise InvalidModelData(f"Benchmark item {item_id!r} has invalid track {track!r}.")

        duration = row["duration"]
        if not _is_finite_number(duration) or float(duration) <= 0:
            raise InvalidModelData(f"Benchmark item {item_id!r} duration must be > 0.")

        cut_times = row["cut_times"]
        if not isinstance(cut_times, list) or any(not _is_finite_number(t) or float(t) < 0 for t in cut_times):
            raise InvalidModelData(f"Benchmark item {item_id!r} cut_times must be a list of non-negative numbers.")

        for text_field in ("prompt", "judge_focus"):
            val = row[text_field]
            if not isinstance(val, str) or not val.strip():
                raise InvalidModelData(f"Benchmark item {item_id!r} field {text_field!r} must be a non-empty string.")

        for list_field in ("must", "hard_fail"):
            val = row[list_field]
            if (
                not isinstance(val, list)
                or not val
                or any(not isinstance(entry, str) or not entry.strip() for entry in val)
            ):
                raise InvalidModelData(
                    f"Benchmark item {item_id!r} field {list_field!r} must be a non-empty list of strings."
                )

        if "segments" in row:
            segs = row["segments"]
            if not isinstance(segs, list) or not segs:
                raise InvalidModelData(f"Benchmark item {item_id!r} segments must be a non-empty list when present.")
            for seg_idx, seg in enumerate(segs):
                if not isinstance(seg, dict):
                    raise InvalidModelData(f"Benchmark item {item_id!r} segment {seg_idx} must be an object.")
                if not _is_finite_number(seg.get("duration")) or float(seg["duration"]) <= 0:
                    raise InvalidModelData(f"Benchmark item {item_id!r} segment {seg_idx} has invalid duration.")
                seg_cuts = seg.get("cut_times", [])
                if not isinstance(seg_cuts, list) or any(not _is_finite_number(t) or float(t) < 0 for t in seg_cuts):
                    raise InvalidModelData(f"Benchmark item {item_id!r} segment {seg_idx} has invalid cut_times.")

        if "occlusion_windows" in row:
            windows = row["occlusion_windows"]
            if not isinstance(windows, list):
                raise InvalidModelData(f"Benchmark item {item_id!r} occlusion_windows must be a list.")
            segs = row.get("segments") if isinstance(row.get("segments"), list) else []
            for win_idx, win in enumerate(windows):
                if not isinstance(win, list):
                    raise InvalidModelData(
                        f"Benchmark item {item_id!r} occlusion_windows[{win_idx}] must be a list."
                    )
                if len(win) == 4:
                    seg_idx = win[0]
                    if not isinstance(seg_idx, int) or isinstance(seg_idx, bool) or not (0 <= seg_idx < len(segs)):
                        raise InvalidModelData(
                            f"Benchmark item {item_id!r} occlusion_windows[{win_idx}] has invalid segment index {seg_idx!r}."
                        )
                    if (
                        not _is_finite_number(win[1])
                        or not _is_finite_number(win[2])
                        or float(win[1]) < 0
                        or float(win[2]) < float(win[1])
                    ):
                        raise InvalidModelData(
                            f"Benchmark item {item_id!r} occlusion_windows[{win_idx}] has invalid time bounds."
                        )
                elif len(win) in (2, 3):
                    if (
                        not _is_finite_number(win[0])
                        or not _is_finite_number(win[1])
                        or float(win[0]) < 0
                        or float(win[1]) < float(win[0])
                    ):
                        raise InvalidModelData(
                            f"Benchmark item {item_id!r} occlusion_windows[{win_idx}] has invalid time bounds."
                        )
                else:
                    raise InvalidModelData(
                        f"Benchmark item {item_id!r} occlusion_windows[{win_idx}] must have 2, 3, or 4 elements."
                    )

        items.append(row)

    requested = parse_item_ids(ids)
    if requested is not None:
        by_id = {item["id"]: item for item in items}
        unknown = [item_id for item_id in requested if item_id not in by_id]
        if unknown:
            raise ValueError(f"Unknown benchmark item ID(s): {', '.join(unknown)}")
        return [by_id[item_id] for item_id in requested]

    return items


def _dedup_sorted_times(times: list[float], tol: float = 1e-3) -> list[float]:
    ordered = sorted(round(float(t), 4) for t in times if _is_finite_number(t) and float(t) >= 0)
    result: list[float] = []
    for t in ordered:
        if not result or abs(t - result[-1]) > tol:
            result.append(t)
    return result


def compute_expected_cuts(
    item: dict[str, Any],
    *,
    run_dir: Path | None = None,
    include_segment_boundaries: bool = False,
) -> list[float]:
    """Compute absolute expected cut timestamps (seconds) for full-film check_cuts."""
    timeline = item.get("timeline") if isinstance(item.get("timeline"), dict) else {}
    cuts_meta = timeline.get("cuts")
    if isinstance(cuts_meta, list):
        expected = [float(entry["absolute_seconds"]) for entry in cuts_meta if "absolute_seconds" in entry]
    elif isinstance(item.get("segments"), list) and item["segments"]:
        expected = []
        offset = 0.0
        for seg in item["segments"]:
            for t in seg.get("cut_times", []):
                expected.append(offset + float(t))
            offset += float(seg["duration"])
    else:
        expected = [float(t) for t in item.get("cut_times", [])]

    segments = item.get("segments") if isinstance(item.get("segments"), list) else []
    if include_segment_boundaries and len(segments) > 1:
        cut_boundaries: set[int] | None = None
        if run_dir is not None and (run_dir / "progress.json").is_file():
            try:
                progress = read(run_dir / "progress.json")
                seg_rows = progress.get("segments") if isinstance(progress.get("segments"), list) else []
                if seg_rows:
                    cut_boundaries = {
                        int(row["segment"])
                        for row in seg_rows
                        if int(row.get("segment", 0)) >= 2 and row.get("entry_transition") == "cut"
                    }
            except (OSError, ValueError, TypeError):
                cut_boundaries = None

        offset = 0.0
        for seg_idx, seg in enumerate(segments, start=1):
            if seg_idx >= 2:
                if cut_boundaries is None or seg_idx in cut_boundaries:
                    expected.append(offset)
            offset += float(seg["duration"])

    return _dedup_sorted_times(expected)


def run_check_cuts(
    video_path: Path | str,
    expected_seconds: list[float],
    *,
    check_cuts_path: Path | str | None = None,
    benchmark_dir: Path | str | None = None,
    timeout: int = 120,
) -> dict[str, Any]:
    """Invoke tools/check_cuts.py using --expect (safe for 0-cut and multi-segment films)."""
    video = Path(video_path).expanduser().resolve()
    if not video.is_file() or video.stat().st_size <= 0:
        raise RuntimeError(f"Video file missing or empty: {video}")

    if check_cuts_path is not None:
        tool = Path(check_cuts_path).expanduser().resolve()
    elif benchmark_dir is not None:
        tool = (Path(benchmark_dir).expanduser().resolve() / "tools" / "check_cuts.py").resolve()
    else:
        resolved_bench = discover_benchmark_dir()
        if resolved_bench is None:
            raise FileNotFoundError("Cannot locate tools/check_cuts.py without --benchmark-dir.")
        tool = (resolved_bench / "tools" / "check_cuts.py").resolve()
    if not tool.is_file():
        raise FileNotFoundError(f"check_cuts.py not found: {tool}")

    # Passing --expect "" causes check_cuts.py to exit 2; passing "," checks 0 expected cuts cleanly.
    expect_arg = "," if not expected_seconds else ",".join(f"{float(t):.3f}" for t in expected_seconds)
    cmd = [sys.executable, str(tool), str(video), "--expect", expect_arg, "--json"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"check_cuts.py timed out after {timeout}s on {video}") from exc

    if proc.returncode not in (0, 1):
        detail = (proc.stderr or proc.stdout or "").strip()[-500:]
        raise RuntimeError(f"check_cuts.py exited {proc.returncode}: {detail}")

    try:
        report = json.loads(proc.stdout, parse_constant=_reject_constant)
    except ValueError as exc:
        detail = (proc.stderr or proc.stdout or "").strip()[-500:]
        suffix = f" ({detail})" if detail else ""
        raise RuntimeError(f"check_cuts.py returned invalid JSON: {exc}{suffix}") from exc

    if not isinstance(report, dict) or "cut_score" not in report or "verdict" not in report:
        raise RuntimeError("check_cuts.py JSON missing required fields ('cut_score', 'verdict').")
    return report


def evaluate_cuts_for_item(
    video_path: Path | str,
    item: dict[str, Any],
    *,
    run_dir: Path | None = None,
    check_cuts_path: Path | str | None = None,
    benchmark_dir: Path | str | None = None,
    include_segment_boundaries: bool = False,
    timeout: int = 120,
) -> dict[str, Any]:
    """Run full-film check_cuts plus optional per-segment diagnostics for multi-segment runs."""
    expected = compute_expected_cuts(
        item,
        run_dir=run_dir,
        include_segment_boundaries=include_segment_boundaries,
    )
    full_report = run_check_cuts(
        video_path,
        expected,
        check_cuts_path=check_cuts_path,
        benchmark_dir=benchmark_dir,
        timeout=timeout,
    )

    segment_reports: list[dict[str, Any]] = []
    segments = item.get("segments") if isinstance(item.get("segments"), list) else []
    if run_dir is not None and len(segments) > 1:
        progress_rows: dict[int, dict[str, Any]] = {}
        if (run_dir / "progress.json").is_file():
            try:
                prog = read(run_dir / "progress.json")
                for row in prog.get("segments", []):
                    if isinstance(row, dict) and "segment" in row:
                        progress_rows[int(row["segment"])] = row
            except (OSError, ValueError, TypeError):
                progress_rows = {}

        for seg_idx, seg in enumerate(segments, start=1):
            seg_video: Path | None = None
            row = progress_rows.get(seg_idx)
            if row and row.get("video"):
                candidate = run_dir / str(row["video"])
                if candidate.is_file():
                    seg_video = candidate
            if seg_video is None:
                seg_dir = run_dir / f"segment-{seg_idx:02d}"
                accepted = seg_dir / "accepted.json"
                if accepted.is_file():
                    try:
                        acc = read(accepted)
                        cand = seg_dir / str(acc.get("video", ""))
                        if cand.is_file():
                            seg_video = cand
                    except (OSError, ValueError, TypeError):
                        pass
                if seg_video is None and seg_dir.is_dir():
                    attempts = sorted(seg_dir.glob("attempt-*/video.mp4"))
                    if attempts:
                        seg_video = attempts[-1]
            if seg_video is not None and seg_video.is_file():
                seg_expected = [float(t) for t in seg.get("cut_times", [])]
                seg_rep = run_check_cuts(
                    seg_video,
                    seg_expected,
                    check_cuts_path=check_cuts_path,
                    benchmark_dir=benchmark_dir,
                    timeout=timeout,
                )
                segment_reports.append({"segment": seg_idx, **seg_rep})

    if segment_reports:
        full_report = {**full_report, "segment_cut_checks": segment_reports}
    return full_report


def load_judge_templates(benchmark_dir: Path | str) -> dict[str, Any]:
    """Parse generic template and track addenda dynamically from eval/judge-prompts.md."""
    bench = Path(benchmark_dir).expanduser().resolve()
    prompts_path = bench / "eval" / "judge-prompts.md"
    if not prompts_path.is_file():
        raise FileNotFoundError(f"Judge prompts file not found: {prompts_path}")
    text = prompts_path.read_text(encoding="utf-8")

    def _extract_block(section_title: str) -> str:
        pattern = re.compile(
            rf"##\s*{re.escape(section_title)}[^\n]*\n+```(?:text)?\n([\s\S]*?)\n```",
            re.MULTILINE,
        )
        match = pattern.search(text)
        if not match:
            raise ValueError(f"Missing fenced template block for section {section_title!r} in {prompts_path}")
        return match.group(1).strip()

    generic_template = _extract_block("通用裁决模板")
    track_addenda = {track: _extract_block(title) for track, title in _TRACK_SECTION_TITLES.items()}
    return {
        "source": str(prompts_path),
        "generic_template": generic_template,
        "track_addenda": track_addenda,
    }


def _load_judge_schema() -> dict[str, Any]:
    schema_path = SCHEMAS_DIR / "judge.json"
    if not schema_path.is_file():
        raise FileNotFoundError(f"Judge schema not found: {schema_path}")
    return json.loads(schema_path.read_text(encoding="utf-8"))


def _segment_addenda_keys(item: dict[str, Any], seg_idx: int, start_s: float, end_s: float) -> list[str]:
    keys: list[str] = []
    segments = item.get("segments") or []
    seg = segments[seg_idx] if seg_idx < len(segments) else {}

    has_occlusion = False
    for win in item.get("occlusion_windows", []):
        if not isinstance(win, (list, tuple)):
            continue
        if len(win) == 4 and isinstance(win[0], int) and not isinstance(win[0], bool):
            if int(win[0]) == seg_idx:
                has_occlusion = True
        elif len(win) >= 2 and _is_finite_number(win[0]) and _is_finite_number(win[1]):
            w_start, w_end = float(win[0]), float(win[1])
            if w_end >= start_s and w_start <= end_s:
                has_occlusion = True

    if has_occlusion:
        keys.append("A_occlusion")
    if seg.get("cut_times"):
        keys.append("B_cut")
    if len(segments) > 1:
        if seg_idx == len(segments) - 1 and len(segments) >= 3:
            keys.append("D_time")
        elif seg_idx >= 1:
            keys.append("C_world")
    if not keys:
        keys.extend(("A_occlusion", "B_cut", "C_world", "D_time"))
    return keys


def build_judge_prompt(
    item: dict[str, Any],
    templates: dict[str, Any],
    *,
    track_keys: list[str] | None = None,
    segment_note: str | None = None,
) -> str:
    """Render judge prompt from eval/judge-prompts.md generic template + track addendum."""
    must_lines = "\n".join(f"{idx}. {check}" for idx, check in enumerate(item["must"], start=1))
    generic = templates["generic_template"]
    rendered = (
        generic.replace("{ITEM_ID}", item["id"])
        .replace("{FOCUS}", item["judge_focus"])
        .replace("{MUST_LIST}", must_lines)
    )

    extra_sections = [rendered]
    if segment_note:
        extra_sections.append(segment_note)

    hard_fail_lines = "\n".join(f"- {hf}" for hf in item["hard_fail"])
    extra_sections.append(f"硬性失败条件（hard_fail，任一触发则 hard_fail_triggered=true）：\n{hard_fail_lines}")

    common_failures = item.get("common_failures") or []
    if common_failures:
        extra_sections.append("候选失败标签（failure_labels 可从中勾选并补充）：" + "、".join(common_failures))

    addenda_map = templates["track_addenda"]
    if track_keys is None:
        track = item["track"]
        if track in addenda_map:
            chosen_keys = [track]
        else:
            chosen_keys = ["A_occlusion", "B_cut", "C_world", "D_time"]
    else:
        chosen_keys = track_keys

    for key in chosen_keys:
        if key in addenda_map:
            extra_sections.append(addenda_map[key])

    return "\n\n".join(extra_sections)


def _select_judge_frames(
    item: dict[str, Any],
    count: int,
    detected_cuts: list[int],
    *,
    time_range: tuple[float, float] | None = None,
    max_frames: int = 24,
) -> list[int]:
    if count <= 0:
        return []
    if time_range is not None:
        start_s, end_s = time_range
        lo = max(0, min(count - 1, round(start_s * FPS)))
        hi = max(lo, min(count - 1, round(end_s * FPS) - 1))
    else:
        lo, hi = 0, count - 1

    priority: list[int] = [lo, hi]
    timeline = item.get("timeline") if isinstance(item.get("timeline"), dict) else {}

    for occ in timeline.get("occlusion_samples", []):
        if not isinstance(occ, dict):
            continue
        s_frame = int(occ.get("start_frame", -1))
        e_frame = int(occ.get("end_frame", -1))
        if e_frame < lo or s_frame > hi:
            continue
        mid = (s_frame + e_frame) // 2
        priority.extend([s_frame - 2, s_frame, mid, e_frame, e_frame + 2])

    segments = item.get("segments") if isinstance(item.get("segments"), list) else []
    for win in item.get("occlusion_windows", []):
        if not isinstance(win, (list, tuple)):
            continue
        if len(win) == 4 and isinstance(win[0], int) and not isinstance(win[0], bool):
            seg_idx = win[0]
            if not (0 <= seg_idx < len(segments)):
                raise ValueError(
                    f"occlusion_windows segment index {seg_idx} out of range for item {item.get('id')!r} "
                    f"(segments count: {len(segments)})"
                )
            if not (_is_finite_number(win[1]) and _is_finite_number(win[2])):
                continue
            seg_offset = sum(float(seg["duration"]) for seg in segments[:seg_idx])
            w_start, w_end = seg_offset + float(win[1]), seg_offset + float(win[2])
        elif len(win) >= 2 and _is_finite_number(win[0]) and _is_finite_number(win[1]):
            w_start, w_end = float(win[0]), float(win[1])
        else:
            continue
        s_frame, e_frame = round(w_start * FPS), round(w_end * FPS)
        if e_frame < lo or s_frame > hi:
            continue
        priority.extend([s_frame - 2, s_frame, (s_frame + e_frame) // 2, e_frame, e_frame + 2])

    for cut in timeline.get("cuts", []):
        if isinstance(cut, dict) and "frame" in cut:
            cf = int(cut["frame"])
            if lo <= cf <= hi:
                priority.extend([cf - 1, cf, cf + 1])

    for cf in detected_cuts:
        if lo <= cf <= hi:
            priority.extend([cf - 1, cf, cf + 1])

    chosen: set[int] = set()
    for frame in priority:
        clamped = max(lo, min(hi, frame))
        if clamped not in chosen:
            chosen.add(clamped)
            if len(chosen) >= max_frames:
                return sorted(chosen)

    # Fill remaining slots uniformly across [lo, hi].
    anchor_target = min(max_frames, hi - lo + 1)
    if anchor_target > len(chosen) and hi > lo:
        steps = max(2, anchor_target)
        for idx in range(steps):
            candidate = lo + round((hi - lo) * idx / (steps - 1))
            chosen.add(candidate)
            if len(chosen) >= max_frames:
                break
        while len(chosen) < anchor_target:
            ordered = sorted(chosen)
            best_frame = max(
                (f for f in range(lo, hi + 1) if f not in chosen),
                key=lambda f: min(abs(f - g) for g in ordered),
            )
            chosen.add(best_frame)

    return sorted(chosen)


def _render_contact_sheets(
    frame_paths: dict[int, Path],
    out_dir: Path,
    *,
    prefix: str = "judge-sheet",
    per_sheet: int = 6,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered_frames = sorted(frame_paths)
    cols = 2
    tile_w, tile_h = 480, 270
    header_h = 24
    cell_h = tile_h + header_h
    sheets: list[Path] = []
    for offset in range(0, len(ordered_frames), per_sheet):
        group = ordered_frames[offset:offset + per_sheet]
        rows = math.ceil(len(group) / cols)
        canvas = Image.new("RGB", (cols * tile_w, rows * cell_h), "#14161a")
        draw = ImageDraw.Draw(canvas)
        for idx, frame in enumerate(group):
            x = (idx % cols) * tile_w
            y = (idx // cols) * cell_h
            img_path = frame_paths[frame]
            with Image.open(img_path) as src:
                rgb = src.convert("RGB")
                rgb.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
                canvas.paste(rgb, (x + (tile_w - rgb.width) // 2, y + header_h + (tile_h - rgb.height) // 2))
            draw.text((x + 8, y + 5), f"frame {frame}  {frame / FPS:.3f}s", fill="white")
        sheet_path = out_dir / f"{prefix}-{offset // per_sheet + 1:02d}.jpg"
        canvas.save(sheet_path, quality=90)
        sheets.append(sheet_path)
    return sheets


def extract_judge_frames(
    video_path: Path | str,
    item: dict[str, Any],
    out_dir: Path | str,
    *,
    time_range: tuple[float, float] | None = None,
    prefix: str = "judge-sheet",
) -> tuple[list[int], list[Path]]:
    """Extract timestamped frames via FFmpeg and render annotated contact sheets."""
    video = Path(video_path).expanduser().resolve()
    if not video.is_file() or video.stat().st_size <= 0:
        raise RuntimeError(f"Video file missing or empty: {video}")
    target_dir = Path(out_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    count, detected_cuts = inspect_video(video)
    if count <= 0:
        raise RuntimeError(f"Video has no decodable frames: {video}")

    selected = _select_judge_frames(item, count, detected_cuts, time_range=time_range)
    if not selected:
        raise RuntimeError(f"No frames selected for {item['id']} from {video}")

    raw_dir = target_dir / f"{prefix}-raw"
    extracted = extract(video, selected, raw_dir)
    if not extracted:
        raise RuntimeError(f"FFmpeg extracted zero frames from {video}")

    sheets = _render_contact_sheets(extracted, target_dir, prefix=prefix)
    return sorted(extracted), sheets


def _validate_judge_response(
    response: Any,
    item: dict[str, Any],
    schema: dict[str, Any],
    *,
    exact_must_count: bool = True,
) -> dict[str, Any]:
    if not isinstance(response, dict):
        raise InvalidStructuredOutput("Judge response must be a JSON object.")
    # Enforce strict JSON round-trip finite check.
    try:
        json.dumps(response, allow_nan=False)
    except ValueError as exc:
        raise InvalidStructuredOutput(f"Judge response contains non-finite numbers: {exc}") from exc

    try:
        _validate(response, schema, schema.get("$defs", {}))
    except ValueError as exc:
        raise InvalidStructuredOutput(f"Judge output failed schema validation: {exc}") from exc

    if response["item_id"] != item["id"]:
        raise InvalidStructuredOutput(
            f"Judge output item_id {response['item_id']!r} does not match expected {item['id']!r}."
        )
    if exact_must_count and len(response["must"]) != len(item["must"]):
        raise InvalidStructuredOutput(
            f"Judge output must count ({len(response['must'])}) does not match item must ({len(item['must'])})."
        )
    for row in response["must"]:
        if row["result"] not in VALID_JUDGE_RESULTS:
            raise InvalidStructuredOutput(f"Invalid judge must result {row['result']!r}.")
    return response


def _must_pass_rate(must_rows: list[dict[str, Any]]) -> float:
    if not must_rows:
        return 0.0
    passed = sum(1 for row in must_rows if row.get("result") == "PASS")
    return round(100.0 * passed / len(must_rows), 2)


def compute_rubric_scores(
    *,
    content_score: float,
    cut_score: float | None,
    hard_fail_triggered: bool,
    has_cuts: bool,
) -> dict[str, float]:
    """Compute content_score and total_score per eval/rubric.md."""
    if hard_fail_triggered:
        return {"content_score": 0.0, "total_score": 0.0}
    c_score = round(float(content_score), 2)
    if not has_cuts:
        return {"content_score": c_score, "total_score": c_score}
    if cut_score is None:
        raise ValueError("cut_score is required when item has expected cuts.")
    t_score = round(0.7 * c_score + 0.3 * float(cut_score), 2)
    return {"content_score": c_score, "total_score": t_score}


def judge_item(
    video_path: Path | str,
    item: dict[str, Any],
    *,
    benchmark_dir: Path | str,
    output_dir: Path | str,
    agent: Any = None,
    templates: dict[str, Any] | None = None,
    timeout: int = 600,
) -> dict[str, Any]:
    """Run independent multimodal judge on video_path using eval/judge-prompts.md + judge.json schema."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    loaded_templates = templates or load_judge_templates(benchmark_dir)
    judge_schema = _load_judge_schema()
    judge_agent = agent or GoogleHarnessAgent(
        model=MODEL,
        reasoning_effort=REASONING_EFFORT,
        timeout=timeout,
        metrics_path=out_dir / "judge-usage.jsonl",
    )

    segments = item.get("segments") if isinstance(item.get("segments"), list) else []
    if item["track"] == "E_composite" and len(segments) > 1:
        segment_results: list[dict[str, Any]] = []
        offset = 0.0
        for seg_idx, seg in enumerate(segments):
            dur = float(seg["duration"])
            start_s, end_s = offset, offset + dur
            offset = end_s
            frames, sheets = extract_judge_frames(
                video_path,
                item,
                out_dir,
                time_range=(start_s, end_s),
                prefix=f"judge-seg-{seg_idx + 1:02d}",
            )
            addenda_keys = _segment_addenda_keys(item, seg_idx, start_s, end_s)
            seg_note = (
                f"当前仅裁决第 {seg_idx + 1}/{len(segments)} 段"
                f"（时间窗 {start_s:.2f}s–{end_s:.2f}s），请仅基于本段画面核查相关检查项与硬性失败条件。"
            )
            prompt = build_judge_prompt(
                item,
                loaded_templates,
                track_keys=addenda_keys,
                segment_note=seg_note,
            )
            raw_resp = judge_agent._request("eval-judge", prompt, judge_schema, sheets, "high")
            validated = _validate_judge_response(raw_resp, item, judge_schema, exact_must_count=False)
            seg_hard_fail = bool(validated["hard_fail_triggered"])
            seg_score = 0.0 if seg_hard_fail else _must_pass_rate(validated["must"])
            segment_results.append({
                "segment": seg_idx + 1,
                "time_range": [start_s, end_s],
                "track_addenda": addenda_keys,
                "sampled_frames": frames,
                "sheets": [str(p) for p in sheets],
                "content_score": seg_score,
                "response": validated,
            })

        hard_fail_triggered = any(bool(seg["response"]["hard_fail_triggered"]) for seg in segment_results)
        hard_fail_notes = [
            f"seg {seg['segment']}: {seg['response']['hard_fail_note']}"
            for seg in segment_results
            if seg["response"]["hard_fail_triggered"] and seg["response"]["hard_fail_note"].strip()
        ]
        merged_labels: list[str] = []
        seen_labels: set[str] = set()
        for seg in segment_results:
            for lbl in seg["response"].get("failure_labels", []):
                clean = str(lbl).strip()
                if clean and clean not in seen_labels:
                    seen_labels.add(clean)
                    merged_labels.append(clean)

        # Merge must checks across segments (worst status wins if repeated).
        rank = {"FAIL": 0, "UNCLEAR": 1, "PASS": 2}
        merged_must_map: dict[str, dict[str, Any]] = {}
        for seg in segment_results:
            for row in seg["response"]["must"]:
                chk = row["check"]
                if chk not in merged_must_map or rank[row["result"]] < rank[merged_must_map[chk]["result"]]:
                    merged_must_map[chk] = dict(row)

        raw_content_score = 0.0 if hard_fail_triggered else min(seg["content_score"] for seg in segment_results)
        return {
            "item_id": item["id"],
            "must": list(merged_must_map.values()),
            "hard_fail_triggered": hard_fail_triggered,
            "hard_fail_note": "; ".join(hard_fail_notes),
            "failure_labels": merged_labels,
            "content_score": round(raw_content_score, 2),
            "segment_judgements": segment_results,
            "model": getattr(judge_agent, "model", MODEL),
            "reasoning_effort": getattr(judge_agent, "reasoning_effort", REASONING_EFFORT),
        }

    frames, sheets = extract_judge_frames(video_path, item, out_dir, prefix="judge-sheet")
    prompt = build_judge_prompt(item, loaded_templates)
    raw_resp = judge_agent._request("eval-judge", prompt, judge_schema, sheets, "high")
    validated = _validate_judge_response(raw_resp, item, judge_schema, exact_must_count=True)
    hard_fail_triggered = bool(validated["hard_fail_triggered"])
    raw_content_score = 0.0 if hard_fail_triggered else _must_pass_rate(validated["must"])
    return {
        **validated,
        "content_score": round(raw_content_score, 2),
        "sampled_frames": frames,
        "sheets": [str(p) for p in sheets],
        "model": getattr(judge_agent, "model", MODEL),
        "reasoning_effort": getattr(judge_agent, "reasoning_effort", REASONING_EFFORT),
    }


def _find_run_video(run_dir: Path) -> Path:
    progress_path = run_dir / "progress.json"
    if progress_path.is_file():
        try:
            progress = read(progress_path)
            film_rel = progress.get("film")
            if isinstance(film_rel, str) and film_rel.strip():
                candidate = (run_dir / film_rel).resolve()
                if candidate.is_file():
                    return candidate
        except (OSError, ValueError):
            pass
    for candidate in (run_dir / "film.mp4", run_dir / "run" / "film.mp4"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No output film.mp4 found inside run directory: {run_dir}")


def _default_run_item_pipeline(
    item: dict[str, Any],
    item_dir: Path,
    *,
    video_provider: str,
    opening_provider: str | None,
    granularity: str,
    timeout: int | None,
    resume: bool,
) -> Path:
    """Execute one benchmark item cleanly in its isolated directory via subprocess."""
    run_dir = item_dir / "run" if (item_dir / "run" / "progress.json").is_file() else item_dir
    progress_path = run_dir / "progress.json"
    if resume and progress_path.is_file():
        cmd = [sys.executable, "-m", "movie", "resume", str(run_dir)]
        if video_provider:
            cmd.extend(["--video-provider", video_provider])
        if opening_provider:
            cmd.extend(["--opening-provider", opening_provider])
    else:
        if not resume and item_dir.exists():
            shutil.rmtree(item_dir)
            run_dir = item_dir
        elif item_dir.exists():
            run_dir = item_dir / "run"
            if run_dir.exists():
                shutil.rmtree(run_dir)
        cmd = [
            sys.executable,
            "-m",
            "movie",
            "run",
            item["prompt"],
            "--output",
            str(run_dir),
            "--granularity",
            granularity,
            "--video-provider",
            video_provider,
        ]
        if opening_provider:
            cmd.extend(["--opening-provider", opening_provider])

    try:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Pipeline timed out after {timeout}s for {item['id']}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[-600:]
        raise RuntimeError(f"Pipeline exited {proc.returncode} for {item['id']}: {detail}")
    return _find_run_video(run_dir)


def evaluate_item(
    item: dict[str, Any],
    *,
    item_dir: Path,
    benchmark_dir: Path,
    eval_only: bool = False,
    resume: bool = False,
    granularity: str = "medium",
    video_provider: str = "ark",
    opening_provider: str | None = None,
    timeout: int | None = None,
    include_segment_boundaries: bool = False,
    agent_factory: Callable[[Path], Any] | None = None,
    pipeline_runner: Callable[..., Path] | None = None,
    templates: dict[str, Any] | None = None,
    check_cuts_path: Path | None = None,
) -> dict[str, Any]:
    """Run generation (unless eval_only/resumed) + check_cuts + independent judge for one item."""
    item_dir = Path(item_dir).expanduser().resolve()
    eval_dir = item_dir / "_eval"
    result_path = eval_dir / "result.json"

    if resume and result_path.is_file():
        try:
            cached = read(result_path)
            if isinstance(cached, dict) and cached.get("status") == "ok" and cached.get("item_id") == item["id"]:
                vid = Path(str(cached.get("video", "")))
                if vid.is_file():
                    return cached
        except (OSError, ValueError):
            pass

    run_dir: Path | None = None
    if eval_only:
        video_path = _find_run_video(item_dir)
        run_dir = video_path.parent
    else:
        existing_video = None
        if resume:
            try:
                existing_video = _find_run_video(item_dir)
            except FileNotFoundError:
                existing_video = None
        if existing_video is not None:
            video_path = existing_video
            run_dir = video_path.parent
        else:
            runner = pipeline_runner or _default_run_item_pipeline
            video_path = Path(
                runner(
                    item,
                    item_dir,
                    video_provider=video_provider,
                    opening_provider=opening_provider,
                    granularity=granularity,
                    timeout=timeout,
                    resume=resume,
                )
            ).resolve()
            run_dir = video_path.parent

    eval_dir.mkdir(parents=True, exist_ok=True)
    cut_report = evaluate_cuts_for_item(
        video_path,
        item,
        run_dir=run_dir,
        check_cuts_path=check_cuts_path,
        benchmark_dir=benchmark_dir,
        include_segment_boundaries=include_segment_boundaries,
        timeout=min(120, timeout) if timeout else 120,
    )
    judge_agent = agent_factory(eval_dir) if agent_factory is not None else None
    judge_report = judge_item(
        video_path,
        item,
        benchmark_dir=benchmark_dir,
        output_dir=eval_dir,
        agent=judge_agent,
        templates=templates,
        timeout=timeout or 600,
    )
    has_cuts = bool(compute_expected_cuts(item, run_dir=run_dir, include_segment_boundaries=include_segment_boundaries))
    scores = compute_rubric_scores(
        content_score=judge_report["content_score"],
        cut_score=cut_report["cut_score"],
        hard_fail_triggered=judge_report["hard_fail_triggered"],
        has_cuts=has_cuts,
    )
    result = {
        "item_id": item["id"],
        "track": item["track"],
        "status": "ok",
        "video": str(video_path),
        "run_dir": str(run_dir) if run_dir is not None else str(item_dir),
        "has_cuts": has_cuts,
        "content_score": scores["content_score"],
        "cut_score": round(float(cut_report["cut_score"]), 2),
        "total_score": scores["total_score"],
        "hard_fail_triggered": bool(judge_report["hard_fail_triggered"]),
        "failure_labels": judge_report.get("failure_labels", []),
        "check_cuts": cut_report,
        "judge": judge_report,
    }
    write(result_path, result)
    return result


def build_scorecard(
    results: list[dict[str, Any]],
    *,
    phase: str,
    benchmark_dir: Path | None,
    items_path: Path,
    granularity: str,
    video_provider: str,
    opening_provider: str | None,
) -> dict[str, Any]:
    by_track_rows: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        by_track_rows.setdefault(row["track"], []).append(row)

    by_track: dict[str, dict[str, Any]] = {}
    for track, rows in sorted(by_track_rows.items()):
        ok_rows = [r for r in rows if r["status"] == "ok"]
        by_track[track] = {
            "count": len(rows),
            "ok_count": len(ok_rows),
            "error_count": len(rows) - len(ok_rows),
            "mean_total_score": round(sum(float(r["total_score"]) for r in rows) / len(rows), 2),
            "mean_content_score": round(sum(float(r["content_score"]) for r in rows) / len(rows), 2),
            "mean_cut_score": round(sum(float(r["cut_score"]) for r in rows) / len(rows), 2),
        }

    ok_count = sum(1 for r in results if r["status"] == "ok")
    failed_items = [{"item_id": r["item_id"], "error": r.get("error", "")} for r in results if r["status"] != "ok"]
    total_n = max(1, len(results))
    return {
        "phase": phase,
        "automated": True,
        "manual_edits": 0,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "benchmark_dir": str(benchmark_dir) if benchmark_dir is not None else "",
        "items_path": str(items_path),
        "granularity": granularity,
        "video_provider": video_provider,
        "opening_provider": opening_provider,
        "item_count": len(results),
        "ok_count": ok_count,
        "error_count": len(failed_items),
        "mean_total_score": round(sum(float(r["total_score"]) for r in results) / total_n, 2) if results else 0.0,
        "mean_content_score": round(sum(float(r["content_score"]) for r in results) / total_n, 2) if results else 0.0,
        "mean_cut_score": round(sum(float(r["cut_score"]) for r in results) / total_n, 2) if results else 0.0,
        "by_track": by_track,
        "failed_items": failed_items,
        "items": results,
    }


def run_benchmark(
    *,
    benchmark_dir: Path | str | None = None,
    items_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    scorecard_out: Path | str | None = None,
    ids: list[str] | str | None = None,
    phase: str = "eval",
    workers: int = 1,
    timeout: int | None = None,
    resume: bool = False,
    dry_run: bool = False,
    eval_only: bool = False,
    granularity: str = "medium",
    video_provider: str = "ark",
    opening_provider: str | None = None,
    include_segment_boundaries: bool = False,
    agent_factory: Callable[[Path], Any] | None = None,
    pipeline_runner: Callable[..., Path] | None = None,
    check_cuts_path: Path | None = None,
) -> dict[str, Any]:
    if workers < 1:
        raise ValueError("--workers must be >= 1.")
    if timeout is not None and timeout <= 0:
        raise ValueError("--timeout must be > 0.")
    norm_granularity = normalize_granularity(granularity, default="medium")

    resolved_bench, resolved_items = resolve_benchmark_paths(benchmark_dir=benchmark_dir, items_path=items_path)
    if resolved_bench is None or not resolved_bench.is_dir():
        raise FileNotFoundError("Benchmark directory could not be resolved.")
    items = load_benchmark_items(resolved_items, ids=ids)
    templates = load_judge_templates(resolved_bench)
    tool_path = Path(check_cuts_path).resolve() if check_cuts_path else (resolved_bench / "tools" / "check_cuts.py")
    if not tool_path.is_file():
        raise FileNotFoundError(f"check_cuts.py not found: {tool_path}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_root = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else (REPO_ROOT / "runs" / f"eval-{phase}-{stamp}").resolve()
    )
    scorecard_path = (
        Path(scorecard_out).expanduser().resolve()
        if scorecard_out is not None
        else (out_root / "scorecard.json")
    )

    if dry_run:
        plan_payload = {
            "dry_run": True,
            "phase": phase,
            "automated": True,
            "manual_edits": 0,
            "benchmark_dir": str(resolved_bench),
            "items_path": str(resolved_items),
            "output_dir": str(out_root),
            "workers": workers,
            "granularity": norm_granularity,
            "video_provider": video_provider,
            "opening_provider": opening_provider,
            "item_count": len(items),
            "items": [
                {
                    "item_id": it["id"],
                    "track": it["track"],
                    "duration": it["duration"],
                    "expected_cuts": compute_expected_cuts(
                        it,
                        include_segment_boundaries=include_segment_boundaries,
                    ),
                    "item_dir": str(_safe_item_dir(out_root, it["id"])),
                }
                for it in items
            ],
        }
        if scorecard_out is not None:
            write(scorecard_path, plan_payload)
        return plan_payload

    out_root.mkdir(parents=True, exist_ok=True)
    ordered_results: dict[str, dict[str, Any]] = {}

    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        item_dir = _safe_item_dir(out_root, item["id"])
        try:
            return evaluate_item(
                item,
                item_dir=item_dir,
                benchmark_dir=resolved_bench,
                eval_only=eval_only,
                resume=resume,
                granularity=norm_granularity,
                video_provider=video_provider,
                opening_provider=opening_provider,
                timeout=timeout,
                include_segment_boundaries=include_segment_boundaries,
                agent_factory=agent_factory,
                pipeline_runner=pipeline_runner,
                templates=templates,
                check_cuts_path=tool_path,
            )
        except Exception as exc:
            err_eval_dir = item_dir / "_eval"
            err_eval_dir.mkdir(parents=True, exist_ok=True)
            failure_row = {
                "item_id": item["id"],
                "track": item["track"],
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "content_score": 0.0,
                "cut_score": 0.0,
                "total_score": 0.0,
                "hard_fail_triggered": False,
                "failure_labels": [],
            }
            write(err_eval_dir / "result.json", failure_row)
            return failure_row

    max_workers = min(workers, max(1, len(items)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_run_one, item): item["id"] for item in items}
        for future in as_completed(futures):
            item_id = futures[future]
            ordered_results[item_id] = future.result()

    results = [ordered_results[item["id"]] for item in items]
    scorecard = build_scorecard(
        results,
        phase=phase,
        benchmark_dir=resolved_bench,
        items_path=resolved_items,
        granularity=norm_granularity,
        video_provider=video_provider,
        opening_provider=opening_provider,
    )
    write(scorecard_path, scorecard)
    return scorecard


def run_judge_standalone(
    *,
    video_path: Path | str | None = None,
    run_dir: Path | str | None = None,
    item_id: str | None = None,
    item_json: Path | str | None = None,
    items_path: Path | str | None = None,
    benchmark_dir: Path | str | None = None,
    output: Path | str | None = None,
    timeout: int = 600,
    include_segment_boundaries: bool = False,
    agent: Any = None,
    check_cuts_path: Path | None = None,
) -> dict[str, Any]:
    if bool(video_path) == bool(run_dir):
        raise ValueError("Provide exactly one of --video or --run-dir.")
    if bool(item_id) == bool(item_json):
        raise ValueError("Provide exactly one of --item-id or --item-json.")

    resolved_bench, resolved_items = resolve_benchmark_paths(benchmark_dir=benchmark_dir, items_path=items_path)
    if resolved_bench is None or not resolved_bench.is_dir():
        raise FileNotFoundError("Benchmark directory could not be resolved.")

    if item_json is not None:
        raw_item_path = Path(item_json).expanduser().resolve()
        if not raw_item_path.is_file():
            raise FileNotFoundError(f"Item JSON file not found: {raw_item_path}")
        try:
            raw_obj = json.loads(raw_item_path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
        except ValueError as exc:
            raise InvalidModelData(f"Malformed JSON in {raw_item_path}: {exc}") from exc
        with tempfile.TemporaryDirectory() as tmp:
            tmp_jsonl = Path(tmp) / "item.jsonl"
            tmp_jsonl.write_text(json.dumps(raw_obj, allow_nan=False) + "\n", encoding="utf-8")
            item = load_benchmark_items(tmp_jsonl)[0]
    else:
        item = load_benchmark_items(resolved_items, ids=[str(item_id)])[0]

    resolved_run_dir = Path(run_dir).expanduser().resolve() if run_dir is not None else None
    resolved_video = _find_run_video(resolved_run_dir) if resolved_run_dir is not None else Path(video_path).expanduser().resolve()
    if not resolved_video.is_file():
        raise FileNotFoundError(f"Video file not found: {resolved_video}")

    if output is not None:
        out_path = Path(output).expanduser().resolve()
        if out_path.suffix.lower() == ".json":
            work_dir = out_path.parent / f".{out_path.stem}-frames"
            result_file: Path | None = out_path
        else:
            work_dir = out_path
            result_file = out_path / "judge-result.json"
    else:
        work_dir = resolved_video.parent / f".judge-{item['id']}"
        result_file = None

    cut_report = evaluate_cuts_for_item(
        resolved_video,
        item,
        run_dir=resolved_run_dir,
        check_cuts_path=check_cuts_path,
        benchmark_dir=resolved_bench,
        include_segment_boundaries=include_segment_boundaries,
        timeout=min(120, timeout),
    )
    judge_report = judge_item(
        resolved_video,
        item,
        benchmark_dir=resolved_bench,
        output_dir=work_dir,
        agent=agent,
        timeout=timeout,
    )
    has_cuts = bool(
        compute_expected_cuts(
            item,
            run_dir=resolved_run_dir,
            include_segment_boundaries=include_segment_boundaries,
        )
    )
    scores = compute_rubric_scores(
        content_score=judge_report["content_score"],
        cut_score=cut_report["cut_score"],
        hard_fail_triggered=judge_report["hard_fail_triggered"],
        has_cuts=has_cuts,
    )
    payload = {
        "item_id": item["id"],
        "track": item["track"],
        "status": "ok",
        "video": str(resolved_video),
        "has_cuts": has_cuts,
        "content_score": scores["content_score"],
        "cut_score": round(float(cut_report["cut_score"]), 2),
        "total_score": scores["total_score"],
        "hard_fail_triggered": bool(judge_report["hard_fail_triggered"]),
        "failure_labels": judge_report.get("failure_labels", []),
        "check_cuts": cut_report,
        "judge": judge_report,
    }
    if result_file is not None:
        write(result_file, payload)
    return payload


def add_eval_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--benchmark-dir", type=Path, default=None, help="Path to benchmark repository.")
    parser.add_argument("--items", type=Path, default=None, help="Path to benchmark items.jsonl.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for per-item runs and eval outputs.")
    parser.add_argument("--scorecard-out", type=Path, default=None, help="Path to write aggregate JSON scorecard.")
    parser.add_argument("--ids", nargs="+", default=None, help="Subset of item IDs to run (space or comma separated).")
    parser.add_argument("--phase", default="eval", help="Evaluation phase label (e.g., baseline, post_tuning).")
    parser.add_argument("--workers", type=int, default=1, help="Maximum concurrent benchmark item workers.")
    parser.add_argument("--timeout", type=int, default=None, help="Per-item timeout in seconds.")
    parser.add_argument("--resume", action="store_true", help="Resume existing per-item runs/evaluations.")
    parser.add_argument("--dry-run", action="store_true", help="Validate benchmark inputs and plan without running.")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate existing films in --output-dir without generating.")
    parser.add_argument("--granularity", default="medium", help="White-box silhouette granularity (low, medium, high, or numeric).")
    parser.add_argument("--video-provider", choices=("ark", "metaso", "shuyan", "atlas", "minimax"), default="ark")
    parser.add_argument("--opening-provider", choices=("ark", "atlas", "codex"), default=None)
    parser.add_argument("--include-segment-boundaries", action="store_true", help="Include inter-segment cut boundaries in full-film check_cuts.")
    parser.add_argument("--json", action="store_true", help="Emit scorecard JSON to stdout.")
    return parser


def add_judge_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--video", type=Path, default=None, help="Video file to judge.")
    parser.add_argument("--run-dir", type=Path, default=None, help="Existing pipeline run directory containing film.mp4.")
    parser.add_argument("--item-id", default=None, help="Benchmark item ID from items.jsonl.")
    parser.add_argument("--item-json", type=Path, default=None, help="Path to a single benchmark item JSON file.")
    parser.add_argument("--items", type=Path, default=None, help="Path to benchmark items.jsonl.")
    parser.add_argument("--benchmark-dir", type=Path, default=None, help="Path to benchmark repository.")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON file or work directory.")
    parser.add_argument("--timeout", type=int, default=600, help="Judge timeout in seconds.")
    parser.add_argument("--include-segment-boundaries", action="store_true", help="Include inter-segment cut boundaries.")
    parser.add_argument("--json", action="store_true", help="Emit judgement JSON to stdout.")
    return parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Automated benchmark runner and independent multimodal judge.")
    sub = parser.add_subparsers(dest="subcommand", required=True)
    add_eval_arguments(sub.add_parser("eval", help="Run automated benchmark generation and evaluation."))
    add_eval_arguments(sub.add_parser("benchmark", help="Alias for eval."))
    add_judge_arguments(sub.add_parser("judge", help="Judge one video/run against a benchmark item."))
    return parser


def run_eval_cli(args: argparse.Namespace) -> int:
    payload = run_benchmark(
        benchmark_dir=args.benchmark_dir,
        items_path=args.items,
        output_dir=args.output_dir,
        scorecard_out=args.scorecard_out,
        ids=args.ids,
        phase=args.phase,
        workers=args.workers,
        timeout=args.timeout,
        resume=args.resume,
        dry_run=args.dry_run,
        eval_only=args.eval_only,
        granularity=args.granularity,
        video_provider=args.video_provider,
        opening_provider=args.opening_provider,
        include_segment_boundaries=args.include_segment_boundaries,
    )
    if getattr(args, "json", False) or args.dry_run:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"Benchmark [{payload['phase']}]: {payload['ok_count']}/{payload['item_count']} ok, "
            f"mean_total_score={payload['mean_total_score']:.2f}, "
            f"mean_content_score={payload['mean_content_score']:.2f}, "
            f"mean_cut_score={payload['mean_cut_score']:.2f}"
        )
    if payload.get("dry_run"):
        return 0
    return 0 if payload.get("ok_count", 0) > 0 else 1


def run_judge_cli(args: argparse.Namespace) -> int:
    payload = run_judge_standalone(
        video_path=args.video,
        run_dir=args.run_dir,
        item_id=args.item_id,
        item_json=args.item_json,
        items_path=args.items,
        benchmark_dir=args.benchmark_dir,
        output=args.output,
        timeout=args.timeout,
        include_segment_boundaries=args.include_segment_boundaries,
    )
    if getattr(args, "json", False):
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"Judge [{payload['item_id']}]: total_score={payload['total_score']:.2f}, "
            f"content_score={payload['content_score']:.2f}, "
            f"cut_score={payload['cut_score']:.2f}, "
            f"hard_fail={payload['hard_fail_triggered']}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.subcommand == "judge":
            return run_judge_cli(args)
        return run_eval_cli(args)
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
