"""Post-render multimodal prompt refinement against rendered proxy and opening frames."""

import hashlib
import json
import math
from pathlib import Path
import re

from PIL import Image, ImageDraw

from .media import FPS, extract, inspect_video

VERSION = 1

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["refined_prompt", "changed", "removed_offscreen_items", "notes"],
    "properties": {
        "refined_prompt": {"type": "string"},
        "changed": {"type": "boolean"},
        "removed_offscreen_items": {"type": "array", "items": {"type": "string"}},
        "notes": {"type": "string"},
    },
}

_TOKEN_PATTERNS = (
    re.compile(r"@Video\d+\b"),
    re.compile(r"@Image\d+\b"),
    re.compile(r"<\s*Video\s+\d+\s*>"),
    re.compile(r"<\s*Picture\s+\d+\s*>"),
    re.compile(r"\[Shot\s+\d+\]"),
    re.compile(r"\b\d{2}:\d{2}\b"),
)


def _file_signature(path: Path) -> str:
    stat = path.stat()
    with path.open("rb") as handle:
        head = handle.read(65536)
    h = hashlib.sha256()
    h.update(f"{stat.st_size}:".encode("utf-8"))
    h.update(head)
    return h.hexdigest()


def _sample_shot_frames(plan, frame_count: int, *, max_frames: int = 6) -> list[tuple[int, int]]:
    """Return [(shot_index_1based, frame_idx), ...] sampling start/mid/end per shot up to max_frames."""
    if frame_count <= 0:
        return []
    shots = (plan or {}).get("shots") or []
    if not shots:
        step_candidates = [0, frame_count // 2, frame_count - 1]
        picked = sorted({max(0, min(frame_count - 1, f)) for f in step_candidates})
        return [(1, f) for f in picked[:max_frames]]

    spans = []
    for idx, shot in enumerate(shots):
        start = max(0, min(frame_count - 1, int(shot.get("start_frame", 0))))
        if idx + 1 < len(shots):
            end = max(start, min(frame_count - 1, int(shots[idx + 1].get("start_frame", frame_count)) - 1))
        else:
            end = frame_count - 1
        spans.append((idx + 1, start, end))

    selected: list[tuple[int, int]] = []
    seen: set[int] = set()
    # Pass 1: start frame of every shot so every cut opening is represented.
    for shot_num, start, _ in spans:
        if start not in seen and len(selected) < max_frames:
            seen.add(start)
            selected.append((shot_num, start))
    # Pass 2: end and mid frames of each shot.
    for shot_num, start, end in spans:
        for candidate in (end, (start + end) // 2):
            if candidate not in seen and len(selected) < max_frames:
                seen.add(candidate)
                selected.append((shot_num, candidate))
    selected.sort(key=lambda pair: pair[1])
    return selected


def _build_guide_contact_sheet(proxy_video: Path, plan, out_path: Path) -> list[tuple[int, int]]:
    """Extract representative frames from proxy.mp4 and save a labeled 2-column contact sheet."""
    count, _ = inspect_video(proxy_video)
    samples = _sample_shot_frames(plan, count, max_frames=6)
    if not samples:
        raise ValueError(f"Proxy video has no decodable frames: {proxy_video}")
    raw_dir = out_path.parent / "proxy-raw"
    extracted = extract(proxy_video, [f for _, f in samples], raw_dir)
    kept = [(shot_num, f) for shot_num, f in samples if f in extracted and extracted[f].is_file()]
    if not kept:
        raise ValueError(f"Failed to extract proxy frames from {proxy_video}")

    cols = 2 if len(kept) > 1 else 1
    tile_w, tile_h, header_h = 480, 270, 24
    cell_h = tile_h + header_h
    rows = math.ceil(len(kept) / cols)
    canvas = Image.new("RGB", (cols * tile_w, rows * cell_h), "#14161a")
    draw = ImageDraw.Draw(canvas)
    for idx, (shot_num, frame_idx) in enumerate(kept):
        x = (idx % cols) * tile_w
        y = (idx // cols) * cell_h
        with Image.open(extracted[frame_idx]) as src:
            rgb = src.convert("RGB")
            rgb.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
            canvas.paste(rgb, (x + (tile_w - rgb.width) // 2, y + header_h + (tile_h - rgb.height) // 2))
        draw.text((x + 8, y + 5), f"Shot {shot_num} · {frame_idx / FPS:.2f}s (f{frame_idx})", fill="white")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)
    return kept


def _save_opening_preview(opening_path: Path, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(opening_path) as src:
        pic = src.convert("RGB")
        pic.thumbnail((960, 540), Image.Resampling.LANCZOS)
        pic.save(out_path, quality=92)


def _validate_refined_prompt(draft_prompt: str, refined_prompt: str) -> tuple[bool, str]:
    """Ensure required media tokens, shot headers, timestamps, and length bounds remain intact."""
    if not isinstance(refined_prompt, str) or not refined_prompt.strip():
        return False, "Refined prompt is empty."
    clean = refined_prompt.strip()
    if len(clean) > 20000:
        return False, f"Refined prompt exceeds 20000 characters ({len(clean)})."
    min_len = max(40, int(0.35 * len(draft_prompt)))
    max_len = max(int(1.5 * len(draft_prompt)), len(draft_prompt) + 600)
    if len(clean) < min_len or len(clean) > max_len:
        return False, f"Refined prompt length {len(clean)} outside [{min_len}, {max_len}]."
    for pat in _TOKEN_PATTERNS:
        for tok in set(pat.findall(draft_prompt)):
            if tok not in clean:
                return False, f"Required token missing in refined prompt: {tok!r}"
    return True, "ok"


def refine_video_prompt(agent, attempt: Path, draft_prompt: str, proxy_video: Path, opening_path: Path, plan, *, screen_layout=None):
    """Inspect rendered guide + opening frames and minimally adjust draft_prompt for visible-only consistency."""
    attempt = Path(attempt)
    proxy_video = Path(proxy_video)
    opening_path = Path(opening_path)
    report_path = attempt / "prompt-refined.json"

    fingerprint = hashlib.sha256(
        json.dumps(
            [VERSION, draft_prompt, _file_signature(proxy_video), _file_signature(opening_path)],
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    if report_path.is_file():
        try:
            cached = json.loads(report_path.read_text(encoding="utf-8"))
            if cached.get("fingerprint") == fingerprint and not cached.get("fallback"):
                ok, _ = _validate_refined_prompt(draft_prompt, cached.get("refined_prompt", ""))
                if ok:
                    return cached["refined_prompt"], cached
        except (OSError, ValueError, TypeError):
            pass

    evidence_dir = attempt / "prompt-refine-evidence"
    guide_sheet = evidence_dir / "guide-frames.jpg"
    opening_preview = evidence_dir / "opening-preview.jpg"

    try:
        sampled = _build_guide_contact_sheet(proxy_video, plan, guide_sheet)
        _save_opening_preview(opening_path, opening_preview)
        rows = (screen_layout or {}).get("rows") or ()
        visible_color_ids = sorted({str(r[1]) for r in rows if isinstance(r, (list, tuple)) and len(r) >= 2})
        instructions_path = Path(__file__).resolve().parent / "instructions" / "prompt-refine.md"
        instructions = instructions_path.read_text(encoding="utf-8")
        payload = {
            "visible_color_ids_in_proxy": visible_color_ids,
            "sampled_guide_frames": [{"shot": s, "frame": f} for s, f in sampled],
            "draft_prompt": draft_prompt,
        }
        prompt_text = instructions + "\n\n" + json.dumps(payload, ensure_ascii=False, indent=2)
        if hasattr(agent, "refine_prompt"):
            raw = agent.refine_prompt(prompt_text, SCHEMA, [guide_sheet, opening_preview])
        else:
            raw = agent._request("prompt-refine", prompt_text, SCHEMA, [guide_sheet, opening_preview], "auto")

        refined = str(raw.get("refined_prompt", "")).strip()
        ok, reason = _validate_refined_prompt(draft_prompt, refined)
        if not ok:
            fallback_report = {
                "version": VERSION,
                "fingerprint": fingerprint,
                "changed": False,
                "fallback": True,
                "error": reason,
                "removed_offscreen_items": [],
                "notes": "Validation rejected refined prompt; kept original draft_prompt.",
                "draft_prompt": draft_prompt,
                "refined_prompt": draft_prompt,
            }
            report_path.write_text(json.dumps(fallback_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return draft_prompt, fallback_report

        final_prompt = refined if raw.get("changed") else draft_prompt
        report = {
            "version": VERSION,
            "fingerprint": fingerprint,
            "changed": bool(raw.get("changed")) and final_prompt != draft_prompt,
            "fallback": False,
            "removed_offscreen_items": list(raw.get("removed_offscreen_items") or []),
            "notes": str(raw.get("notes") or "").strip(),
            "evidence": {
                "guide_sheet": str(guide_sheet),
                "opening_preview": str(opening_preview),
                "sampled_frames": [{"shot": s, "frame": f} for s, f in sampled],
                "visible_color_ids": visible_color_ids,
            },
            "draft_prompt": draft_prompt,
            "refined_prompt": final_prompt,
        }
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return final_prompt, report
    except Exception as exc:
        fallback_report = {
            "version": VERSION,
            "fingerprint": fingerprint,
            "changed": False,
            "fallback": True,
            "error": f"{type(exc).__name__}: {exc}",
            "removed_offscreen_items": [],
            "notes": "prompt-refine failed; fell back cleanly to draft_prompt.",
            "draft_prompt": draft_prompt,
            "refined_prompt": draft_prompt,
        }
        report_path.write_text(json.dumps(fallback_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return draft_prompt, fallback_report
