"""Single-round 8-frame high-detail VLM visual motion audit and bounded geometric repair for proxy guides."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

from .media import FPS, extract, inspect_video
from .proxy_physics import resolve_proxy_collisions

INSTRUCTIONS_PATH = Path(__file__).with_name("instructions") / "proxy-visual-review.md"

SCHEMA = {
    "type": "object",
    "properties": {
        "passed": {"type": "boolean"},
        "severity": {"type": "string", "enum": ["none", "minor", "severe"]},
        "issues": {"type": "array", "items": {"type": "string"}},
        "hide_entity_ids": {"type": "array", "items": {"type": "string"}},
        "entity_nudges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string"},
                    "dx": {"type": "number"},
                    "dy": {"type": "number"},
                    "dz": {"type": "number"},
                    "dyaw_deg": {"type": "number"},
                    "frame_start": {"type": "integer"},
                    "frame_end": {"type": "integer"},
                },
                "required": ["entity_id", "dx", "dy", "dz", "dyaw_deg", "frame_start", "frame_end"],
                "additionalProperties": False,
            },
        },
        "camera_nudge": {
            "type": "object",
            "properties": {
                "dx": {"type": "number"},
                "dy": {"type": "number"},
                "dz": {"type": "number"},
                "target_dx": {"type": "number"},
                "target_dy": {"type": "number"},
                "target_dz": {"type": "number"},
                "dfov": {"type": "number"},
            },
            "required": ["dx", "dy", "dz", "target_dx", "target_dy", "target_dz", "dfov"],
            "additionalProperties": False,
        },
    },
    "required": ["passed", "severity", "issues", "hide_entity_ids", "entity_nudges", "camera_nudge"],
    "additionalProperties": False,
}


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _build_proxy_sheet(proxy_video: Path, out_path: Path) -> list[int]:
    count, _ = inspect_video(proxy_video)
    if count <= 0:
        raise RuntimeError(f"Proxy video has no frames: {proxy_video}")
    n_tiles = min(8, count)
    if n_tiles == 1:
        indices = [0]
    else:
        indices = sorted({round(i * (count - 1) / (n_tiles - 1)) for i in range(n_tiles)})
    while len(indices) < n_tiles:
        for cand in range(count):
            if cand not in indices:
                indices.append(cand)
                if len(indices) == n_tiles:
                    break
        indices.sort()
    raw_dir = out_path.parent / "frames"
    frames = extract(proxy_video, indices, raw_dir)

    cols, rows = 4, 2
    tw, th = 320, 180
    hdr = 22
    sheet = Image.new("RGB", (tw * cols, (th + hdr) * rows), (16, 20, 28))
    draw = ImageDraw.Draw(sheet)
    for idx, fn in enumerate(indices[:8]):
        img_path = frames.get(fn)
        if not img_path or not img_path.is_file():
            continue
        col, row = idx % cols, idx // cols
        x0, y0 = col * tw, row * (th + hdr)
        draw.text((x0 + 8, y0 + 4), f"#{idx + 1} f{fn:03d} ({fn / FPS:.1f}s)", fill=(232, 238, 248))
        im = Image.open(img_path).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(im, (x0, y0 + hdr))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=88)
    return indices


def _compact_context(world: dict, plan: dict) -> str:
    shot = plan["shots"][0]
    visible = set(shot.get("visible_scene_ids") or [shot["scene_id"]])
    hidden = set(shot.get("hidden_entity_ids") or ())
    tracked = {t["entity_id"]: t["keys"] for t in shot.get("tracks", ())}
    rows = []
    for ent in world.get("entities", ()):
        eid = ent["id"]
        if eid.endswith("_shell") or eid in hidden:
            continue
        if eid not in tracked and ent.get("scene_id") not in visible:
            continue
        if ent.get("structure_type") in ("room", "terrain", "floor"):
            continue
        pos = tracked[eid][0]["position"] if eid in tracked else ent["position"]
        tag = "tracked" if eid in tracked else "static"
        rows.append(
            f"- {eid} ({ent.get('kind')}, {tag}, color={ent.get('color') or '-'}, "
            f"pos={[round(float(v), 2) for v in pos]}, size={[round(float(v), 2) for v in ent['size']]})"
        )
    cam = shot["camera"][0]
    cam_line = (
        f"Camera f0: position={[round(float(v), 2) for v in cam['position']]}, "
        f"target={[round(float(v), 2) for v in cam['target']]}, fov={round(float(cam['fov']), 1)}"
    )
    parts = [
        INSTRUCTIONS_PATH.read_text(encoding="utf-8").strip(),
        "",
        f"Shot description: {shot.get('description') or plan.get('prompt', '')}",
        f"Identity IDs expected: {shot.get('identity_ids', [])}",
        cam_line,
        "Visible entities:",
        *(rows[:35]),
    ]
    return "\n".join(parts)


def apply_visual_patch(world: dict, plan: dict, verdict: dict) -> tuple[dict, dict, bool]:
    """Apply clamped geometric edits from proxy visual audit, then re-run collision solver."""
    patched_world = copy.deepcopy(world)
    patched_plan = copy.deepcopy(plan)
    entities = {e["id"]: e for e in patched_world.get("entities", ())}
    shot = patched_plan["shots"][0]
    tracks = {t["entity_id"]: t["keys"] for t in shot.get("tracks", ())}
    changed = False

    hidden = set(shot.get("hidden_entity_ids") or ())
    for eid in verdict.get("hide_entity_ids") or ():
        ent = entities.get(eid)
        if ent and ent.get("kind") != "architecture" and eid not in hidden:
            hidden.add(eid)
            changed = True
    if changed:
        shot["hidden_entity_ids"] = sorted(hidden)

    for nudge in verdict.get("entity_nudges") or ():
        eid = nudge.get("entity_id")
        ent = entities.get(eid)
        if not ent or ent.get("kind") == "architecture":
            continue
        dx = _clamp(nudge.get("dx", 0.0), -1.5, 1.5)
        dy = _clamp(nudge.get("dy", 0.0), -0.5, 0.5)
        dz = _clamp(nudge.get("dz", 0.0), -1.5, 1.5)
        dyaw = math.radians(_clamp(nudge.get("dyaw_deg", 0.0), -180.0, 180.0))
        if abs(dx) < 1e-4 and abs(dy) < 1e-4 and abs(dz) < 1e-4 and abs(dyaw) < 1e-4:
            continue
        f_start = int(nudge.get("frame_start", -1))
        f_end = int(nudge.get("frame_end", -1))
        if eid in tracks:
            hit_any = False
            for key in tracks[eid]:
                kf = int(key["frame"])
                if f_start >= 0 and kf < f_start:
                    continue
                if f_end >= 0 and kf > f_end:
                    continue
                key["position"] = [
                    round(float(key["position"][0]) + dx, 4),
                    round(float(key["position"][1]) + dy, 4),
                    round(float(key["position"][2]) + dz, 4),
                ]
                key["yaw"] = round(float(key.get("yaw", 0.0)) + dyaw, 4)
                hit_any = True
            if not hit_any:
                continue
        else:
            ent["position"] = [
                round(float(ent["position"][0]) + dx, 4),
                round(float(ent["position"][1]) + dy, 4),
                round(float(ent["position"][2]) + dz, 4),
            ]
            ent["yaw"] = round(float(ent.get("yaw", 0.0)) + dyaw, 4)
        changed = True

    cn = verdict.get("camera_nudge")
    if isinstance(cn, dict):
        cdx = _clamp(cn.get("dx", 0.0), -1.2, 1.2)
        cdy = _clamp(cn.get("dy", 0.0), -1.2, 1.2)
        cdz = _clamp(cn.get("dz", 0.0), -1.2, 1.2)
        tdx = _clamp(cn.get("target_dx", 0.0), -1.2, 1.2)
        tdy = _clamp(cn.get("target_dy", 0.0), -1.2, 1.2)
        tdz = _clamp(cn.get("target_dz", 0.0), -1.2, 1.2)
        dfov = _clamp(cn.get("dfov", 0.0), -12.0, 12.0)
        if any(abs(v) >= 1e-4 for v in (cdx, cdy, cdz, tdx, tdy, tdz, dfov)):
            for ckey in shot.get("camera", ()):
                ckey["position"] = [
                    round(float(ckey["position"][0]) + cdx, 4),
                    round(float(ckey["position"][1]) + cdy, 4),
                    round(float(ckey["position"][2]) + cdz, 4),
                ]
                ckey["target"] = [
                    round(float(ckey["target"][0]) + tdx, 4),
                    round(float(ckey["target"][1]) + tdy, 4),
                    round(float(ckey["target"][2]) + tdz, 4),
                ]
                ckey["fov"] = round(_clamp(float(ckey["fov"]) + dfov, 28.0, 82.0), 3)
            changed = True

    if changed:
        patched_plan, _ = resolve_proxy_collisions(patched_world, patched_plan)
    return patched_world, patched_plan, changed


def review_and_refine_proxy(agent, attempt: Path, world: dict, plan: dict, variant: Path, decoded: Path,
                            renderer, *, appearance=None):
    """Run MuJoCo LLM closed-loop director (default) or legacy Three.js 8-frame visual audit."""
    attempt = Path(attempt).resolve()
    proxy_video = Path(variant) / "proxy.mp4"
    receipt_path = attempt / "proxy-visual-review.json"

    from .geometry import use_mujoco_renderer
    if use_mujoco_renderer():
        from .mujoco_agent import run_mujoco_director
        try:
            _session, updated_world, updated_plan, mj_receipt = run_mujoco_director(
                agent, attempt, world, plan, appearance=appearance, max_rounds=3, run_initial_physics=True,
            )
        except Exception as exc:
            report = {"renderer": "mujoco", "passed": True, "error": str(exc), "refined": False}
            receipt_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            return world, plan, variant, decoded, report

        changed = bool(mj_receipt.get("tool_count", 0) > 0 or mj_receipt.get("auto_fixes"))
        last_verdict = (mj_receipt["rounds"][-1]["verdict"] if mj_receipt.get("rounds") else {"passed": True, "issues": []})
        report = {
            "renderer": "mujoco",
            "mujoco_director": mj_receipt,
            "verdict": last_verdict,
            "refined": False,
        }
        if changed:
            revised_variant = attempt / "simulation" / "mujoco-refined"
            revised_variant.mkdir(parents=True, exist_ok=True)
            try:
                revised_video = renderer(updated_world, updated_plan, revised_variant)
                if Path(revised_video).is_file() and Path(revised_video).stat().st_size > 0:
                    frames = extract(revised_video, [0], revised_variant / "decoded-opening")
                    rev_decoded = frames.get(0)
                    if rev_decoded and rev_decoded.is_file():
                        report["refined"] = True
                        report["revised_variant"] = str(revised_variant)
                        receipt_path.write_text(
                            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                        )
                        return updated_world, updated_plan, revised_variant, rev_decoded, report
            except Exception as exc:
                report["refine_error"] = str(exc)

        receipt_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return updated_world, updated_plan, variant, decoded, report

    if not proxy_video.is_file():
        return world, plan, variant, decoded, {"skipped": True, "reason": "missing_proxy"}

    sheet_path = attempt / "proxy-visual-review" / "sheet.jpg"
    try:
        sampled = _build_proxy_sheet(proxy_video, sheet_path)
        prompt = _compact_context(world, plan)
        if hasattr(agent, "review_proxy_visual"):
            verdict = agent.review_proxy_visual(prompt, SCHEMA, [sheet_path])
        else:
            verdict = agent._request("proxy-visual-review", prompt, SCHEMA, [sheet_path], "high")
    except Exception as exc:
        report = {"passed": True, "error": str(exc), "refined": False}
        receipt_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return world, plan, variant, decoded, report

    report = {
        "sampled_frames": sampled,
        "sheet": str(sheet_path),
        "verdict": verdict,
        "refined": False,
    }
    if not verdict.get("passed") and verdict.get("severity") == "severe":
        patched_world, patched_plan, changed = apply_visual_patch(world, plan, verdict)
        if changed:
            revised_variant = attempt / "simulation" / "visual-refined"
            revised_variant.mkdir(parents=True, exist_ok=True)
            try:
                revised_video = renderer(patched_world, patched_plan, revised_variant)
                if Path(revised_video).is_file() and Path(revised_video).stat().st_size > 0:
                    frames = extract(revised_video, [0], revised_variant / "decoded-opening")
                    rev_decoded = frames.get(0)
                    if rev_decoded and rev_decoded.is_file():
                        report["refined"] = True
                        report["revised_variant"] = str(revised_variant)
                        receipt_path.write_text(
                            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                        )
                        return patched_world, patched_plan, revised_variant, rev_decoded, report
            except Exception as exc:
                report["refine_error"] = str(exc)

    receipt_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return world, plan, variant, decoded, report
