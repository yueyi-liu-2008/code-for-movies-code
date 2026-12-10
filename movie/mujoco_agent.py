"""Closed-loop LLM <-> MuJoCo physics & white-model blocking director."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .mujoco_engine import MuJoCoSceneSession

INSTRUCTIONS_PATH = Path(__file__).with_name("instructions") / "mujoco-director.md"

# Strict single-type JSON schema (no union type lists, compatible with movie.agent validator).
SCHEMA = {
    "type": "object",
    "properties": {
        "observed_video_summary": {"type": "string"},
        "expectations_met": {"type": "boolean"},
        "passed": {"type": "boolean"},
        "severity": {"type": "string", "enum": ["none", "minor", "severe"]},
        "visual_defects": {"type": "array", "items": {"type": "string"}},
        "issues": {"type": "array", "items": {"type": "string"}},
        "tool_calls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "tool": {
                        "type": "string",
                        "enum": [
                            "set_person_pose",
                            "perform_action",
                            "attach_prop",
                            "release_prop",
                            "apply_impulse",
                            "place_on_surface",
                            "nudge_entity",
                            "open_door",
                            "hide_entity",
                            "set_camera",
                        ],
                    },
                    "entity_id": {"type": "string"},
                    "target_entity": {"type": "string"},
                    "pose": {"type": "string"},
                    "mode": {"type": "string"},
                    "dx": {"type": "number"},
                    "dy": {"type": "number"},
                    "dz": {"type": "number"},
                    "dyaw_deg": {"type": "number"},
                    "target_dx": {"type": "number"},
                    "target_dy": {"type": "number"},
                    "target_dz": {"type": "number"},
                    "dfov": {"type": "number"},
                    "frame_start": {"type": "integer"},
                    "frame_end": {"type": "integer"},
                },
                "required": [
                    "tool",
                    "entity_id",
                    "target_entity",
                    "pose",
                    "mode",
                    "dx",
                    "dy",
                    "dz",
                    "dyaw_deg",
                    "target_dx",
                    "target_dy",
                    "target_dz",
                    "dfov",
                    "frame_start",
                    "frame_end",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": [
        "observed_video_summary",
        "expectations_met",
        "passed",
        "severity",
        "visual_defects",
        "issues",
        "tool_calls",
    ],
    "additionalProperties": False,
}


def _build_director_prompt(
    session: MuJoCoSceneSession,
    physics_report: dict[str, Any],
    round_idx: int,
    *,
    previous_edits: list[dict[str, Any]] | None = None,
    is_final_verify: bool = False,
) -> str:
    shot = session.shots[0]
    visible = set(shot.get("visible_scene_ids") or [shot["scene_id"]])
    hidden = set(shot.get("hidden_entity_ids") or ())
    tracked = {t["entity_id"]: t["keys"] for t in shot.get("tracks", ())}

    entity_rows: list[str] = []
    for ent in session.world.get("entities", ()):
        eid = ent["id"]
        if eid.endswith("_shell") or eid in hidden:
            continue
        if eid not in tracked and ent.get("scene_id") not in visible:
            continue
        if ent.get("structure_type") in ("room", "terrain", "floor"):
            continue
        if eid in tracked:
            keys = tracked[eid]
            p0 = [round(float(v), 2) for v in keys[0]["position"]]
            p1 = [round(float(v), 2) for v in keys[-1]["position"]]
            pos_str = f"f{keys[0]['frame']}:{p0} -> f{keys[-1]['frame']}:{p1} ({len(keys)} keys)"
        else:
            pos_str = f"static:{[round(float(v), 2) for v in ent['position']]}"
        color = session.identity_colors.get(eid) or "-"
        entity_rows.append(
            f"- {eid} ({ent.get('kind')}, color={color}, {pos_str}, "
            f"size={[round(float(v), 2) for v in ent['size']]})"
        )

    cam = shot["camera"][0]
    cam_line = (
        f"Camera f0: pos={[round(float(v), 2) for v in cam['position']]}, "
        f"target={[round(float(v), 2) for v in cam['target']]}, fov={round(float(cam['fov']), 1)}, "
        f"keys={len(shot['camera'])}"
    )

    state_summary = {
        "round": round_idx,
        "mode": "FINAL_VIDEO_VERIFICATION_ONLY" if is_final_verify else "VIDEO_AUDIT_AND_REPAIR",
        "frame_count": session.frame_count,
        "person_poses": session.person_poses,
        "person_actions": session.person_actions,
        "attached_props": {
            k: [
                {
                    "person_id": seg["person_id"],
                    "mode": seg["mode"],
                    "frame_start": seg["frame_start"],
                    "frame_end": seg["frame_end"],
                }
                for seg in (v if isinstance(v, list) else [v])
            ]
            for k, v in session.attached_props.items()
        },
        "released_props": session.released_props,
        "previous_round_edits": previous_edits or [],
        "mujoco_physics": physics_report,
    }

    verify_note = ""
    if is_final_verify:
        verify_note = (
            "\nIMPORTANT: This is the MANDATORY POST-EDIT FINAL VIDEO VERIFICATION pass. "
            "Watch the newly rendered [Video 1] carefully from 0.0s to end and verify whether the previous edits "
            "actually achieved the shot script expectations with natural physics and zero visual regressions. "
            "Set `expectations_met` and `passed` honestly; return `tool_calls: []`."
        )
    elif previous_edits:
        verify_note = (
            "\nPOST-EDIT VERIFICATION: Previous round applied tool calls (see `previous_round_edits`). "
            "Watch the newly rendered [Video 1] from 0.0s to end to verify whether those fixes actually worked "
            "visually and physically! If everything matches expectations cleanly, set `passed: true`, "
            "`expectations_met: true`, and `tool_calls: []`; otherwise emit targeted fixes for what you still see."
        )

    parts = [
        INSTRUCTIONS_PATH.read_text(encoding="utf-8").strip(),
        verify_note,
        "",
        f"Shot description: {shot.get('description') or session.plan.get('prompt', '')}",
        f"Expected identities: {shot.get('identity_ids', [])}",
        cam_line,
        "Visible entities:",
        *(entity_rows[:40]),
        "",
        "Live MuJoCo physics & pose state (JSON):",
        json.dumps(state_summary, ensure_ascii=False, indent=2),
    ]
    return "\n".join(parts)


def _snapshot_session(session: MuJoCoSceneSession) -> dict[str, Any]:
    return {
        "world": copy.deepcopy(session.world),
        "plan": copy.deepcopy(session.plan),
        "person_poses": copy.deepcopy(session.person_poses),
        "person_actions": copy.deepcopy(session.person_actions),
        "attached_props": copy.deepcopy(session.attached_props),
        "released_props": copy.deepcopy(session.released_props),
        "placed_props": copy.deepcopy(session.placed_props),
        "lowering_ik_windows": copy.deepcopy(session.lowering_ik_windows),
        "cum_detour_xy": copy.deepcopy(session._cum_detour_xy),
        "prop_dynamics": copy.deepcopy(session.prop_dynamics),
        "impulses": copy.deepcopy(session.impulses),
    }


def _restore_session(session: MuJoCoSceneSession, snap: dict[str, Any]) -> None:
    session.world = copy.deepcopy(snap["world"])
    session.plan = copy.deepcopy(snap["plan"])
    session.shots = session.plan["shots"]
    session.person_poses = copy.deepcopy(snap["person_poses"])
    session.person_actions = copy.deepcopy(snap["person_actions"])
    session.attached_props = copy.deepcopy(snap["attached_props"])
    session.released_props = copy.deepcopy(snap["released_props"])
    session.placed_props = copy.deepcopy(snap.get("placed_props") or {})
    session.lowering_ik_windows = copy.deepcopy(snap.get("lowering_ik_windows") or {})
    session._cum_detour_xy = copy.deepcopy(snap.get("cum_detour_xy") or {})
    session.prop_dynamics = copy.deepcopy(snap["prop_dynamics"])
    session.impulses = copy.deepcopy(snap["impulses"])
    session.rebuild()
    session.simulate()


def _physics_defect_score(report: dict[str, Any]) -> float:
    """Unified physical defect score combining penetrations, blocked actors/props, flying props, walk issues, and missed grasps."""
    pen_n = int(report.get("penetration_count", 0))
    max_d = float(report.get("max_penetration_m", 0.0))
    blk_a = sum(float(b.get("max_lag_m", 0.0)) for b in (report.get("blocked_actors") or ()))
    blk_p = sum(float(b.get("max_lag_m", 0.0)) for b in (report.get("blocked_props") or ()))
    fly_p = sum(12.0 + float(fp.get("max_drift_m", 0.0)) * 6.0 for fp in (report.get("flying_props") or ()))
    walk_w = 3.0 * len(report.get("walk_issues") or ())
    gaps = sum(max(0.0, float(g.get("gap_cm", 0.0)) - 6.0) * 0.08 for g in (report.get("grasp_gaps") or ()))
    cam_b = 4.0 if report.get("camera_blocker") else 0.0
    return pen_n * 2.0 + max_d * 40.0 + blk_a * 14.0 + blk_p * 10.0 + fly_p + walk_w + gaps + cam_b


def _is_physics_clean(report: dict[str, Any]) -> bool:
    """True only when penetrations, blocked actors/props, flying props, walk issues, camera blockers, and detached grasps are all clear."""
    pen_ok = int(report.get("penetration_count", 0)) == 0 or float(report.get("max_penetration_m", 0.0)) < 0.022
    blk_a_ok = not any(float(b.get("max_lag_m", 0.0)) >= 0.20 for b in (report.get("blocked_actors") or ()))
    blk_p_ok = not any(float(b.get("max_lag_m", 0.0)) >= 0.22 for b in (report.get("blocked_props") or ()))
    fly_ok = not (report.get("flying_props") or ())
    walk_ok = not (report.get("walk_issues") or ())
    gap_ok = not any(float(g.get("gap_cm", 0.0)) > 8.0 for g in (report.get("grasp_gaps") or ()))
    cam_ok = not report.get("camera_blocker")
    return pen_ok and blk_a_ok and blk_p_ok and fly_ok and walk_ok and gap_ok and cam_ok


def run_mujoco_director(
    agent: Any,
    attempt_dir: Path,
    world: dict,
    plan: dict,
    *,
    appearance: dict | None = None,
    max_rounds: int = 3,
    run_initial_physics: bool = True,
) -> tuple[MuJoCoSceneSession, dict, dict, dict[str, Any]]:
    """
    Build a live MuJoCo scene session, run exact collision + snag telemetry + native 8-frame preview,
    and let the LLM interactively invoke MuJoCo tools in a true closed loop (verifying post-edit strips
    whenever penetrations, blocked actors/props, or detached grasps remain!).

    Returns (session, updated_world, updated_plan, audit_receipt).
    """
    audit_dir = Path(attempt_dir) / "mujoco-director"
    audit_dir.mkdir(parents=True, exist_ok=True)

    session = MuJoCoSceneSession(
        world,
        plan,
        appearance=appearance,
        run_initial_physics=run_initial_physics,
    )
    if run_initial_physics:
        session.auto_unstick_blocked(max_iters=3)
    initial_report = session.inspect_physics(sample_step=12, min_depth=0.018)
    current_report = initial_report

    rounds_log: list[dict[str, Any]] = []
    final_video_audit: dict[str, Any] | None = None
    last_edits_applied: list[dict[str, Any]] = []
    last_pre_edit_snap: dict[str, Any] | None = None
    last_pre_edit_severity: str = "none"
    needs_final_video_verify = False

    if agent is not None and max_rounds > 0:
        for r in range(1, max_rounds + 1):
            video_path = audit_dir / f"round-{r:02d}-preview.mp4"
            strip_path = audit_dir / f"round-{r:02d}-before.jpg"
            pc = current_report["penetration_count"]
            mp = current_report["max_penetration_m"]
            bn = len(current_report.get("blocked_actors") or ())
            session.render_preview_video(video_path, width=640, height=360)
            session.render_preview_strip(
                strip_path,
                title=f"MuJoCo Director R{r} (pen={pc}, max={mp}m, blk={bn})",
            )
            prompt = _build_director_prompt(
                session,
                current_report,
                r,
                previous_edits=last_edits_applied if r > 1 else None,
            )
            verdict = agent.direct_mujoco_scene(prompt, SCHEMA, [video_path, strip_path])
            tool_calls = list(verdict.get("tool_calls") or [])[:8]

            round_rec: dict[str, Any] = {
                "round": r,
                "video": str(video_path),
                "strip": str(strip_path),
                "before_physics": current_report,
                "verdict": verdict,
                "executed": [],
                "rolled_back": False,
                "post_unstick_fixes": [],
            }

            # If we ALREADY watched the latest rendered video and it passed both visual expectations and physics, stop!
            if not tool_calls:
                round_rec["after_physics"] = current_report
                rounds_log.append(round_rec)
                final_video_audit = {
                    "round": r,
                    "video": str(video_path),
                    "strip": str(strip_path),
                    "observed_video_summary": verdict.get("observed_video_summary", ""),
                    "expectations_met": bool(verdict.get("expectations_met", verdict.get("passed", False))),
                    "passed": bool(verdict.get("passed", False)),
                    "severity": verdict.get("severity", "none"),
                    "visual_defects": list(verdict.get("visual_defects") or ()),
                    "issues": list(verdict.get("issues") or ()),
                }
                needs_final_video_verify = False
                break

            snap = _snapshot_session(session)
            before_score = _physics_defect_score(current_report)
            before_max_lag = max(
                (float(b.get("max_lag_m", 0.0)) for b in (current_report.get("blocked_actors") or ())),
                default=0.0,
            )

            executed = session.execute_tool_calls(tool_calls)
            # Automatically clear any physical obstacle snag created by new choreography/paths before grading!
            post_unstick = session.auto_unstick_blocked(max_iters=2)
            after_report = session.inspect_physics(sample_step=12, min_depth=0.018)
            after_score = _physics_defect_score(after_report)
            after_max_lag = max(
                (float(b.get("max_lag_m", 0.0)) for b in (after_report.get("blocked_actors") or ())),
                default=0.0,
            )

            # Safety guard: roll back if LLM edits severely worsened penetrations OR introduced a severe snag!
            pen_worsened = (
                after_report["max_penetration_m"] > max(0.035, current_report["max_penetration_m"] + 0.030)
                and after_report["penetration_count"] >= current_report["penetration_count"]
            )
            snag_worsened = (
                after_max_lag > max(0.45, before_max_lag + 0.30)
                and after_score > before_score + 4.0
            )
            if pen_worsened or snag_worsened:
                _restore_session(session, snap)
                round_rec["rolled_back"] = True
                round_rec["rollback_reason"] = "penetration_worsened" if pen_worsened else "actor_snag_worsened"
                round_rec["rejected_after_physics"] = after_report
                round_rec["executed"] = executed
                round_rec["after_physics"] = current_report
                rounds_log.append(round_rec)
                last_edits_applied = [{"rolled_back": round_rec["rollback_reason"], "attempted": len(tool_calls)}]
                # The video watched at the start of this rolled-back round IS the exact kept state!
                final_video_audit = {
                    "round": r,
                    "video": str(video_path),
                    "strip": str(strip_path),
                    "observed_video_summary": verdict.get("observed_video_summary", ""),
                    "expectations_met": bool(verdict.get("expectations_met", verdict.get("passed", False))),
                    "passed": bool(verdict.get("passed", False)),
                    "severity": verdict.get("severity", "none"),
                    "visual_defects": list(verdict.get("visual_defects") or ()),
                    "issues": list(verdict.get("issues") or ()),
                    "kept_after_rollback": True,
                }
                needs_final_video_verify = False
                continue

            round_rec["executed"] = executed
            round_rec["post_unstick_fixes"] = post_unstick
            round_rec["after_physics"] = after_report
            last_pre_edit_snap = snap
            last_pre_edit_severity = str(verdict.get("severity") or "none")
            last_edits_applied = [
                {"tool": tc.get("tool"), "entity_id": tc.get("entity_id"), "target_entity": tc.get("target_entity"), "pose_or_mode": tc.get("pose") or tc.get("mode")}
                for tc in tool_calls
            ]
            current_report = after_report
            rounds_log.append(round_rec)
            # NEVER exit blindly right after applying edits! Next round (or mandatory final verify pass) MUST
            # render the updated MP4 video and watch it to confirm the edits actually look right!
            needs_final_video_verify = True

        # MANDATORY Post-Edit Rendered-Video Verification: if the final editing round executed tools,
        # render the resulting MP4 video and have the VLM WATCH IT to confirm expectations are met
        # (and automatically roll back the final round if it introduced a severe visual regression!).
        if needs_final_video_verify:
            verify_mp4 = audit_dir / "final-verify-preview.mp4"
            verify_strip = audit_dir / "final-verify-strip.jpg"
            pc = current_report["penetration_count"]
            mp = current_report["max_penetration_m"]
            bn = len(current_report.get("blocked_actors") or ())
            session.render_preview_video(verify_mp4, width=640, height=360)
            session.render_preview_strip(
                verify_strip,
                title=f"MuJoCo Final Video Verify (pen={pc}, max={mp}m, blk={bn})",
            )
            v_prompt = _build_director_prompt(
                session,
                current_report,
                len(rounds_log) + 1,
                previous_edits=last_edits_applied,
                is_final_verify=True,
            )
            v_verdict = agent.direct_mujoco_scene(v_prompt, SCHEMA, [verify_mp4, verify_strip])
            final_video_audit = {
                "round": "final_verify",
                "video": str(verify_mp4),
                "strip": str(verify_strip),
                "observed_video_summary": v_verdict.get("observed_video_summary", ""),
                "expectations_met": bool(v_verdict.get("expectations_met", v_verdict.get("passed", False))),
                "passed": bool(v_verdict.get("passed", False)),
                "severity": v_verdict.get("severity", "none"),
                "visual_defects": list(v_verdict.get("visual_defects") or ()),
                "issues": list(v_verdict.get("issues") or ()),
                "visual_regression_rolled_back": False,
            }
            # Visual regression guard: if the final edit turned a non-severe shot into a severe visual regression,
            # automatically restore the pre-edit state!
            if (
                last_pre_edit_snap is not None
                and v_verdict.get("severity") == "severe"
                and last_pre_edit_severity != "severe"
            ):
                _restore_session(session, last_pre_edit_snap)
                current_report = session.inspect_physics(sample_step=12, min_depth=0.018)
                final_video_audit["visual_regression_rolled_back"] = True
                if rounds_log:
                    rounds_log[-1]["rolled_back"] = True
                    rounds_log[-1]["rollback_reason"] = "visual_video_regression"

    # Always render a final verified 8-frame MuJoCo preview strip after tool execution.
    final_strip = audit_dir / "final-preview-8f.jpg"
    final_blk = len(current_report.get("blocked_actors") or ())
    session.render_preview_strip(
        final_strip,
        title=f"MuJoCo Final (pen={current_report['penetration_count']}, max={current_report['max_penetration_m']}m, blk={final_blk})",
    )

    updated_world = copy.deepcopy(session.world)
    updated_plan = copy.deepcopy(session.plan)
    updated_plan["mujoco_state"] = session.export_simulation_metadata()

    receipt = {
        "renderer": "mujoco",
        "video_audited": final_video_audit is not None,
        "final_video_audit": final_video_audit,
        "auto_fixes": session.auto_fixes,
        "initial_physics": initial_report,
        "final_physics": current_report,
        "rounds": rounds_log,
        "final_strip": str(final_strip),
        "tool_count": len(session.tool_history),
    }
    (Path(attempt_dir) / "mujoco-director.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return session, updated_world, updated_plan, receipt
