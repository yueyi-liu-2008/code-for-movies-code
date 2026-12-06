"""Offline unit tests for automated benchmark runner, check_cuts integration, and multimodal judge."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from PIL import Image

from movie.agent import InvalidStructuredOutput
from movie.eval_benchmark import (
    REPO_ROOT,
    _select_judge_frames,
    compute_expected_cuts,
    compute_rubric_scores,
    evaluate_cuts_for_item,
    extract_judge_frames,
    judge_item,
    load_benchmark_items,
    load_judge_templates,
    run_benchmark,
    run_check_cuts,
    run_judge_standalone,
)
from movie.genericity_audit import discover_benchmark_dir
from movie.pipeline import InvalidModelData


def _find_real_benchmark_dir() -> Path | None:
    return discover_benchmark_dir()


def _make_sample_item(
    item_id: str = "T1-sample-item",
    *,
    track: str = "A_occlusion",
    duration: float = 8.0,
    cut_times: list[float] | None = None,
    segments: list[dict] | None = None,
    occlusion_windows: list | None = None,
    occlusion_samples: list | None = None,
) -> dict:
    cuts = [3.0] if cut_times is None else list(cut_times)
    segs = segments or [{"duration": duration, "cut_times": cuts}]
    timeline_cuts = []
    offset = 0.0
    for seg in segs:
        for t in seg.get("cut_times", []):
            abs_t = offset + float(t)
            timeline_cuts.append({
                "segment_seconds": float(t),
                "absolute_seconds": abs_t,
                "frame": round(abs_t * 24),
            })
        offset += float(seg["duration"])
    return {
        "id": item_id,
        "track": track,
        "name": f"Sample {item_id}",
        "duration": duration,
        "segments": segs,
        "cut_times": cuts,
        "total_cuts": len(timeline_cuts),
        "occlusion_windows": occlusion_windows or [],
        "timeline": {
            "fps": 24,
            "total_frames": round(duration * 24),
            "cuts": timeline_cuts,
            "occlusion_samples": occlusion_samples or [],
        },
        "prompt": f"Generic prompt for {item_id}.",
        "must": ["Check one stays consistent", "Check two stays consistent"],
        "hard_fail": ["Fatal continuity break"],
        "common_failures": ["identity_drift"],
        "judge_focus": "Inspect endpoints and cut frames.",
    }


def _create_fake_benchmark_dir(root: Path) -> Path:
    (root / "eval").mkdir(parents=True, exist_ok=True)
    (root / "tools").mkdir(parents=True, exist_ok=True)
    (root / "eval" / "judge-prompts.md").write_text(
        "\n".join([
            "# Judge Prompts",
            "",
            "## 通用裁决模板",
            "```text",
            "Item: {ITEM_ID}",
            "Focus: {FOCUS}",
            "Checks:\n{MUST_LIST}",
            "```",
            "",
            "## 遮挡轨专用附加指令",
            "```text",
            "Occlusion check rule.",
            "```",
            "",
            "## 切镜轨专用附加指令",
            "```text",
            "Cut check rule.",
            "```",
            "",
            "## 世界轨专用附加指令",
            "```text",
            "World check rule.",
            "```",
            "",
            "## 跨时间轨专用附加指令",
            "```text",
            "Time span check rule.",
            "```",
        ]),
        encoding="utf-8",
    )
    return root


def _make_synthetic_cut_video(path: Path, *, duration_s: float = 4.0, cut_times: list[float] = ()) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise unittest.SkipTest("ffmpeg is required for synthetic video creation")
    # Build distinct solid colors across segments separated by cut_times.
    colors = ["red", "blue", "green", "yellow", "purple"]
    points = [0.0, *sorted(cut_times), duration_s]
    inputs = []
    filters = []
    for idx, (t0, t1) in enumerate(zip(points, points[1:])):
        seg_dur = max(0.2, t1 - t0)
        color = colors[idx % len(colors)]
        inputs.extend(["-f", "lavfi", "-i", f"color=c={color}:s=160x90:r=24:d={seg_dur:.3f}"])
        filters.append(f"[{idx}:v]")
    if len(points) - 1 == 1:
        cmd = [ffmpeg, "-y", "-nostdin", "-hide_banner", "-v", "error", *inputs, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    else:
        filter_str = "".join(filters) + f"concat=n={len(points) - 1}:v=1:a=0[v]"
        cmd = [
            ffmpeg, "-y", "-nostdin", "-hide_banner", "-v", "error",
            *inputs, "-filter_complex", filter_str, "-map", "[v]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ]
    subprocess.run(cmd, check=True, capture_output=True)
    return path


class _MockJudgeAgent:
    def __init__(self, handler):
        self.model = "gemini-4-neon-low"
        self.reasoning_effort = "low"
        self.handler = handler
        self.calls = []

    def _request(self, stage, prompt, schema, images, detail):
        self.calls.append({
            "stage": stage,
            "prompt": prompt,
            "schema": schema,
            "images": [Path(p) for p in images],
            "detail": detail,
        })
        return self.handler(stage, prompt, schema, images, detail)


class EvalBenchmarkCliAndValidationTests(unittest.TestCase):
    def test_cli_help_and_unknown_flags_clean_exit(self) -> None:
        cmds = (
            [sys.executable, str(REPO_ROOT / "movie" / "eval_benchmark.py"), "--help"],
            [sys.executable, "-m", "movie", "eval", "--help"],
            [sys.executable, "-m", "movie", "benchmark", "--help"],
            [sys.executable, "-m", "movie", "judge", "--help"],
        )
        for cmd in cmds:
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=20)
            self.assertEqual(proc.returncode, 0, f"cmd={cmd} stderr={proc.stderr}")
            self.assertNotIn("Traceback", proc.stderr)

        for sub in ("eval", "benchmark", "judge"):
            bad = subprocess.run(
                [sys.executable, "-m", "movie", sub, "--definitely-unknown-flag-m4"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertNotIn("Traceback", bad.stderr)

    def test_load_benchmark_items_strict_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Missing file
            with self.assertRaises(FileNotFoundError):
                load_benchmark_items(tmp_path / "missing.jsonl")

            # Empty file
            empty = tmp_path / "empty.jsonl"
            empty.write_text("\n   \n", encoding="utf-8")
            with self.assertRaises(InvalidModelData):
                load_benchmark_items(empty)

            # Corrupt JSON & NaN
            corrupt = tmp_path / "corrupt.jsonl"
            corrupt.write_text("{not valid json\n", encoding="utf-8")
            with self.assertRaises(InvalidModelData):
                load_benchmark_items(corrupt)

            nan_file = tmp_path / "nan.jsonl"
            row = _make_sample_item()
            nan_file.write_text(json.dumps(row).replace("8.0", "NaN") + "\n", encoding="utf-8")
            with self.assertRaises(InvalidModelData):
                load_benchmark_items(nan_file)

            # Duplicate ID
            dup = tmp_path / "dup.jsonl"
            dup.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaises(InvalidModelData):
                load_benchmark_items(dup)

            # Missing required field
            missing_field = dict(row)
            del missing_field["hard_fail"]
            mf_path = tmp_path / "missing_field.jsonl"
            mf_path.write_text(json.dumps(missing_field) + "\n", encoding="utf-8")
            with self.assertRaises(InvalidModelData):
                load_benchmark_items(mf_path)

            # Invalid track
            bad_track = dict(row, track="Z_unknown")
            bt_path = tmp_path / "bad_track.jsonl"
            bt_path.write_text(json.dumps(bad_track) + "\n", encoding="utf-8")
            with self.assertRaises(InvalidModelData):
                load_benchmark_items(bt_path)

            # Unknown --ids filter
            valid_path = tmp_path / "valid.jsonl"
            valid_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_benchmark_items(valid_path, ids=["NONEXISTENT-99"])

            # CLI rejects empty/corrupt JSONL cleanly without Traceback
            bench = _create_fake_benchmark_dir(tmp_path / "bench")
            (bench / "tools" / "check_cuts.py").write_text("# stub\n", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-m", "movie", "eval", "--benchmark-dir", str(bench), "--items", str(corrupt), "--dry-run"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn("Traceback", proc.stderr)

    def test_load_benchmark_items_rejects_path_traversal_ids_and_bad_occlusion_windows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bench = _create_fake_benchmark_dir(tmp_path / "bench")
            (bench / "tools" / "check_cuts.py").write_text("# stub\n", encoding="utf-8")
            vid = tmp_path / "vid.mp4"
            vid.write_bytes(b"fake-video")

            for bad_id in ("../escape", "foo/bar", "foo\\bar", "..", ".", "id\x00bad", " lead"):
                row = _make_sample_item(item_id=bad_id)
                bad_jsonl = tmp_path / "bad_id.jsonl"
                bad_jsonl.write_text(json.dumps(row) + "\n", encoding="utf-8")
                with self.assertRaises(InvalidModelData, msg=f"Expected rejection for id={bad_id!r}"):
                    load_benchmark_items(bad_jsonl)

            # Reject path traversal via --item-json in standalone helper and CLI
            bad_item_json = tmp_path / "bad_item.json"
            bad_item_json.write_text(json.dumps(_make_sample_item(item_id="../escape")), encoding="utf-8")
            with self.assertRaises(InvalidModelData):
                run_judge_standalone(video_path=vid, item_json=bad_item_json, benchmark_dir=bench)

            proc = subprocess.run(
                [
                    sys.executable, "-m", "movie", "judge",
                    "--video", str(vid),
                    "--item-json", str(bad_item_json),
                    "--benchmark-dir", str(bench),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn("Traceback", proc.stderr)

            # Reject invalid / out-of-range 4-element occlusion_windows seg_idx
            for bad_win in ([2, 1.0, 2.0, "oob"], [-1, 1.0, 2.0, "neg"], [True, 1.0, 2.0, "bool"]):
                bad_occ_row = _make_sample_item(
                    "T9-bad-occ",
                    duration=8.0,
                    segments=[{"duration": 4.0, "cut_times": []}, {"duration": 4.0, "cut_times": []}],
                    occlusion_windows=[bad_win],
                )
                occ_jsonl = tmp_path / "bad_occ.jsonl"
                occ_jsonl.write_text(json.dumps(bad_occ_row) + "\n", encoding="utf-8")
                with self.assertRaises(InvalidModelData, msg=f"Expected rejection for window={bad_win!r}"):
                    load_benchmark_items(occ_jsonl)

            oob_item = _make_sample_item(
                "T9-oob",
                duration=8.0,
                segments=[{"duration": 4.0, "cut_times": []}, {"duration": 4.0, "cut_times": []}],
                occlusion_windows=[[2, 1.0, 2.0, "oob"]],
            )
            with self.assertRaises(ValueError):
                _select_judge_frames(oob_item, 192, [], time_range=(0.0, 4.0))


class CheckCutsIntegrationTests(unittest.TestCase):
    def test_zero_cut_and_multi_segment_check_cuts_real_tool(self) -> None:
        real_bench = _find_real_benchmark_dir()
        if real_bench is None:
            self.skipTest("Benchmark directory not found")
        tool_path = real_bench / "tools" / "check_cuts.py"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 0-cut item must pass --expect "," (not "") and pass cleanly
            zero_vid = _make_synthetic_cut_video(tmp_path / "zero.mp4", duration_s=2.0, cut_times=[])
            res_zero = run_check_cuts(zero_vid, [], check_cuts_path=tool_path)
            self.assertEqual(res_zero["verdict"], "pass")
            self.assertEqual(res_zero["cut_score"], 100.0)
            self.assertEqual(res_zero["expected_seconds"], [])

            # Single-segment cut item: matching cut -> pass, mismatched -> exit 1 parsed cleanly
            cut_vid = _make_synthetic_cut_video(tmp_path / "cut.mp4", duration_s=4.0, cut_times=[2.0])
            res_hit = run_check_cuts(cut_vid, [2.0], check_cuts_path=tool_path)
            self.assertEqual(res_hit["verdict"], "pass")
            self.assertEqual(res_hit["cut_score"], 100.0)

            res_miss = run_check_cuts(cut_vid, [1.0], check_cuts_path=tool_path)
            self.assertEqual(res_miss["verdict"], "fail")
            self.assertLess(res_miss["cut_score"], 100.0)

            # Multi-segment timeline absolute cuts + per-segment diagnostic check
            multi_item = _make_sample_item(
                "T2-multi",
                track="D_time",
                duration=4.0,
                cut_times=[1.0],
                segments=[{"duration": 2.0, "cut_times": []}, {"duration": 2.0, "cut_times": [1.0]}],
            )
            self.assertEqual(compute_expected_cuts(multi_item), [3.0])
            self.assertEqual(compute_expected_cuts(multi_item, include_segment_boundaries=True), [2.0, 3.0])

            run_dir = tmp_path / "run_multi"
            seg1_att = run_dir / "segment-01" / "attempt-01"
            seg2_att = run_dir / "segment-02" / "attempt-01"
            seg1_att.mkdir(parents=True)
            seg2_att.mkdir(parents=True)
            _make_synthetic_cut_video(seg1_att / "video.mp4", duration_s=2.0, cut_times=[])
            _make_synthetic_cut_video(seg2_att / "video.mp4", duration_s=2.0, cut_times=[1.0])
            film = _make_synthetic_cut_video(run_dir / "film.mp4", duration_s=4.0, cut_times=[2.0, 3.0])

            eval_res = evaluate_cuts_for_item(
                film,
                multi_item,
                run_dir=run_dir,
                check_cuts_path=tool_path,
                include_segment_boundaries=True,
            )
            self.assertEqual(eval_res["verdict"], "pass")
            self.assertEqual(len(eval_res.get("segment_cut_checks", [])), 2)

    def test_check_cuts_rejects_exit_2_and_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            vid = tmp_path / "dummy.mp4"
            vid.write_bytes(b"fake")
            bad_tool = tmp_path / "check_cuts.py"
            bad_tool.write_text("import sys; sys.stderr.write('arg err'); sys.exit(2)\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_check_cuts(vid, [1.0], check_cuts_path=bad_tool)

            bad_json_tool = tmp_path / "check_cuts_bad_json.py"
            bad_json_tool.write_text("print('not-json')\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_check_cuts(vid, [], check_cuts_path=bad_json_tool)


class JudgeAndRubricTests(unittest.TestCase):
    def test_frame_extraction_samples_occlusion_cuts_and_renders_sheets(self) -> None:
        item = _make_sample_item(
            "T1-occ",
            duration=6.0,
            cut_times=[3.0],
            occlusion_samples=[{"start_frame": 24, "end_frame": 40, "note": "pass"}],
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            vid = tmp_path / "clip.mp4"
            vid.write_bytes(b"video-bytes")

            def fake_extract(_video, frames, directory):
                directory.mkdir(parents=True, exist_ok=True)
                out = {}
                for f in frames:
                    p = directory / f"{f:04d}.png"
                    Image.new("RGB", (160, 90), (20, 40, 80)).save(p)
                    out[f] = p
                return out

            with patch("movie.eval_benchmark.inspect_video", return_value=(144, [72])), \
                 patch("movie.eval_benchmark.extract", side_effect=fake_extract):
                sampled, sheets = extract_judge_frames(vid, item, tmp_path / "out")

            self.assertIn(24, sampled)
            self.assertIn(40, sampled)
            self.assertIn(71, sampled)
            self.assertIn(72, sampled)
            self.assertIn(73, sampled)
            self.assertTrue(sheets)
            for sheet in sheets:
                self.assertTrue(sheet.is_file())
                with Image.open(sheet) as im:
                    self.assertGreater(im.width, 0)

    def test_judge_rubric_hard_fail_zeroing_and_e_composite_min_rule(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bench = _create_fake_benchmark_dir(tmp_path / "bench")
            vid = tmp_path / "film.mp4"
            vid.write_bytes(b"fake")

            def fake_extract(_video, frames, directory):
                directory.mkdir(parents=True, exist_ok=True)
                out = {}
                for f in frames:
                    p = directory / f"{f:04d}.png"
                    Image.new("RGB", (120, 68), (10, 20, 30)).save(p)
                    out[f] = p
                return out

            # 1. Standard item + hard_fail zeroing
            item_a = _make_sample_item("T1-a", track="A_occlusion", duration=6.0, cut_times=[3.0])
            agent_hf = _MockJudgeAgent(lambda *_a: {
                "item_id": "T1-a",
                "must": [
                    {"check": "Check one stays consistent", "result": "PASS", "note": ""},
                    {"check": "Check two stays consistent", "result": "PASS", "note": ""},
                ],
                "hard_fail_triggered": True,
                "hard_fail_note": "Mirrored detail",
                "failure_labels": ["细节翻面"],
            })
            with patch("movie.eval_benchmark.inspect_video", return_value=(144, [72])), \
                 patch("movie.eval_benchmark.extract", side_effect=fake_extract):
                res_hf = judge_item(vid, item_a, benchmark_dir=bench, output_dir=tmp_path / "j1", agent=agent_hf)
            self.assertEqual(res_hf["content_score"], 0.0)
            self.assertEqual(agent_hf.calls[0]["detail"], "high")
            self.assertIn("Occlusion check rule.", agent_hf.calls[0]["prompt"])
            scores_hf = compute_rubric_scores(
                content_score=res_hf["content_score"],
                cut_score=100.0,
                hard_fail_triggered=True,
                has_cuts=True,
            )
            self.assertEqual(scores_hf, {"content_score": 0.0, "total_score": 0.0})

            # 2. 0-cut vs with-cut scoring formulas
            self.assertEqual(
                compute_rubric_scores(content_score=50.0, cut_score=100.0, hard_fail_triggered=False, has_cuts=False),
                {"content_score": 50.0, "total_score": 50.0},
            )
            self.assertEqual(
                compute_rubric_scores(content_score=50.0, cut_score=100.0, hard_fail_triggered=False, has_cuts=True),
                {"content_score": 50.0, "total_score": 65.0},
            )

            # 3. E_composite multi-segment minimum rule
            item_e = _make_sample_item(
                "E9-comp",
                track="E_composite",
                duration=8.0,
                cut_times=[2.0, 2.0],
                segments=[{"duration": 4.0, "cut_times": [2.0]}, {"duration": 4.0, "cut_times": [2.0]}],
                occlusion_windows=[[0, 0.5, 1.0, "occ"]],
            )
            seg_call_idx = {"n": 0}

            def composite_handler(*_a):
                seg_call_idx["n"] += 1
                if seg_call_idx["n"] == 1:
                    return {
                        "item_id": "E9-comp",
                        "must": [
                            {"check": "Check one stays consistent", "result": "PASS", "note": ""},
                            {"check": "Check two stays consistent", "result": "PASS", "note": ""},
                        ],
                        "hard_fail_triggered": False,
                        "hard_fail_note": "",
                        "failure_labels": [],
                    }
                return {
                    "item_id": "E9-comp",
                    "must": [
                        {"check": "Check one stays consistent", "result": "PASS", "note": ""},
                        {"check": "Check two stays consistent", "result": "FAIL", "note": "drift"},
                    ],
                    "hard_fail_triggered": False,
                    "hard_fail_note": "",
                    "failure_labels": ["身份漂移"],
                }

            agent_e = _MockJudgeAgent(composite_handler)
            with patch("movie.eval_benchmark.inspect_video", return_value=(192, [48, 144])), \
                 patch("movie.eval_benchmark.extract", side_effect=fake_extract):
                res_e = judge_item(vid, item_e, benchmark_dir=bench, output_dir=tmp_path / "je", agent=agent_e)
            self.assertEqual(len(agent_e.calls), 2)
            # Seg 1 scored 100.0, Seg 2 scored 50.0 -> min = 50.0
            self.assertEqual(res_e["content_score"], 50.0)
            self.assertEqual(res_e["failure_labels"], ["身份漂移"])

    def test_judge_rejects_malformed_or_mismatched_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bench = _create_fake_benchmark_dir(tmp_path / "bench")
            vid = tmp_path / "film.mp4"
            vid.write_bytes(b"fake")
            item = _make_sample_item("T1-bad", track="B_cut", duration=4.0, cut_times=[2.0])

            def fake_extract(_video, frames, directory):
                directory.mkdir(parents=True, exist_ok=True)
                out = {}
                for f in frames:
                    p = directory / f"{f:04d}.png"
                    Image.new("RGB", (120, 68), (10, 20, 30)).save(p)
                    out[f] = p
                return out

            bad_cases = (
                {"ok": True},  # wrong schema
                {
                    "item_id": "WRONG-ID",
                    "must": [
                        {"check": "c1", "result": "PASS", "note": ""},
                        {"check": "c2", "result": "PASS", "note": ""},
                    ],
                    "hard_fail_triggered": False,
                    "hard_fail_note": "",
                    "failure_labels": [],
                },
                {
                    "item_id": "T1-bad",
                    "must": [{"check": "only-one", "result": "PASS", "note": ""}],
                    "hard_fail_triggered": False,
                    "hard_fail_note": "",
                    "failure_labels": [],
                },
                {
                    "item_id": "T1-bad",
                    "must": [
                        {"check": "c1", "result": "MAYBE", "note": ""},
                        {"check": "c2", "result": "PASS", "note": ""},
                    ],
                    "hard_fail_triggered": False,
                    "hard_fail_note": "",
                    "failure_labels": [],
                },
            )
            for idx, payload in enumerate(bad_cases):
                agent = _MockJudgeAgent(lambda *_a, p=payload: p)
                with patch("movie.eval_benchmark.inspect_video", return_value=(96, [48])), \
                     patch("movie.eval_benchmark.extract", side_effect=fake_extract):
                    with self.assertRaises(InvalidStructuredOutput):
                        judge_item(vid, item, benchmark_dir=bench, output_dir=tmp_path / f"bad-{idx}", agent=agent)

    def test_real_judge_prompts_md_loads_all_four_track_addenda(self) -> None:
        real_bench = _find_real_benchmark_dir()
        if real_bench is None:
            self.skipTest("Benchmark directory not found")
        templates = load_judge_templates(real_bench)
        self.assertIn("{ITEM_ID}", templates["generic_template"])
        self.assertEqual(set(templates["track_addenda"]), {"A_occlusion", "B_cut", "C_world", "D_time"})

    def test_select_judge_frames_4_element_occlusion_windows_segment_offset(self) -> None:
        # 4-segment E_composite item without occlusion_samples:
        # segment 2 (0-based index) starts at 20.0s, so [2, 6.6, 7.4, "..."] maps to 26.6s-27.4s (frames 638..658).
        comp_item = _make_sample_item(
            "E9-four-seg",
            track="E_composite",
            duration=40.0,
            cut_times=[4.0, 5.0, 3.5, 6.0],
            segments=[
                {"duration": 10.0, "cut_times": [4.0]},
                {"duration": 10.0, "cut_times": [5.0]},
                {"duration": 10.0, "cut_times": [3.5]},
                {"duration": 10.0, "cut_times": [6.0]},
            ],
            occlusion_windows=[[2, 6.6, 7.4, "seg3 occlusion"]],
            occlusion_samples=[],
        )
        # Use max_frames=10 on seg1 to verify priority frames 156,158,168,178,180 are never injected into seg1.
        seg1_frames = _select_judge_frames(comp_item, 960, [], time_range=(0.0, 10.0), max_frames=10)
        for wrong_frame in (156, 158, 168, 178, 180):
            self.assertNotIn(wrong_frame, seg1_frames)

        # Even with default max_frames=24, seg1 must not receive priority frames 158, 168, 178, 180 from seg3.
        seg1_full = _select_judge_frames(comp_item, 960, [], time_range=(0.0, 10.0))
        for wrong_frame in (158, 168, 178, 180):
            self.assertNotIn(wrong_frame, seg1_full)

        # Segment 3 (20.0s-30.0s) MUST include offset occlusion priority frames around 638..658.
        seg3_frames = _select_judge_frames(comp_item, 960, [], time_range=(20.0, 30.0))
        for expected_frame in (636, 638, 648, 658, 660):
            self.assertIn(expected_frame, seg3_frames)

        # 3-element occlusion_windows entries remain absolute seconds (seg_offset = 0.0).
        abs_item = _make_sample_item(
            "E9-abs-win",
            track="E_composite",
            duration=40.0,
            cut_times=[4.0, 5.0, 3.5, 6.0],
            segments=[
                {"duration": 10.0, "cut_times": [4.0]},
                {"duration": 10.0, "cut_times": [5.0]},
                {"duration": 10.0, "cut_times": [3.5]},
                {"duration": 10.0, "cut_times": [6.0]},
            ],
            occlusion_windows=[[26.6, 27.4, "abs seg3 occlusion"]],
            occlusion_samples=[],
        )
        abs_seg1 = _select_judge_frames(abs_item, 960, [], time_range=(0.0, 10.0), max_frames=10)
        for wrong_frame in (156, 158, 168, 178, 180):
            self.assertNotIn(wrong_frame, abs_seg1)
        abs_seg3 = _select_judge_frames(abs_item, 960, [], time_range=(20.0, 30.0))
        for expected_frame in (636, 638, 648, 658, 660):
            self.assertIn(expected_frame, abs_seg3)

        # Dynamically verify against the real 4-segment composite benchmark item when available.
        real_bench = _find_real_benchmark_dir()
        if real_bench is not None:
            real_items = load_benchmark_items(real_bench / "eval" / "items.jsonl")
            real_comp = next(
                (it for it in real_items if len(it.get("segments", [])) == 4 and it.get("occlusion_windows")),
                None,
            )
            if real_comp is not None:
                real_seg1 = _select_judge_frames(real_comp, 960, [], time_range=(0.0, 10.0))
                for wrong_frame in (156, 158, 168, 178, 180):
                    self.assertNotIn(wrong_frame, real_seg1)
                real_seg3 = _select_judge_frames(real_comp, 960, [], time_range=(20.0, 30.0))
                for expected_frame in (636, 638, 648, 658, 660):
                    self.assertIn(expected_frame, real_seg3)


class BenchmarkRunnerTests(unittest.TestCase):
    def test_dry_run_and_runner_failure_isolation_concurrency_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bench = _create_fake_benchmark_dir(tmp_path / "bench")
            tool = bench / "tools" / "check_cuts.py"
            tool.write_text(
                "import json, sys\n"
                "print(json.dumps({'video': sys.argv[1], 'fps': 24, 'frame_count': 96, "
                "'expected_seconds': [2.0], 'detected_frames': [48], 'detected_seconds': [2.0], "
                "'detected_sources': {'48': 'scdet'}, 'cuts': [], 'extra_cuts': [], 'cut_score': 100.0, 'verdict': 'pass'}))\n",
                encoding="utf-8",
            )
            items = [
                _make_sample_item("T1-ok-1", track="A_occlusion", duration=4.0, cut_times=[2.0]),
                _make_sample_item("T2-fail", track="B_cut", duration=4.0, cut_times=[2.0]),
                _make_sample_item("T3-ok-2", track="C_world", duration=4.0, cut_times=[]),
            ]
            items_path = bench / "eval" / "items.jsonl"
            items_path.write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")

            # Dry run
            dry_scorecard = tmp_path / "dry.json"
            dry = run_benchmark(
                benchmark_dir=bench,
                items_path=items_path,
                output_dir=tmp_path / "runs",
                scorecard_out=dry_scorecard,
                dry_run=True,
                phase="baseline",
                granularity="high",
            )
            self.assertTrue(dry["dry_run"])
            self.assertEqual(dry["item_count"], 3)
            self.assertTrue(dry_scorecard.is_file())

            # Bounded concurrency + failure isolation
            lock = threading.Lock()
            active = {"now": 0, "peak": 0}
            seen_opts = []

            def fake_pipeline_runner(item, item_dir, *, video_provider, opening_provider, granularity, timeout, resume):
                with lock:
                    active["now"] += 1
                    active["peak"] = max(active["peak"], active["now"])
                    seen_opts.append((item["id"], video_provider, opening_provider, granularity, resume))
                try:
                    time.sleep(0.05)
                    if item["id"] == "T2-fail":
                        raise RuntimeError("Simulated pipeline failure")
                    item_dir.mkdir(parents=True, exist_ok=True)
                    film = item_dir / "film.mp4"
                    film.write_bytes(b"fake-video")
                    return film
                finally:
                    with lock:
                        active["now"] -= 1

            def fake_extract(_video, frames, directory):
                directory.mkdir(parents=True, exist_ok=True)
                out = {}
                for f in frames:
                    p = directory / f"{f:04d}.png"
                    Image.new("RGB", (120, 68), (15, 25, 35)).save(p)
                    out[f] = p
                return out

            def make_agent(_eval_dir):
                def handler(_stage, prompt, _schema, _images, _detail):
                    for it in items:
                        if f"评测条目：{it['id']}" in prompt or f"Item: {it['id']}" in prompt:
                            iid = it["id"]
                            break
                    else:
                        iid = "T1-ok-1"
                    return {
                        "item_id": iid,
                        "must": [
                            {"check": "c1", "result": "PASS", "note": ""},
                            {"check": "c2", "result": "PASS" if iid == "T1-ok-1" else "FAIL", "note": "n"},
                        ],
                        "hard_fail_triggered": False,
                        "hard_fail_note": "",
                        "failure_labels": [],
                    }
                return _MockJudgeAgent(handler)

            out_dir = tmp_path / "batch_out"
            scorecard_path = tmp_path / "scorecard.json"
            with patch("movie.eval_benchmark.inspect_video", return_value=(96, [48])), \
                 patch("movie.eval_benchmark.extract", side_effect=fake_extract):
                scorecard = run_benchmark(
                    benchmark_dir=bench,
                    items_path=items_path,
                    output_dir=out_dir,
                    scorecard_out=scorecard_path,
                    phase="baseline",
                    workers=2,
                    granularity="high",
                    video_provider="ark",
                    opening_provider="ark",
                    agent_factory=make_agent,
                    pipeline_runner=fake_pipeline_runner,
                    check_cuts_path=tool,
                )

            self.assertLessEqual(active["peak"], 2)
            self.assertEqual(scorecard["phase"], "baseline")
            self.assertTrue(scorecard["automated"])
            self.assertEqual(scorecard["manual_edits"], 0)
            self.assertEqual(scorecard["ok_count"], 2)
            self.assertEqual(scorecard["error_count"], 1)
            self.assertEqual(scorecard["failed_items"][0]["item_id"], "T2-fail")
            self.assertTrue(scorecard_path.is_file())
            by_id = {row["item_id"]: row for row in scorecard["items"]}
            self.assertEqual(by_id["T1-ok-1"]["total_score"], 100.0)
            self.assertEqual(by_id["T3-ok-2"]["total_score"], 50.0)
            self.assertEqual(by_id["T2-fail"]["status"], "error")

            # Verify --resume skips completed T1-ok-1 and T3-ok-2 and only retries T2-fail
            retried = []

            def resume_runner(item, item_dir, **_kw):
                retried.append(item["id"])
                item_dir.mkdir(parents=True, exist_ok=True)
                film = item_dir / "film.mp4"
                film.write_bytes(b"recovered-video")
                return film

            with patch("movie.eval_benchmark.inspect_video", return_value=(96, [48])), \
                 patch("movie.eval_benchmark.extract", side_effect=fake_extract):
                resumed = run_benchmark(
                    benchmark_dir=bench,
                    items_path=items_path,
                    output_dir=out_dir,
                    scorecard_out=scorecard_path,
                    resume=True,
                    workers=1,
                    agent_factory=make_agent,
                    pipeline_runner=resume_runner,
                    check_cuts_path=tool,
                )
            self.assertEqual(retried, ["T2-fail"])
            self.assertEqual(resumed["ok_count"], 3)
            self.assertEqual(resumed["error_count"], 0)

            # Verify --eval-only on existing films without invoking pipeline_runner
            with patch("movie.eval_benchmark.inspect_video", return_value=(96, [48])), \
                 patch("movie.eval_benchmark.extract", side_effect=fake_extract):
                eval_only = run_benchmark(
                    benchmark_dir=bench,
                    items_path=items_path,
                    output_dir=out_dir,
                    scorecard_out=scorecard_path,
                    eval_only=True,
                    workers=1,
                    agent_factory=make_agent,
                    pipeline_runner=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not run pipeline")),
                    check_cuts_path=tool,
                )
            self.assertEqual(eval_only["ok_count"], 3)

            # Verify standalone judge helper with --item-json
            item_json = tmp_path / "single.json"
            item_json.write_text(json.dumps(items[0]), encoding="utf-8")
            with patch("movie.eval_benchmark.inspect_video", return_value=(96, [48])), \
                 patch("movie.eval_benchmark.extract", side_effect=fake_extract):
                standalone = run_judge_standalone(
                    video_path=out_dir / "T1-ok-1" / "film.mp4",
                    item_json=item_json,
                    benchmark_dir=bench,
                    output=tmp_path / "standalone.json",
                    agent=make_agent(tmp_path),
                    check_cuts_path=tool,
                )
            self.assertEqual(standalone["total_score"], 100.0)
            self.assertTrue((tmp_path / "standalone.json").is_file())

            # Verify CLI judge rejects unknown item-id cleanly without Traceback
            bad_judge = subprocess.run(
                [
                    sys.executable, "-m", "movie", "judge",
                    "--video", str(out_dir / "T1-ok-1" / "film.mp4"),
                    "--item-id", "UNKNOWN-999",
                    "--benchmark-dir", str(bench),
                    "--items", str(items_path),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertNotEqual(bad_judge.returncode, 0)
            self.assertNotIn("Traceback", bad_judge.stderr)

    def test_cli_judge_and_benchmark_eval_only_positive_flow_with_fake_agentapi(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bench = _create_fake_benchmark_dir(tmp_path / "bench")
            real_bench = _find_real_benchmark_dir()
            if real_bench is not None and (real_bench / "tools" / "check_cuts.py").is_file():
                shutil.copy2(real_bench / "tools" / "check_cuts.py", bench / "tools" / "check_cuts.py")
            else:
                (bench / "tools" / "check_cuts.py").write_text(
                    "import json, sys\n"
                    "expect = [] if sys.argv[sys.argv.index('--expect') + 1] == ',' else [float(x) for x in sys.argv[sys.argv.index('--expect') + 1].split(',')]\n"
                    "print(json.dumps({'video': sys.argv[1], 'fps': 24, 'frame_count': 96, "
                    "'expected_seconds': expect, 'detected_frames': [round(t*24) for t in expect], "
                    "'detected_seconds': expect, 'detected_sources': {}, 'cuts': [], 'extra_cuts': [], "
                    "'cut_score': 100.0, 'verdict': 'pass'}))\n",
                    encoding="utf-8",
                )

            item_cut = _make_sample_item("T1-cli-cut", track="B_cut", duration=4.0, cut_times=[2.0])
            item_zero = _make_sample_item("T2-cli-zero", track="A_occlusion", duration=2.0, cut_times=[])
            items_path = bench / "eval" / "items.jsonl"
            items_path.write_text(json.dumps(item_cut) + "\n" + json.dumps(item_zero) + "\n", encoding="utf-8")

            runs_dir = tmp_path / "runs"
            (runs_dir / "T1-cli-cut").mkdir(parents=True)
            (runs_dir / "T2-cli-zero").mkdir(parents=True)
            vid_cut = _make_synthetic_cut_video(runs_dir / "T1-cli-cut" / "film.mp4", duration_s=4.0, cut_times=[2.0])
            _make_synthetic_cut_video(runs_dir / "T2-cli-zero" / "film.mp4", duration_s=2.0, cut_times=[])

            fake_agentapi = tmp_path / "fake_agentapi.py"
            fake_agentapi.write_text(
                f"#!{sys.executable}\n"
                "import json, re, sys\n"
                "from pathlib import Path\n"
                "assert 'new-conversation' in sys.argv, sys.argv\n"
                "assert any(a == '--model=gemini-4-neon-low' for a in sys.argv), sys.argv\n"
                "prompt = sys.argv[-1]\n"
                "m_file = re.search(r'Read the full stage prompt and schema from (\\S+)', prompt)\n"
                "if m_file:\n"
                "    prompt = Path(m_file.group(1)).read_text(encoding='utf-8')\n"
                "m_id = re.search(r'^Item:\\s*(\\S+)', prompt, re.MULTILINE)\n"
                "assert m_id, 'Missing Item line in prompt'\n"
                "item_id = m_id.group(1)\n"
                "checks = []\n"
                "in_checks = False\n"
                "for ln in prompt.splitlines():\n"
                "    if ln.strip() == 'Checks:':\n"
                "        in_checks = True\n"
                "        continue\n"
                "    if in_checks:\n"
                "        m_chk = re.match(r'^\\d+\\.\\s+(.+)$', ln.strip())\n"
                "        if m_chk:\n"
                "            checks.append(m_chk.group(1).strip())\n"
                "        else:\n"
                "            break\n"
                "assert len(checks) == 2, f'Unexpected checks parsed: {checks}'\n"
                "payload = {\n"
                "    'item_id': item_id,\n"
                "    'must': [{'check': c, 'result': 'PASS', 'note': 'verified'} for c in checks],\n"
                "    'hard_fail_triggered': False,\n"
                "    'hard_fail_note': '',\n"
                "    'failure_labels': [],\n"
                "}\n"
                "print(json.dumps({\n"
                "    'conversationId': 'conv-stub-1',\n"
                "    'response': {\n"
                "        'status': 'completed',\n"
                "        'output': json.dumps(payload),\n"
                "        'usage': {'input_tokens': 120, 'output_tokens': 45, 'total_tokens': 165, 'models': ['gemini-4-neon-low']},\n"
                "    },\n"
                "}))\n",
                encoding="utf-8",
            )
            os.chmod(fake_agentapi, 0o755)

            env = os.environ.copy()
            env["CODE_MOVIES_AGENTAPI_BIN"] = str(fake_agentapi)
            env["ANTIGRAVITY_APP_DATA_DIR"] = str(tmp_path / "app_data")

            # 1. Positive `python3 -m movie judge` CLI flow
            judge_out = tmp_path / "judge_out.json"
            judge_proc = subprocess.run(
                [
                    sys.executable, "-m", "movie", "judge",
                    "--video", str(vid_cut),
                    "--item-id", "T1-cli-cut",
                    "--benchmark-dir", str(bench),
                    "--items", str(items_path),
                    "--output", str(judge_out),
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(judge_proc.returncode, 0, f"stderr={judge_proc.stderr}\nstdout={judge_proc.stdout}")
            self.assertNotIn("Traceback", judge_proc.stderr)
            judge_payload = json.loads(judge_proc.stdout)
            self.assertEqual(judge_payload["status"], "ok")
            self.assertEqual(judge_payload["item_id"], "T1-cli-cut")
            self.assertEqual(judge_payload["total_score"], 100.0)
            self.assertEqual(judge_payload["judge"]["model"], "gemini-4-neon-low")
            self.assertEqual(judge_payload["judge"]["reasoning_effort"], "low")
            self.assertTrue(judge_out.is_file())
            self.assertTrue((tmp_path / ".judge_out-frames" / "judge-usage.jsonl").is_file())

            # 2. Positive `python3 -m movie benchmark --eval-only` CLI flow
            scorecard_out = tmp_path / "scorecard.json"
            bench_proc = subprocess.run(
                [
                    sys.executable, "-m", "movie", "benchmark",
                    "--benchmark-dir", str(bench),
                    "--items", str(items_path),
                    "--output-dir", str(runs_dir),
                    "--scorecard-out", str(scorecard_out),
                    "--eval-only",
                    "--workers", "2",
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(bench_proc.returncode, 0, f"stderr={bench_proc.stderr}\nstdout={bench_proc.stdout}")
            self.assertNotIn("Traceback", bench_proc.stderr)
            scorecard = json.loads(bench_proc.stdout)
            self.assertEqual(scorecard["ok_count"], 2)
            self.assertEqual(scorecard["error_count"], 0)
            self.assertEqual(scorecard["mean_total_score"], 100.0)
            self.assertEqual(scorecard["mean_content_score"], 100.0)
            self.assertEqual(scorecard["mean_cut_score"], 100.0)
            self.assertTrue(scorecard_out.is_file())


if __name__ == "__main__":
    unittest.main()
