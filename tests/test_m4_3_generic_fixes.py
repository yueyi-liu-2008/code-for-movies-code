"""Offline unit tests for M4.3 Phase 1 generic pipeline, white-box, camera & retry fixes."""

import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
from shutil import which
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
import warnings

import numpy as np
from PIL import Image

from movie.agent import CodexUnavailable, GoogleHarnessAgent, STAGE_TIMEOUTS
from movie.bootstrap_agent import _decode, expand, _inventory
from movie.extend_agent import _compile as extend_compile
from movie.h3 import APIError, H3Client, SensitiveContentError, SubmissionUncertain
from movie.media import FPS, ffmpeg, inspect_video, join
from movie.opening_camera import (
    _angles,
    _approximate_6dof_fit,
    _refine_local,
    _screen,
    _solve_camera_dof,
    solve_camera,
)
from movie.pipeline import (
    EMPTY_WORLD,
    InvalidModelData,
    Movie,
    PipelineError,
    UnusableVideo,
    compile_prompt,
    filter_video_references,
    read,
    valid_world,
    write,
)
from movie.structure_geometry import (
    classify_structure,
    ensure_multipart_prop,
    refine_structure,
    refine_structures,
)


class BootstrapDecodingAndSupportTests(unittest.TestCase):
    def test_decode_collapses_h3_frame_pairs_while_rejecting_invalid_tokens(self):
        decoded = _decode(
            {
                "lines": [
                    "S shop 1 H3 f0 0 0 0 400 300 400",
                    "E actor 0 person h3 f12 30 0 20 46 166 34 90 20 10",
                    "R actor [H3 f12] 0.3 0.2 0.2 0.7 | dark navy shirt",
                    "V H3 f0 actor .8 0 2 3 39 30 45 50",
                    "Z | Turns to the camera.",
                ]
            }
        )
        self.assertEqual(decoded["scenes"][0]["frame"], 0)
        self.assertEqual(decoded["entities"][0][3], 12)
        self.assertEqual(decoded["refs"][0][1], 12)
        self.assertEqual(decoded["views"][0][0], 0)
        with self.assertRaises(InvalidModelData):
            _decode({"lines": ["S shop room 0 0 0 0 400 300 400"]})

    def test_on_supports_multipart_custom_elevated_ledge_and_terrain_floor(self):
        ctx = {
            "identities": [],
            "plan": {"duration": 4, "shots": [{"scene_id": "yard"}]},
            "evidence": {"sampled_frames": [0], "frame_count": 24},
        }
        raw = _decode(
            {
                "lines": [
                    "S yard 0 0 0 0 0 800 400 800",
                    "E counter 0 custom 0 0 0 0 200 90 80 0",
                    "P counter base - box 0 42 0 190 84 74",
                    "P counter top_slab - box 0 87 0 200 6 80",
                    "E ledge 0 custom 0 250 80 0 120 5 35 0",
                    "P ledge sill - box 0 2 0 120 5 35",
                    "E ground 0 terrain 0 0 0 0 800 100 800 0",
                    "E key 0 case 0 10 88 0 20 10 15 0",
                    "E pot 0 custom 0 250 84 0 22 24 22 0",
                    "P pot body - cylinder 0 12 0 22 24 22",
                    "E lamp_post 0 custom 0 -200 2 0 20 260 20 0",
                    "P lamp_post shaft - cylinder 0 130 0 20 260 20",
                    "T key counter",
                    "T pot ledge",
                    "T lamp_post ground",
                    "V 0 counter 0.5 0 100 300 45 30 50 50",
                    "R yard 0 | Courtyard with counter and ledge.",
                    "Z | Steady end frame.",
                ]
            }
        )
        review = expand(_inventory(raw, ctx), ctx)
        by_id = {u["entity"]["id"]: u["entity"] for u in review["entity_updates"]}
        self.assertAlmostEqual(by_id["key"]["position"][1], 0.90, places=3)
        self.assertAlmostEqual(by_id["pot"]["position"][1], 0.845, places=3)
        self.assertAlmostEqual(by_id["lamp_post"]["position"][1], 0.0, places=3)
        # Single-part props (pot, lamp_post) were auto-enriched to >= 2 parts cleanly
        self.assertGreaterEqual(len(by_id["pot"]["parts"]), 2)
        self.assertGreaterEqual(len(by_id["lamp_post"]["parts"]), 2)
        valid_world({"scenes": [u["scene"] for u in review["scene_updates"]], "entities": list(by_id.values())})

    def test_on_rejects_person_support_and_cyclic_stack(self):
        ctx = {
            "identities": [],
            "plan": {"duration": 4, "shots": [{"scene_id": "room"}]},
            "evidence": {"sampled_frames": [0], "frame_count": 24},
        }
        person_support = _decode(
            {
                "lines": [
                    "S room 1 0 0 0 0 400 300 400",
                    "E hero 0 person 0 0 0 0 50 170 40 0 0 0",
                    "E box 0 case 0 0 80 0 20 20 20 0",
                    "T box hero",
                    "V 0 hero 0.7 0 0 250 45 20 50 50",
                    "R hero 0 0.2 0.1 0.3 0.7 | hero standing",
                    "Z | End.",
                ]
            }
        )
        with self.assertRaisesRegex(InvalidModelData, "solid horizontal top"):
            expand(_inventory(person_support, ctx), ctx)

        cyclic = _decode(
            {
                "lines": [
                    "S room 1 0 0 0 0 400 300 400",
                    "E box_a 0 case 0 0 0 0 40 20 40 0",
                    "E box_b 0 case 0 0 20 0 30 20 30 0",
                    "T box_a box_b",
                    "T box_b box_a",
                    "V 0 box_a 0.5 0 0 200 45 20 50 50",
                    "R room 0 | room",
                    "Z | End.",
                ]
            }
        )
        with self.assertRaisesRegex(InvalidModelData, "Cyclic contact stack"):
            expand(_inventory(cyclic, ctx), ctx)


class PropEnrichmentAndClassificationTests(unittest.TestCase):
    def test_ensure_multipart_prop_enriches_single_part_and_is_idempotent(self):
        for shape, size in (
            ("cylinder", [0.22, 3.8, 0.22]),
            ("box", [1.0, 0.12, 0.4]),
            ("box", [0.4, 0.6, 0.4]),
            ("sphere", [0.3, 0.3, 0.3]),
        ):
            ent = {
                "id": "custom_item",
                "scene_id": "s1",
                "label": "item",
                "kind": "prop",
                "position": [0, 0, 0],
                "yaw": 0,
                "size": size,
                "parts": [
                    {
                        "id": "root_part",
                        "parent_id": None,
                        "shape": shape,
                        "position": [0, size[1] / 2, 0],
                        "rotation": [0, 0, 0],
                        "size": list(size),
                    }
                ],
            }
            with self.assertRaises(InvalidModelData):
                valid_world({"scenes": [{"id": "s1", "description": "s", "enclosure": None}], "entities": [ent]})

            refined = refine_structure(ent, "medium")
            self.assertEqual(refined["parts"][0], ent["parts"][0])
            self.assertEqual(len(refined["parts"]), 3)
            self.assertEqual(refine_structure(refined, "medium"), refined)
            valid_world({"scenes": [{"id": "s1", "description": "s", "enclosure": None}], "entities": [refined]})

        # extend_agent._compile also auto-enriches 1-part custom prop cleanly
        draft = {
            "regions": [{"id": "yard", "kind": "ground", "x_cm": 0, "floor_y_cm": 0, "z_cm": 0,
                         "width_cm": 600, "height_cm": 300, "depth_cm": 600}],
            "links": [],
            "openings": [],
            "assets": [["door_threshold", "yard", "custom", 0, 0, 0, 100, 12, 30, 0, 0, 0]],
            "parts": [["door_threshold", "slab", "", "box", 0, 6, 0, 100, 12, 30]],
            "description": "Threshold slab.",
        }
        setup = extend_compile(draft, {"world": {"scenes": [], "entities": []}, "segment": {"shots": [{"scene_id": "yard"}]}})
        thresh = next(e for e in setup["entities"] if e["id"] == "door_threshold")
        self.assertGreaterEqual(len(thresh["parts"]), 2)

    def test_misclassification_guards_and_organic_site_silhouettes(self):
        plaque = {
            "id": "house_plaque",
            "scene_id": "s1",
            "kind": "prop",
            "position": [0, 1.5, 0],
            "yaw": 0,
            "size": [0.34, 0.20, 0.03],
            "parts": [
                {"id": "plate", "parent_id": None, "shape": "box", "position": [0, 0.1, 0], "rotation": [0, 0, 0], "size": [0.34, 0.20, 0.03]},
            ],
        }
        self.assertEqual(classify_structure(plaque), "custom_structure")
        refined_plaque = refine_structure(plaque, "high")
        self.assertEqual(len(refined_plaque["parts"]), 3)
        self.assertFalse(any("sg_roof" in p["id"] or "sg_win" in p["id"] for p in refined_plaque["parts"]))

        sycamore = {
            "id": "mature_sycamore",
            "scene_id": "s1",
            "kind": "architecture",
            "structure_type": "custom_structure",
            "position": [2, 0, -3],
            "yaw": 0,
            "size": [3.8, 6.0, 2.2],
            "parts": [
                {"id": "trunk", "parent_id": None, "shape": "cylinder", "position": [0, 1.4, 0], "rotation": [0, 0, 0], "size": [0.5, 2.8, 0.5]},
                {"id": "bough_1", "parent_id": None, "shape": "cylinder", "position": [0.6, 3.0, 0], "rotation": [0, 0, -0.5], "size": [0.22, 1.6, 0.22]},
                {"id": "canopy_0", "parent_id": None, "shape": "dome", "position": [0, 4.4, 0], "rotation": [0, 0, 0], "size": [3.6, 2.4, 2.2]},
            ],
        }
        # Even without explicit structure_type, tree parts classify as "tree" not "building"
        untyped_sycamore = {k: v for k, v in sycamore.items() if k != "structure_type"}
        self.assertEqual(classify_structure(untyped_sycamore), "tree")

        for eid, kind, size, expected in (
            ("facade_scaffolding", "architecture", [6.0, 5.5, 1.2], "scaffolding"),
            ("brick_wall", "architecture", [6.0, 2.2, 0.3], "wall_barrier"),
            ("roadside_pole", "prop", [0.25, 4.5, 0.25], "utility_pole"),
            ("ginkgo_tree", "architecture", [3.2, 5.0, 3.2], "tree"),
        ):
            ent = {
                "id": eid,
                "scene_id": "s1",
                "kind": kind,
                "position": [0, 0, 0],
                "yaw": 0,
                "size": size,
                "parts": [],
            }
            self.assertEqual(classify_structure(ent), expected, eid)
            low = refine_structure(ent, "low")
            med = refine_structure(ent, "medium")
            high = refine_structure(ent, "high")
            self.assertGreater(len(med["parts"]), len(low["parts"]), eid)
            self.assertGreater(len(high["parts"]), len(med["parts"]), eid)
            self.assertEqual(refine_structure(high, "high"), high, eid)
            valid_world({"scenes": [{"id": "s1", "description": "s", "enclosure": None}], "entities": [high]}, strict_pure=True)

        # Named multi-part monument should not fall back to building
        monument = {
            "id": "stone_obelisk",
            "scene_id": "s1",
            "kind": "architecture",
            "position": [0, 0, 0],
            "yaw": 0,
            "size": [2.6, 4.0, 2.6],
            "parts": [
                {"id": "base", "parent_id": None, "shape": "box", "position": [0, 0.5, 0], "rotation": [0, 0, 0], "size": [2.4, 1.0, 2.4]},
                {"id": "spire", "parent_id": None, "shape": "cone", "position": [0, 2.5, 0], "rotation": [0, 0, 0], "size": [1.4, 3.0, 1.4]},
            ],
        }
        self.assertEqual(classify_structure(monument), "custom_structure")


class FrameZeroAnchoringAndTrimmingTests(unittest.TestCase):
    def test_filter_video_references_suppresses_competing_same_scene_ref(self):
        refs = [
            {"id": "r_scene_a", "kind": "scene", "target_id": "yard"},
            {"id": "r_id_a", "kind": "identity", "target_id": "plaque"},
            {"id": "r_scene_b", "kind": "scene", "target_id": "hall"},
        ]
        seg_single = {"shots": [{"scene_id": "yard"}], "landmarks": []}
        kept_single = filter_video_references(refs, seg_single, "cut")
        self.assertEqual([r["id"] for r in kept_single], ["r_id_a", "r_scene_b"])

        seg_two_shots_continue = {"shots": [{"scene_id": "yard"}, {"scene_id": "hall"}], "landmarks": []}
        kept_cont = filter_video_references(refs, seg_two_shots_continue, "continue")
        self.assertEqual([r["id"] for r in kept_cont], ["r_id_a", "r_scene_b"])

        seg_landmarks = {
            "shots": [{"scene_id": "yard"}, {"scene_id": "hall"}],
            "landmarks": [{"id": "scaffold", "scene_id": "yard", "description": "steel frame"}],
        }
        kept_lm = filter_video_references(refs, seg_landmarks, "cut")
        self.assertEqual([r["id"] for r in kept_lm], ["r_id_a", "r_scene_b"])

        seg_two_shots_cut_no_lm = {"shots": [{"scene_id": "yard"}, {"scene_id": "hall"}], "landmarks": []}
        kept_all = filter_video_references(refs, seg_two_shots_cut_no_lm, "cut")
        self.assertEqual([r["id"] for r in kept_all], ["r_scene_a", "r_id_a", "r_scene_b"])

    def test_compile_prompt_anchors_picture_1_at_00_00(self):
        plan = {
            "duration": 4,
            "prompt": "Hold the wide frame.",
            "shots": [{"start_frame": 0, "scene_id": "yard", "description": "Wide shot.", "camera": [], "tracks": []}],
        }
        staging = {"scenes": [{"id": "yard", "enclosure": None}], "entities": [], "connections": []}
        prompt = compile_prompt(plan, [], staging, use_proxy=True, opening_transition="cut")
        self.assertIn("exact frame 0 (00:00)", prompt)
        self.assertIn("never start from or cut to <Picture 2>", prompt)

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required.")
    def test_media_join_trims_overrun_clips_to_exact_duration_frames(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1 = root / "c1.mp4"
            c2 = root / "c2.mp4"
            # Generate 97-frame (4.04s) clips like Seedance 2.5 does for 4s requests
            ffmpeg("-v", "error", "-f", "lavfi", "-i", "color=red:s=64x36:r=24",
                   "-frames:v", "97", "-c:v", "libx264", "-pix_fmt", "yuv420p", c1)
            ffmpeg("-v", "error", "-f", "lavfi", "-i", "color=blue:s=64x36:r=24",
                   "-frames:v", "97", "-c:v", "libx264", "-pix_fmt", "yuv420p", c2)
            out = root / "joined.mp4"
            join([c1, c2], out, durations=[4, 4])
            count, _ = inspect_video(out)
            self.assertEqual(count, 8 * FPS)

            (root / "story.txt").write_text("S.")
            write(root / "progress.json", {})
            m = Movie(root, Mock(), Mock())
            f = m.previous_end_frame(c1, target_duration=4)
            self.assertEqual(f.name, "0095.png")


class SegmentOnePrestageAndTimeoutTests(unittest.TestCase):
    def test_stage_timeouts_and_step_recovery_on_timeout(self):
        agent = GoogleHarnessAgent()
        self.assertEqual(agent._stage_timeout("build-first-world"), 900)
        self.assertEqual(agent._stage_timeout("review"), 900)
        self.assertEqual(agent._stage_timeout("opening-camera-features"), 900)
        self.assertEqual(agent._stage_timeout("story-plan"), 600)
        custom_agent = GoogleHarnessAgent(timeout=15)
        self.assertEqual(custom_agent._stage_timeout("build-first-world"), 15)

        # Recover complete JSON or complete build-first-world S/E/V prefix when deadline expires
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            app_dir = root / "appdata"
            img = root / "sheet.jpg"
            Image.new("RGB", (64, 64), "red").save(img)

            class TimeoutRecoverHandler(BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    return

                def do_POST(self):
                    if self.path.endswith("/GetConversation"):
                        resp = {"state": {"runState": "RUN_STATE_RUNNING"}}
                    elif self.path.endswith("/GetCascadeTrajectorySteps"):
                        resp = {
                            "steps": [
                                {
                                    "type": "CORTEX_STEP_TYPE_PLANNER_RESPONSE",
                                    "status": "CORTEX_STEP_STATUS_RUNNING",
                                    "plannerResponse": {
                                        "response": (
                                            '{"lines":["S room 1 0 0 0 0 400 300 400",'
                                            '"E hero 0 person 0 0 0 0 50 170 40 0 0 0",'
                                            '"V 0 hero 0.7 0 20 250 45 25 50 50",'
                                            '"R hero 0 0.2 0.1 0.3 0.7 | dark coat",'
                                            '"E truncated'
                                        )
                                    },
                                }
                            ]
                        }
                    elif self.path.endswith("/GetCascadeTrajectoryGeneratorMetadata"):
                        resp = {}
                    else:
                        resp = {}
                    raw = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            srv = ThreadingHTTPServer(("127.0.0.1", 0), TimeoutRecoverHandler)
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
            addr = f"127.0.0.1:{srv.server_address[1]}"

            fast_agent = GoogleHarnessAgent(binary="/mock/agentapi", timeout=0.05, poll_interval=0.01)
            schema = {
                "type": "object",
                "properties": {"lines": {"type": "array", "items": {"type": "string"}}},
                "required": ["lines"],
                "additionalProperties": False,
            }
            with patch.dict(
                os.environ,
                {
                    "ANTIGRAVITY_LS_ADDRESS": addr,
                    "ANTIGRAVITY_CSRF_TOKEN": "tok",
                    "ANTIGRAVITY_APP_DATA_DIR": str(app_dir),
                },
            ), patch(
                "movie.agent.subprocess.run",
                return_value=CompletedProcess([], 0, json.dumps({"response": {"newConversation": {"conversationId": "cid-rec"}}}), ""),
            ):
                data = fast_agent._request("build-first-world", "Reconstruct.", schema, [img], "low")
            self.assertEqual(len(data["lines"]), 4)
            self.assertTrue(data["lines"][0].startswith("S room"))

    def test_multishot_segment1_prestage_submits_opening_and_proxy_with_attempt_limit_2(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "story.txt").write_text("Two shots in one workshop.")
            write(root / "progress.json", {"segments": [], "initial_references": [], "video_provider": "ark"})

            identities = [
                {"id": "hero", "kind": "person", "prompt_name": "Hero", "color": "#e03460", "appearance": "Coat"},
            ]
            segment = {
                "duration": 8,
                "entry_transition": "opening",
                "prompt": "Hero turns around inside the workshop.",
                "shots": [
                    {"start_frame": 0, "scene_id": "room", "description": "Front view.", "identity_ids": ["hero"]},
                    {"start_frame": 96, "scene_id": "room", "description": "Reverse view.", "identity_ids": ["hero"]},
                ],
                "prepared_opening": {
                    "description": "Wide shot of Hero inside the workshop.",
                    "cameras": [
                        [{"frame": 0, "position": [0, 1.5, 3], "target": [0, 1, 0], "fov": 45}],
                        [{"frame": 96, "position": [0, 1.5, -3], "target": [0, 1, 0], "fov": 45}],
                    ],
                },
            }

            agent = Mock()
            agent.supports_initial_proxy = True

            def fake_prepare(ctx, images):
                self.assertEqual(images, [])
                return {
                    "duration": 8,
                    "prompt": segment["prompt"],
                    "shots": [
                        {
                            **s,
                            "camera": [{"frame": s["start_frame"], "position": [0, 1.5, 3], "target": [0, 1, 0], "fov": 45}],
                            "tracks": [{"entity_id": "hero", "action": "Turns.", "keys": [{"frame": s["start_frame"], "position": [0, 0, 0], "yaw": 0}]}],
                        }
                        for s in segment["shots"]
                    ],
                    "setup": {
                        "scenes": [{"id": "room", "description": "Workshop", "enclosure": None}],
                        "entities": [
                            {"id": "room_floor", "scene_id": "room", "label": "floor", "kind": "architecture",
                             "position": [0, 0, 0], "yaw": 0, "size": [6, 0.2, 6],
                             "parts": [{"id": "floor", "parent_id": None, "shape": "box", "position": [0, -0.1, 0], "rotation": [0, 0, 0], "size": [6, 0.2, 6]}]},
                            {"id": "hero", "scene_id": "room", "label": "Hero", "kind": "person",
                             "position": [0, 0, 0], "yaw": 0, "size": [0.5, 1.7, 0.4],
                             "parts": [{"id": "body", "parent_id": None, "shape": "box", "position": [0, 0.5, 0], "rotation": [0, 0, 0], "size": [0.4, 1.0, 0.4]},
                                       {"id": "head", "parent_id": "body", "shape": "sphere", "position": [0, 0.6, 0], "rotation": [0, 0, 0], "size": [0.25, 0.25, 0.25]}]},
                        ],
                        "connections": [],
                    },
                    "opening_frame": {"description": "Wide shot.", "reference_ids": []},
                    "references": [],
                }

            agent.prepare.side_effect = fake_prepare
            agent.prepare.__name__ = "prepare"
            agent.review.side_effect = lambda ctx, _imgs: {
                "observed_cuts": [96],
                "issues": [],
                "observations": "Matched reverse cut.",
                "scene_updates": [],
                "entity_updates": [],
                "reference_candidates": [
                    {"kind": "identity", "id": "hero", "frame": 0, "bbox": [0.2, 0.1, 0.3, 0.7], "view": "front", "reason": "Hero."}
                ],
            }
            agent.review.__name__ = "review"
            agent.retrieve.return_value = {"opening": [], "video": [], "selected": []}

            service = Mock()
            service.submit.return_value = "seg1-task"
            service.status.return_value = {"status": "succeeded", "content": {"url": "https://cdn.example/s1.mp4"}}
            service.download.side_effect = lambda _u, out: out.write_bytes(b"mp4") or out
            img_gen = Mock()
            img_gen.source_name = "ark-seedream"
            img_gen.generate.side_effect = lambda _d, _s, out: Image.new("RGB", (64, 64), "#556677").save(out) or out
            seed = root / "seed-frame.png"
            Image.new("RGB", (64, 64), "#112233").save(seed)

            def render_stub(_w, pl, att):
                p = att / "proxy.mp4"
                p.write_bytes(b"proxy")
                write(att / "camera_trajectory.json", {"trajectory": [{"frame": 0, **pl["shots"][0]["camera"][0]}]})
                return p

            def evidence_stub(_v, _p, pl, folder):
                f0 = folder / "output" / "0000.png"
                f0.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 64)).save(f0)
                return {"sampled_frames": [0], "frame_count": 192, "panels": ["output/0000.png"]}, [f0]

            movie = Movie(root, agent, service, image_generator=img_gen)
            with patch("movie.pipeline.render_proxy", side_effect=render_stub), \
                 patch("movie.pipeline.evidence", side_effect=evidence_stub), \
                 patch("movie.screen_guidance.screen_guidance", return_value=None), \
                 patch("movie.opening_seed.render_seed_frame", return_value=seed) as seed_mock, \
                 patch.object(movie, "render_from_photo", side_effect=lambda att, _st, pl, _op, **_kw: render_stub(None, pl, att)):
                accepted = movie.generate_segment(
                    1, segment, movie.directory / "segment-01", copy.deepcopy(EMPTY_WORLD), [],
                    transition="opening", prior_frame=None, identities=identities, identity_history={},
                    max_attempts=2,
                )
            seed_mock.assert_called_once()
            self.assertEqual(img_gen.generate.call_args.args[1], [seed])
            self.assertEqual(service.submit.call_count, 1)
            self.assertIsNotNone(service.submit.call_args.args[2])  # proxy.mp4 supplied on Seg 1!
            self.assertEqual(service.submit.call_args.kwargs["first_frame"].name, "opening-frame.png")
            self.assertEqual(len(accepted["references"]), 1)


class Camera6DofAndModerationRetryTests(unittest.TestCase):
    def test_solve_camera_recovers_changed_fov_and_prefers_static_landmarks(self):
        xyz = np.array([
            [-2.0, 0.0, -1.5], [2.0, 0.0, -1.5], [-2.0, 2.2, -1.5], [2.0, 2.2, -1.5],
            [-1.2, 0.4, 1.4], [1.2, 0.4, 1.4], [-1.2, 1.8, 1.4], [1.2, 1.8, 1.4],
            [0.0, 0.2, 2.2], [0.0, 2.0, 0.0],
        ])
        seed = {"frame": 0, "position": [0.0, 1.6, 7.0], "target": [0.0, 1.0, 0.0], "fov": 48.0}
        true_pose = {"frame": 0, "position": [1.4, 2.1, 6.2], "target": [-0.2, 1.0, 0.0], "fov": 34.0}
        obs, _ = _screen(xyz, np.array(true_pose["position"]), *_angles(true_pose), 34.0, 16 / 9)
        fitted, report = solve_camera(seed, xyz, obs)
        self.assertAlmostEqual(fitted["fov"], 34.0, delta=0.5)
        self.assertLess(report["fit_median_error_pp"], 0.1)

        # Static landmarks dominate when tracked dynamic points are shifted
        static_rows = [
            {"entity": "wall", "name": f"s{i}", "world": p.tolist(), "photo_xy": xy.tolist()}
            for i, (p, xy) in enumerate(zip(xyz[:8], obs[:8]))
        ]
        # Shift dynamic actor points wildly
        dynamic_rows = [
            {"entity": "actor", "name": f"d{i}", "world": xyz[8 + i].tolist(), "photo_xy": [10.0 + 70 * i, 85.0]}
            for i in range(2)
        ]
        result = _refine_local(seed, seed, static_rows + dynamic_rows, {"actor"}, {}, {})
        self.assertAlmostEqual(result["camera"]["fov"], 34.0, delta=0.6)

        # Approximate 6-DOF fallback succeeds when >= 5 landmarks align within 6%
        approx = _approximate_6dof_fit(seed, static_rows, {"actor"})
        self.assertIsNotNone(approx)
        self.assertEqual(approx["pose_source"], "approximate_6dof_fit")

    def test_sensitive_content_error_parsing_reroll_and_transient_retries(self):
        client = H3Client("cn", api_key="k")
        err_body = json.dumps({
            "error": {
                "code": "InputImageSensitiveContentDetected.PrivacyInformation",
                "message": "The input image 'content[1]' may contain real person.",
            }
        }).encode("utf-8")
        http_err = HTTPError("https://ark.test", 400, "Bad Request", {}, BytesIO(err_body))
        with patch.object(client, "_response_error_detail", return_value=" (InputImageSensitiveContentDetected.PrivacyInformation input image 'content[1]' may contain real person.)"), \
             patch.object(client._api_opener, "open", side_effect=http_err):
            with self.assertRaises(SensitiveContentError) as cm:
                client._json("Seedance submission", "/tasks", {"x": 1})
        self.assertEqual(cm.exception.content_index, 1)
        self.assertEqual(cm.exception.provider_code, "InputImageSensitiveContentDetected.PrivacyInformation")

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "story.txt").write_text("Portrait scene.")
            write(root / "progress.json", {"segments": [], "initial_references": [], "video_provider": "ark"})

            # 1. Transient submit retry + async failed 1-time retry + download retry in generate_video
            attempt = root / "segment-01" / "attempt-01"
            attempt.mkdir(parents=True)
            service = Mock()
            service.submit.side_effect = [
                APIError("429", status_code=429, retryable=True),
                "task-fail-1",
                "task-ok-2",
            ]
            service.status.side_effect = [
                {"status": "failed", "error": "upstream glitch"},
                {"status": "succeeded", "content": {"url": "https://cdn.example/ok.mp4"}},
            ]
            service.download.side_effect = [
                APIError("cdn reset", retryable=True),
                attempt / "video.mp4",
            ]
            def fake_dl(_u, out):
                out.write_bytes(b"mp4")
                return out
            service.download.side_effect = [
                APIError("cdn reset", retryable=True),
                fake_dl,
            ]
            # Wrap side_effect properly so second call invokes fake_dl
            dl_calls = {"n": 0}
            def dl_effect(u, out):
                dl_calls["n"] += 1
                if dl_calls["n"] == 1:
                    raise APIError("cdn reset", retryable=True)
                out.write_bytes(b"mp4")
                return out
            service.download.side_effect = dl_effect

            movie = Movie(root, Mock(), service, poll_interval=0.0)
            with patch("movie.pipeline.time.sleep"):
                out_vid = movie.generate_video(attempt, "Prompt", [], None, 4)
            self.assertTrue(out_vid.is_file())
            self.assertEqual(service.submit.call_count, 3)
            journal = read(attempt / "submission.json")
            self.assertEqual(journal["failed_retries"], 1)
            self.assertEqual(journal["prior_failed_tasks"], ["task-fail-1"])

            # Cancelled must NOT retry
            cancel_att = root / "segment-01" / "attempt-02"
            cancel_att.mkdir(parents=True)
            cancel_svc = Mock()
            cancel_svc.submit.return_value = "task-cancel"
            cancel_svc.status.return_value = {"status": "cancelled", "error": "user cancelled"}
            with self.assertRaises(UnusableVideo):
                Movie(root, Mock(), cancel_svc, poll_interval=0.0).generate_video(cancel_att, "P", [], None, 4)
            cancel_svc.submit.assert_called_once()

            # 2. SensitiveContentError reroll in generate_segment (content[1] -> regenerate opening-frame.png)
            seg_root = root / "reroll_run"
            seg_root.mkdir()
            (seg_root / "story.txt").write_text("Hero in room.")
            write(seg_root / "progress.json", {"segments": [], "initial_references": [], "video_provider": "ark"})
            agent = Mock()
            agent.prepare.return_value = {
                "duration": 4, "prompt": "Hero.",
                "shots": [{"start_frame": 0, "scene_id": "room", "description": "Hero.", "camera": [{"frame": 0, "position": [0, 1.5, 3], "target": [0, 1, 0], "fov": 45}], "tracks": []}],
                "setup": {"scenes": [], "entities": [], "connections": []},
                "opening_frame": {"description": "Close portrait of Hero.", "reference_ids": []},
                "references": [],
            }
            agent.prepare.__name__ = "prepare"
            agent.review.return_value = {
                "observed_cuts": [], "issues": [], "observations": "Good.",
                "scene_updates": [{"scene": {"id": "room", "description": "Room", "enclosure": None}, "evidence_frame": 0}],
                "entity_updates": [{"entity": {"id": "hero", "scene_id": "room", "label": "Hero", "kind": "person", "position": [0, 0, 0], "yaw": 0, "size": [0.5, 1.7, 0.4], "parts": [{"id": "b", "parent_id": None, "shape": "box", "position": [0, 0.5, 0], "rotation": [0, 0, 0], "size": [0.4, 1, 0.4]}, {"id": "h", "parent_id": "b", "shape": "sphere", "position": [0, 0.6, 0], "rotation": [0, 0, 0], "size": [0.2, 0.2, 0.2]}]}, "evidence_frame": 0, "state_note": "ok"}],
                "reference_candidates": [{"kind": "identity", "id": "hero", "frame": 0, "bbox": [0.2, 0.1, 0.3, 0.7], "view": "front", "reason": "Hero."}],
            }
            agent.review.__name__ = "review"
            agent.retrieve.return_value = {"opening": [], "video": [], "selected": []}
            rr_svc = Mock()
            rr_svc.submit.side_effect = [
                SensitiveContentError("privacy", content_index=1, provider_code="InputImageSensitiveContentDetected.PrivacyInformation"),
                "task-after-reroll",
            ]
            rr_svc.status.return_value = {"status": "succeeded", "content": {"url": "https://cdn.example/r.mp4"}}
            rr_svc.download.side_effect = lambda _u, out: out.write_bytes(b"mp4") or out
            rr_img = Mock()
            rr_img.source_name = "ark-seedream"
            rr_img.generate.side_effect = lambda desc, _s, out: Image.new("RGB", (64, 64)).save(out) or out

            def rr_ev(_v, _p, _pl, folder):
                f0 = folder / "output" / "0000.png"
                f0.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 64)).save(f0)
                return {"sampled_frames": [0], "frame_count": 96, "panels": ["output/0000.png"]}, [f0]

            rr_movie = Movie(seg_root, agent, rr_svc, image_generator=rr_img, poll_interval=0.0)
            with patch("movie.pipeline.evidence", side_effect=rr_ev):
                rr_movie.generate_segment(
                    1,
                    {"duration": 4, "entry_transition": "opening", "prompt": "Hero.",
                     "shots": [{"start_frame": 0, "scene_id": "room", "description": "Hero.", "identity_ids": ["hero"]}]},
                    rr_movie.directory / "segment-01",
                    copy.deepcopy(EMPTY_WORLD),
                    [],
                    transition="opening",
                    prior_frame=None,
                    identities=[{"id": "hero", "kind": "person", "prompt_name": "Hero", "color": "#e03460", "appearance": "Coat"}],
                    identity_history={},
                )
            self.assertEqual(rr_img.generate.call_count, 2)
            self.assertIn("non-photorealistic likeness", rr_img.generate.call_args_list[1].args[0])
            self.assertTrue((seg_root / "segment-01" / "attempt-01" / "opening-rejected-1" / "opening-frame.png").is_file())


class MidRunCanopyAndOffFrameRoleTests(unittest.TestCase):
    def test_canopy_props_never_misclassify_as_tree(self):
        stall_canopy = {
            "id": "market_canopy",
            "kind": "prop",
            "size": [2.4, 2.3, 1.6],
            "parts": [
                {"id": "canopy", "parent_id": None, "shape": "wedge", "position": [0, 2.1, 0], "rotation": [0, 0, 0], "size": [2.4, 0.2, 1.6]},
                {"id": "post_l", "parent_id": None, "shape": "cylinder", "position": [-1.1, 1.0, 0], "rotation": [0, 0, 0], "size": [0.08, 2.0, 0.08]},
            ],
        }
        umbrella = {
            "id": "rain_umbrella",
            "kind": "prop",
            "size": [1.1, 0.9, 1.1],
            "parts": [
                {"id": "canopy", "parent_id": None, "shape": "dome", "position": [0, 0.7, 0], "rotation": [0, 0, 0], "size": [1.1, 0.3, 1.1]},
                {"id": "shaft", "parent_id": "canopy", "shape": "cylinder", "position": [0, 0.35, 0], "rotation": [0, 0, 0], "size": [0.03, 0.7, 0.03]},
            ],
        }
        self.assertEqual(classify_structure(stall_canopy), "custom_structure")
        self.assertEqual(classify_structure(umbrella), "custom_structure")
        self.assertEqual(len(refine_structure(stall_canopy, "medium")["parts"]), 2)
        self.assertEqual(len(refine_structure(umbrella, "medium")["parts"]), 2)

    def test_ray_matches_and_verify_roles_allow_offframe_person_at_frame_zero(self):
        from movie.opening_camera import _ray_matches, _verify_roles

        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            photo = root / "opening.png"
            Image.new("RGB", (160, 90)).save(photo)
            scene = root / "scene.json"
            write(scene, {"shots": [], "world": {"entities": []}})
            folder = root / "round-01"
            (folder / "views").mkdir(parents=True)
            for i in range(4):
                Image.new("RGB", (160, 90)).save(folder / "views" / f"view-{i}.png")
            entities = {
                "people": [{"id": "clerk"}, {"id": "passerby"}],
                "visible_geometry": [["bench", "bench", ""]],
            }
            agent = Mock()
            agent._request.return_value = {
                "view": 0,
                "reason": "passerby off-frame at frame 0",
                "near_to_far": ["passerby", "clerk"],
                "points": [
                    {"name": "bench_fl", "view_xy": [20.0, 70.0], "photo_xy": [20.0, 70.0], "entity_id": "bench"},
                    {"name": "bench_fr", "view_xy": [80.0, 70.0], "photo_xy": [80.0, 70.0], "entity_id": "bench"},
                    {"name": "clerk_head", "view_xy": [50.0, 35.0], "photo_xy": [50.0, 35.0], "entity_id": "clerk"},
                ],
                "lines": [],
            }
            fake_hits = [[
                {"world": [-1.0, 0.8, 0.0], "entity": "bench", "sample": [20.0, 70.0]},
                {"world": [1.0, 0.8, 0.0], "entity": "bench", "sample": [80.0, 70.0]},
                {"world": [0.0, 1.5, -0.5], "entity": "clerk", "sample": [50.0, 35.0]},
            ]]
            cameras = [{"position": [0, 1.5, 3.0], "target": [0, 1.0, 0.0], "fov": 45}]
            with patch("movie.opening_camera._calibrate", side_effect=[[], fake_hits]):
                selected, matches = _ray_matches(agent, scene, cameras, photo, entities, folder)
            self.assertEqual(selected, 0)
            self.assertEqual(len(matches), 3)
            cam = {"position": [0, 1.5, 3.0], "target": [0, 1.0, 0.0], "fov": 45}
            _, _ = _screen(np.array([[0.0, 1.5, -0.5]]), np.array(cam["position"]), *_angles(cam), 45, 16 / 9)
            matches_exact = [
                {
                    "world": [0.0, 1.5, -0.5],
                    "photo_xy": _screen(np.array([[0.0, 1.5, -0.5]]), np.array(cam["position"]), *_angles(cam), 45, 16 / 9)[0][0].tolist(),
                    "entity": "clerk",
                }
            ]
            verified = _verify_roles(cam, matches_exact, {"near_to_far": ["passerby", "clerk"]}, [])
            self.assertEqual(verified["near_to_far"], ["clerk"])

    def test_fit_guided_opening_allows_opening_repair_but_not_continue(self):
        from movie.opening_camera import OpeningPhotoMismatch

        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            attempt = root / "segment-01" / "attempt-01"
            attempt.mkdir(parents=True)
            (root / "story.txt").write_text("Bench scene.")
            write(root / "progress.json", {})
            photo = attempt / "opening-frame.png"
            Image.new("RGB", (32, 32), "green").save(photo)
            opening = {
                "source": "ark-seedream",
                "description": "Bench scene.",
                "entry_transition": "opening",
                "reference_ids": [],
                "file": str(photo.relative_to(root)),
            }
            write(attempt / "opening-source.json", opening)
            staging = {"entities": [{"id": "lead", "kind": "person", "label": "Lead", "color": "#e03460"}]}
            plan = {"shots": [{"identity_ids": ["lead"]}]}
            img_gen = Mock()
            img_gen.source_name = "ark-seedream"
            img_gen.generate.side_effect = lambda _t, _s, out: Image.new("RGB", (32, 32), "blue").save(out)
            movie = Movie(root, Mock(), Mock(), image_generator=img_gen)
            seed = root / "seed.png"
            Image.new("RGB", (32, 32)).save(seed)
            calls = {"n": 0}

            def fit(_a, _w, _p, _ph, _d, **_kw):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise OpeningPhotoMismatch({"camera": {"frame": 0}, "reason": "off", "near_to_far": ["lead"]})
                return {"frame": 0}, {"fit": "ok"}

            with patch("movie.opening_camera.fit_opening_camera", side_effect=fit), \
                 patch("movie.camera_retarget.retarget_first_shot", side_effect=lambda p, c, **kw: copy.deepcopy(p)), \
                 patch("movie.opening_seed.render_seed_frame", return_value=seed):
                _, _, rep = movie.fit_guided_opening(attempt, staging, plan, copy.deepcopy(opening), [], [])
            self.assertEqual(rep["repaired_from"], opening["file"])
            img_gen.generate.assert_called_once()

    def test_sensitive_reroll_with_proxy_clears_stale_ark_video_reference(self):
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            (root / "story.txt").write_text("Two actors.")
            write(root / "progress.json", {"segments": [], "initial_references": [], "video_provider": "ark"})
            agent = Mock()
            agent.prepare.return_value = {
                "duration": 4,
                "prompt": "Cut to actor.",
                "shots": [{"start_frame": 0, "scene_id": "room", "description": "Actor.",
                           "camera": [{"frame": 0, "position": [0, 1.5, 3], "target": [0, 1, 0], "fov": 45}],
                           "tracks": []}],
                "setup": {
                    "scenes": [{"id": "room", "description": "Room", "enclosure": None}],
                    "entities": [],
                    "connections": [],
                },
                "opening_frame": {"description": "Close portrait.", "reference_ids": []},
                "references": [],
            }
            agent.prepare.__name__ = "prepare"
            agent.review.return_value = {
                "observed_cuts": [],
                "issues": [],
                "observations": "Good.",
                "scene_updates": [{"scene": {"id": "room", "description": "Room", "enclosure": None}, "evidence_frame": 0}],
                "entity_updates": [],
                "reference_candidates": [],
            }
            agent.review.__name__ = "review"
            agent.retrieve.return_value = {"opening": [], "video": [], "selected": []}

            submit_calls = {"n": 0}

            def fake_submit(_prompt, _refs, proxy_video, _dur, *, first_frame=None):
                submit_calls["n"] += 1
                manifest = Path(proxy_video).with_name("ark-video-reference.json")
                import hashlib
                digest = hashlib.sha256(Path(proxy_video).read_bytes()).hexdigest()
                if manifest.is_file():
                    bound = read(manifest)
                    if bound.get("sha256") != digest:
                        raise APIError("The published Ark reference belongs to a different local video.")
                else:
                    write(manifest, {"file": Path(proxy_video).name, "sha256": digest, "url": f"https://cdn.example/{submit_calls['n']}.mp4"})
                if submit_calls["n"] == 1:
                    raise SensitiveContentError("privacy", content_index=1, provider_code="InputImageSensitiveContentDetected.PrivacyInformation")
                return "task-ok-2"

            svc = Mock()
            svc.submit.side_effect = fake_submit
            svc.status.return_value = {"status": "succeeded", "content": {"url": "https://cdn.example/out.mp4"}}
            svc.download.side_effect = lambda _u, out: out.write_bytes(b"mp4") or out

            img = Mock()
            img.source_name = "ark-seedream"
            img.generate.side_effect = lambda _d, _s, out: Image.new("RGB", (64, 64)).save(out) or out

            proxy_counter = {"n": 0}

            def fake_render_from_photo(attempt, _staging, _plan, _opening, **_kw):
                proxy_counter["n"] += 1
                p = attempt / "proxy.mp4"
                p.write_bytes(f"proxy-v{proxy_counter['n']}".encode())
                return p

            def fake_ev(_v, _p, _pl, folder):
                f0 = folder / "output" / "0000.png"
                f0.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 64)).save(f0)
                return {"sampled_frames": [0], "frame_count": 96, "panels": ["output/0000.png"]}, [f0]

            world = {
                "scenes": [{"id": "room", "description": "Room", "enclosure": None}],
                "entities": [
                    {
                        "id": "room_floor",
                        "scene_id": "room",
                        "label": "Floor",
                        "kind": "architecture",
                        "position": [0, 0, 0],
                        "yaw": 0,
                        "size": [6, 0.2, 6],
                        "parts": [{"id": "floor", "parent_id": None, "shape": "box", "position": [0, -0.1, 0], "rotation": [0, 0, 0], "size": [6, 0.2, 6]}],
                    }
                ],
                "connections": [],
            }
            seg = {
                "duration": 4,
                "entry_transition": "cut",
                "prompt": "Cut to actor.",
                "shots": [{"start_frame": 0, "scene_id": "room", "description": "Actor.", "identity_ids": []}],
            }
            seed = root / "seed.png"
            Image.new("RGB", (64, 64)).save(seed)
            mv = Movie(root, agent, svc, image_generator=img, poll_interval=0.0)
            with patch.object(mv, "render_from_photo", side_effect=fake_render_from_photo), \
                 patch("movie.opening_seed.render_seed_frame", return_value=seed), \
                 patch("movie.screen_guidance.screen_guidance", return_value={"rows": []}), \
                 patch("movie.pipeline.evidence", side_effect=fake_ev):
                mv.generate_segment(
                    2, seg, mv.directory / "segment-02", world, [],
                    transition="cut", prior_frame=None, identities=[], identity_history={},
                )
            self.assertEqual(submit_calls["n"], 2)
            self.assertTrue((root / "segment-02" / "attempt-01" / "opening-rejected-1" / "ark-video-reference.json").is_file())

    def test_fit_opening_camera_preserves_refined_pose_when_single_anchored_opening_fails_role_tol(self):
        from movie.opening_camera import fit_opening_camera

        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            attempt = root / "segment-01" / "attempt-01"
            attempt.mkdir(parents=True)
            photo = attempt / "opening-frame.png"
            Image.new("RGB", (160, 90)).save(photo)
            write(attempt / "opening-source.json", {"entry_transition": "opening", "source": "ark-seedream"})
            seed = {"frame": 0, "position": [0.0, 1.5, 4.0], "target": [0.0, 1.0, 0.0], "fov": 45}
            sim = {
                "world": {"entities": []},
                "shots": [{
                    "camera": [seed],
                    "tracks": [{"entity_id": "lead"}],
                    "visible_scene_ids": ["s"],
                    "identity_ids": ["lead", "passerby"],
                }],
            }
            rng = np.random.default_rng(7)
            xyz = rng.uniform([-1.5, 0.2, -1.0], [1.5, 2.0, 1.0], (10, 3))
            xy = _screen(xyz, np.array(seed["position"]), *_angles(seed), 45, 16 / 9)[0]
            matches = [
                {"entity": "bench", "name": f"b{i}", "world": p.tolist(), "photo_xy": px.tolist()}
                for i, (p, px) in enumerate(zip(xyz, xy))
            ]
            # Add 1 landmark on 'lead' shifted >4pp from projection, while 'passerby' is off-frame
            matches.append({"entity": "lead", "name": "lead_head", "world": [0.0, 1.5, 0.0], "photo_xy": [60.0, 20.0]})

            def fake_ray(_a, _s, _c, _p, _e, folder):
                folder.mkdir(parents=True, exist_ok=True)
                write(folder / "observations.json", {"near_to_far": ["lead", "passerby"]})
                write(folder / "matches.json", {"selected": 0, "matches": matches, "lines": []})
                return 0, matches

            def fake_cal(_scene, folder, reqs):
                folder.mkdir(parents=True, exist_ok=True)
                for i in range(len(reqs)):
                    Image.new("RGB", (160, 90)).save(folder / f"view-{i}.png")
                return [[] for _ in reqs]

            with patch("movie.opening_camera.build_simulation", return_value=sim), \
                 patch("movie.opening_camera._role_context", return_value={"people": [{"id": "lead"}, {"id": "passerby"}], "shot": ""}), \
                 patch("movie.opening_camera._ray_matches", side_effect=fake_ray), \
                 patch("movie.opening_camera._calibrate", side_effect=fake_cal), \
                 patch("movie.camera_silhouette.photo_bounds", return_value={}):
                cam, report = fit_opening_camera(Mock(), {"entities": []}, {}, photo, attempt)
            self.assertEqual(cam["frame"], 0)
            self.assertIn("skipped_reason", report["identity_validation"])


class PropPresetGuardAndCameraNumericTests(unittest.TestCase):
    def test_prop_accessory_and_scale_guards_prevent_preset_misclassification(self):
        accessory_cases = [
            (
                "bench_tools",
                [0.18, 0.04, 0.2],
                [
                    {"id": "tool_handle_a", "parent_id": None, "shape": "cylinder", "position": [-0.04, 0.01, 0.0], "rotation": [1.57, 0.0, 0.0], "size": [0.02, 0.12, 0.02]},
                    {"id": "tool_blade_a", "parent_id": None, "shape": "cone", "position": [-0.06, 0.01, -0.08], "rotation": [-1.57, 0.0, 0.0], "size": [0.01, 0.06, 0.01]},
                ],
                {"seat", "leg_l", "backrest", "arm_l"},
            ),
            (
                "crate_key",
                [0.06, 0.02, 0.02],
                [
                    {"id": "bow", "parent_id": None, "shape": "torus", "position": [0.0, 0.01, 0.02], "rotation": [1.57, 0.0, 0.0], "size": [0.02, 0.02, 0.008]},
                    {"id": "shaft", "parent_id": "bow", "shape": "cylinder", "position": [0.0, 0.0, -0.02], "rotation": [1.57, 0.0, 0.0], "size": [0.006, 0.04, 0.006]},
                ],
                {"sg_base_skid", "sg_batten_fl", "lid"},
            ),
            (
                "barrel_lid",
                [0.5, 0.04, 0.5],
                [
                    {"id": "disc", "parent_id": None, "shape": "cylinder", "position": [0.0, 0.02, 0.0], "rotation": [0.0, 0.0, 0.0], "size": [0.5, 0.03, 0.5]},
                    {"id": "batten", "parent_id": "disc", "shape": "box", "position": [0.0, 0.02, 0.0], "rotation": [0.0, 0.0, 0.0], "size": [0.44, 0.02, 0.06]},
                ],
                {"sg_hoop_top", "sg_hoop_bot", "sg_bung"},
            ),
            (
                "lantern_hook",
                [0.04, 0.12, 0.08],
                [
                    {"id": "plate", "parent_id": None, "shape": "box", "position": [0.0, 0.06, 0.0], "rotation": [0.0, 0.0, 0.0], "size": [0.04, 0.10, 0.01]},
                    {"id": "hook_arm", "parent_id": "plate", "shape": "torus", "position": [0.0, 0.0, 0.03], "rotation": [0.0, 1.57, 0.0], "size": [0.06, 0.06, 0.01]},
                ],
                {"sg_base", "sg_cap", "sg_hood"},
            ),
        ]
        for eid, size, parts, forbidden_part_ids in accessory_cases:
            ent = {
                "id": eid,
                "scene_id": "s1",
                "kind": "prop",
                "position": [0.0, 0.0, 0.0],
                "yaw": 0.0,
                "size": size,
                "parts": copy.deepcopy(parts),
            }
            self.assertEqual(classify_structure(ent), "custom_structure", eid)
            refined = refine_structure(ent, "medium")
            self.assertEqual([p["id"] for p in refined["parts"]], [p["id"] for p in parts], eid)
            self.assertFalse(forbidden_part_ids & {p["id"] for p in refined["parts"]}, eid)

        # Even if oversized or single-part, accessory nouns never turn into presets
        oversized_crate_key = {
            "id": "crate_key",
            "scene_id": "s1",
            "kind": "prop",
            "position": [0.0, 0.0, 0.0],
            "yaw": 0.0,
            "size": [0.5, 0.5, 0.5],
            "parts": [{"id": "shaft", "parent_id": None, "shape": "box", "position": [0.0, 0.25, 0.0], "rotation": [0.0, 0.0, 0.0], "size": [0.5, 0.5, 0.5]}],
        }
        self.assertEqual(classify_structure(oversized_crate_key), "custom_structure")
        refined_key = refine_structure(oversized_crate_key, "medium")
        self.assertEqual(refined_key["parts"][0]["id"], "shaft")
        self.assertNotIn("sg_base_skid", {p["id"] for p in refined_key["parts"]})

        # Real full-sized prop presets still classify and enrich cleanly
        for eid, size, expected_type, expected_parts in (
            ("bench", [1.4, 0.85, 0.6], "bench", {"seat", "leg_l", "backrest"}),
            ("park_bench", [1.5, 0.9, 0.6], "bench", {"seat", "leg_l", "backrest"}),
            ("wooden_crate", [0.6, 0.5, 0.5], "crate", {"body", "lid", "sg_base_skid"}),
            ("oak_barrel", [0.55, 0.85, 0.55], "barrel", {"body", "sg_hoop_top", "sg_hoop_bot"}),
            ("street_lantern", [0.25, 0.38, 0.25], "lantern", {"body", "sg_base", "sg_cap"}),
        ):
            ent = {
                "id": eid,
                "scene_id": "s1",
                "kind": "prop",
                "position": [0.0, 0.0, 0.0],
                "yaw": 0.0,
                "size": size,
                "parts": [],
            }
            self.assertEqual(classify_structure(ent), expected_type, eid)
            refined = refine_structure(ent, "medium")
            self.assertEqual(refined["structure_type"], expected_type, eid)
            self.assertTrue(expected_parts <= {p["id"] for p in refined["parts"]}, eid)

    def test_opening_camera_extreme_and_dense_inputs_emit_no_matmul_warnings(self):
        seed = {"frame": 0, "position": [0.0, 1.5, 4.0], "target": [0.0, 1.0, 0.0], "fov": 45.0}
        rng = np.random.default_rng(42)
        dense_xyz = rng.uniform([-1.5, 0.0, -1.5], [1.5, 2.0, 1.5], (2000, 3))
        obs_6 = np.array([[20.0, 20.0], [80.0, 20.0], [20.0, 80.0], [80.0, 80.0], [50.0, 30.0], [50.0, 70.0]])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("error", RuntimeWarning)
            xy, depth = _screen(dense_xyz, np.array(seed["position"]), *_angles(seed), 45.0, 16 / 9)
            self.assertEqual(xy.shape, (2000, 2))
            self.assertTrue(np.isfinite(xy).all() and np.isfinite(depth).all())

            for bad_xyz in (
                np.full((6, 3), 1e308),
                np.full((6, 3), float("inf")),
                np.full((6, 3), float("nan")),
            ):
                with self.assertRaises(PipelineError):
                    _screen(bad_xyz, np.array(seed["position"]), 0.2, 0.1, 45.0, 16 / 9)
                with self.assertRaises(PipelineError):
                    _solve_camera_dof(seed, bad_xyz, obs_6)
                with self.assertRaises(PipelineError):
                    solve_camera(seed, bad_xyz, obs_6)
                bad_matches = [
                    {"entity": "wall", "name": f"m{i}", "world": row.tolist(), "photo_xy": pt.tolist()}
                    for i, (row, pt) in enumerate(zip(bad_xyz, obs_6))
                ]
                self.assertIsNone(_approximate_6dof_fit(seed, bad_matches, set()))

            bad_seed = {"frame": 0, "position": [float("nan"), 1.5, 4.0], "target": [0.0, 1.0, 0.0], "fov": 45.0}
            with self.assertRaises(PipelineError):
                solve_camera(bad_seed, dense_xyz[:6], obs_6)
        self.assertEqual(caught, [])


if __name__ == "__main__":
    unittest.main()
