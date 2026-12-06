"""Offline unit tests for M3.3 Features 8a & 8b: multi-agent contracts, stage isolation & instructions."""

import copy
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from movie import (
    block_agent,
    bootstrap_agent,
    build_agent,
    extend_agent,
    opening_alignment,
    opening_camera,
    opening_landmarks,
    opening_layers,
    rebuild,
    rebuild_delta,
    reference_agent,
    retake,
    review_delta,
    shape_feedback,
    story_agent,
    visual_verdict,
)
from movie.agent import (
    AGENT_ROLES,
    HARNESS,
    MODEL,
    REASONING_EFFORT,
    STAGE_CONTRACTS,
    CodexAgent,
    GoogleHarnessAgent,
    HarnessAgent,
    _prompt as build_agent_prompt,
    role_for_stage,
)
from movie.appearance_db import (
    FORBIDDEN_WORLD_APPEARANCE_KEYS,
    assert_pure_world,
    find_forbidden_keys,
    validate_appearance_db,
)
from movie.pipeline import (
    InvalidModelData,
    Movie,
    normalize_prep,
    overlay,
    read,
    valid_review,
    valid_world,
    write,
)
from movie.stage_contracts import (
    FORBIDDEN_RETRIEVE_GEOMETRY_KEYS,
    assert_pure_geometry_payload,
    validate_retrieval_output,
)

ROOT = Path(__file__).resolve().parents[1]
INSTRUCTIONS_DIR = ROOT / "movie" / "instructions"

EXPECTED_STAGE_MARKERS = (
    ("story-plan", "Direct the whole story in order."),
    ("retrieve", "You select visual references for the film stage"),
    ("build-first-world", "Reconstruct the visible geometry from the supplied film and timestamps."),
    ("geometry-contour", "Compare the Source crop with the two Model views of the supplied subject."),
    ("extend-world", "Extend the established editable world with the geometry required for the supplied shots."),
    ("block-shots", "Positions and distances use meters, entity yaw radians, camera vertical FOV degrees."),
    ("prepare", "# Stage 2 — Prepare a clip"),
    ("review-verdict", "Inspect the film sequence, the matching guide frames, and the final film frame"),
    ("review", "# Review the actual film and update the white model"),
    ("opening-camera-features", "Recover the opening camera of photograph 1 from a known 3D film set."),
    ("opening-composition", "Check ONLY composition. Image 1 is the exact white-model frame"),
    ("opening-photo-layers", "Recover separate photographic layers."),
    ("opening-photo-integrity", "Inspect this individual finished photographic opening at normal viewing size."),
    ("opening-landmarks", "Match actual visible features for small 2D registration."),
    ("rebuild-fit", "Fit the submitted model to the footage using corresponding points."),
    ("plan", "Use zero-based frames at 24 FPS."),
)


def _detect_stage(prompt: str) -> str:
    for stage, marker in EXPECTED_STAGE_MARKERS:
        if marker in prompt:
            return stage
    return "unknown"


def _pure_part(pid="body", parent=None):
    return {
        "id": pid,
        "parent_id": parent,
        "shape": "box",
        "position": [0, 0.5, 0],
        "rotation": [0, 0, 0],
        "size": [0.4, 1.0, 0.4],
    }


def _pure_world():
    return {
        "scenes": [{"id": "room", "description": "Timber workshop", "enclosure": None}],
        "entities": [
            {
                "id": "room_floor",
                "scene_id": "room",
                "label": "Floor",
                "kind": "architecture",
                "structure_type": "terrain",
                "granularity": "medium",
                "position": [0, -0.1, 0],
                "yaw": 0,
                "size": [6.0, 0.2, 6.0],
                "parts": [_pure_part("floor")],
            },
            {
                "id": "hero",
                "scene_id": "room",
                "label": "Hero",
                "kind": "person",
                "structure_type": "humanoid",
                "granularity": "medium",
                "position": [0, 0, 0],
                "yaw": 0,
                "size": [0.5, 1.7, 0.4],
                "parts": [_pure_part("body"), _pure_part("head", "body")],
            },
            {
                "id": "lantern",
                "scene_id": "room",
                "label": "Brass lantern",
                "kind": "prop",
                "structure_type": "custom",
                "granularity": "medium",
                "position": [0.6, 0.8, 0.2],
                "yaw": 0,
                "size": [0.2, 0.3, 0.2],
                "parts": [_pure_part("body"), _pure_part("handle", "body")],
            },
        ],
        "connections": [],
    }


class RoleRegistryAndDefaultsTests(unittest.TestCase):
    def test_five_roles_and_sixteen_stages_registered_with_clean_ownership(self):
        expected_roles = {
            "story_director",
            "appearance_curator",
            "structural_modeler",
            "shot_blocking_camera",
            "continuity_review",
        }
        self.assertEqual(set(AGENT_ROLES), expected_roles)
        self.assertEqual(GoogleHarnessAgent.ROLES, AGENT_ROLES)
        self.assertEqual(GoogleHarnessAgent.STAGE_CONTRACTS, STAGE_CONTRACTS)

        expected_stages = {stage for stage, _ in EXPECTED_STAGE_MARKERS}
        self.assertEqual(set(STAGE_CONTRACTS), expected_stages)
        for stage in expected_stages:
            self.assertEqual(role_for_stage(stage), GoogleHarnessAgent.role_for_stage(stage))
            self.assertIn(role_for_stage(stage), expected_roles)
        with self.assertRaises(ValueError):
            role_for_stage("unknown-stage")

        owned = [art for spec in AGENT_ROLES.values() for art in spec["owned_artifacts"]]
        self.assertEqual(len(owned), len(set(owned)), "Owned artifacts must be disjoint across roles.")

        self.assertEqual(MODEL, "gemini-4-neon-low")
        self.assertEqual(REASONING_EFFORT, "low")
        self.assertEqual(HARNESS, "antigravity-agentapi")
        self.assertIs(HarnessAgent, GoogleHarnessAgent)
        self.assertIs(CodexAgent, GoogleHarnessAgent)


class InstructionsAndStageMarkersTests(unittest.TestCase):
    EXPECTED_FILES = (
        "block.md",
        "bootstrap.md",
        "build.md",
        "camera.md",
        "common.md",
        "h3-guided.md",
        "plan.md",
        "prepare.md",
        "rebuild-fit.md",
        "retrieve.md",
        "review-prop.md",
        "review.md",
        "spatial-review.md",
        "story.md",
        "verdict.md",
    )

    def test_instruction_files_decouple_geometry_from_appearance_and_document_primitives(self):
        for name in self.EXPECTED_FILES:
            path = INSTRUCTIONS_DIR / name
            self.assertTrue(path.is_file(), f"Missing instruction file: {path}")
            text = path.read_text(encoding="utf-8")
            self.assertGreater(len(text.strip()), 100, f"Instruction file too short: {name}")

        common = (INSTRUCTIONS_DIR / "common.md").read_text(encoding="utf-8")
        self.assertNotIn("Identity colors identify people and props in the white model", common)
        self.assertNotIn("Reserve white and neutral gray for architectural geometry", common)
        self.assertNotIn("Use zero-based frames at 24 FPS.", common)
        self.assertIn("world.json", common)
        self.assertIn("appearance.json", common)
        for token in ("gable", "wedge", "hip", "arch", "arch_span", "stairs", "profile", "loft"):
            self.assertIn(token, common)

        prepare = (INSTRUCTIONS_DIR / "prepare.md").read_text(encoding="utf-8")
        self.assertNotIn("id, kind, prompt_name and color", prepare)
        self.assertNotIn("Give the prop's geometry its identity color", prepare)
        self.assertNotIn("use prompt_name: null", prepare)
        self.assertIn("MUST NOT", prepare)

        review = (INSTRUCTIONS_DIR / "review.md").read_text(encoding="utf-8")
        self.assertNotIn("For registered subjects use the supplied id, kind, prompt_name and color", review)
        self.assertNotIn("Use null prompt_name for architecture", review)
        self.assertIn("MUST NOT", review)

        bootstrap = (INSTRUCTIONS_DIR / "bootstrap.md").read_text(encoding="utf-8")
        build = (INSTRUCTIONS_DIR / "build.md").read_text(encoding="utf-8")
        for doc in (bootstrap, build):
            for token in ("gable", "wedge", "hip", "arch", "stairs:", "arch_span:", "structure_type", "granularity"):
                self.assertIn(token, doc)
        self.assertIn("[rxDeg ryDeg rzDeg]", bootstrap)
        self.assertIn("rxDeg, ryDeg, rzDeg", build)
        for kind in ('"room"', '"ground"', '"arcade"'):
            self.assertIn(kind, build)

        retrieve = (INSTRUCTIONS_DIR / "retrieve.md").read_text(encoding="utf-8")
        self.assertIn("NEVER emit or mutate geometry keys", retrieve)

        agent_py = (ROOT / "movie" / "agent.py").read_text(encoding="utf-8")
        self.assertIn("Use zero-based frames at 24 FPS.", agent_py)

    def test_all_sixteen_stage_markers_preserved_in_built_prompts(self):
        captured = {}

        def capture(stage, prompt, *_args, **_kwargs):
            captured[stage] = prompt
            if stage == "story-plan":
                return {
                    "title": "Story",
                    "look": "Natural light",
                    "cast": [["hero", "person", "Hero", "Wool coat"]],
                    "places": [["room", "Small workshop"]],
                    "clips": [
                        {
                            "d": 4,
                            "entry": "opening",
                            "shots": [{"t": 0, "p": 0, "who": [0], "action": "Hero stands inside."}],
                            "new": [],
                        }
                    ],
                }
            if stage == "retrieve":
                return {"picks": []}
            if stage == "build-first-world":
                return {"lines": []}
            if stage == "geometry-contour":
                return {"contours": [], "details": []}
            if stage == "extend-world":
                return {
                    "regions": [{"id": "room", "kind": "room", "x_cm": 0, "floor_y_cm": 0, "z_cm": 0,
                                 "width_cm": 500, "height_cm": 300, "depth_cm": 500}],
                    "links": [],
                    "openings": [],
                    "assets": [],
                    "parts": [],
                    "description": "Measured workshop.",
                }
            if stage == "block-shots":
                return {
                    "shots": [{"c": [[0, 1.5, 1.5, 3.0, 0, 1.0, 0, 45]], "m": []}],
                    "opening": "Hero stands in the timber workshop.",
                }
            if stage == "opening-camera-features":
                return {"view": 0, "points": [], "reason": "ok"}
            if stage == "opening-composition":
                return {"checks": {}, "evidence": "ok", "fix": "", "anchors": []}
            if stage == "opening-photo-layers":
                return {"background": [], "material_boundaries": [], "objects": [], "evidence": "ok"}
            if stage == "opening-photo-integrity":
                return {"passed": True, "evidence": "ok"}
            if stage == "opening-landmarks":
                return {"registerable": True, "reason": "ok", "points": []}
            if stage == "rebuild-fit":
                return {"deep": 1, "points": [], "supports": [], "note": "ok"}
            raise AssertionError(f"Unexpected stage: {stage}")

        agent = Mock(detail="low", min_clip_seconds=4)
        agent._request.side_effect = capture

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            img1 = root / "f1.png"
            img2 = root / "f2.png"
            Image.new("RGB", (64, 64), "#556677").save(img1)
            Image.new("RGB", (64, 64), "#776655").save(img2)

            world = _pure_world()
            shot = {
                "start_frame": 0,
                "scene_id": "room",
                "description": "Hero stands by lantern.",
                "identity_ids": ["hero", "lantern"],
                "camera": [{"frame": 0, "position": [0, 1.5, 3], "target": [0, 1, 0], "fov": 45}],
                "tracks": [],
            }
            seg = {"duration": 4, "prompt": "Hero stands.", "shots": [shot]}
            identities = [
                {"id": "hero", "kind": "person", "prompt_name": "Hero", "color": "#e03460", "appearance": "Coat"},
            ]

            story_agent.plan(agent, "Hero stands in a room.")
            refs = [{"id": "r1", "kind": "identity", "target_id": "hero", "view": "front", "reason": "ref", "file": "f1.png"}]
            reference_agent.retrieve(agent, root, refs, seg, world, identities, root / "ret", transition="cut")

            with patch("movie.bootstrap_recovery.request_or_replay", side_effect=lambda ag, req, *_a: (ag._request("build-first-world", req), {"entities": []})):
                bootstrap_agent.reconstruct(
                    agent,
                    {"plan": seg, "evidence": {"sampled_frames": [0], "panels": []}, "identities": identities},
                    [img1],
                )

            (root / "sf").mkdir()
            with patch("movie.shape_feedback._candidate", return_value=({"frame": 0, "view": "front", "bbox": [0.1, 0.1, 0.5, 0.5]}, world["entities"][1], img1)), \
                 patch("movie.shape_feedback._views", return_value=[img1, img2]), \
                 patch("movie.shape_feedback._sheet"):
                shape_feedback.refine_uncertain_subject(
                    agent,
                    {"entity_updates": []},
                    {"appearance": {}},
                    [img1],
                    root / "sf",
                )

            extend_agent.extend(agent, {"world": {"scenes": [], "entities": []}, "segment": seg, "identities": identities}, [])
            block_agent.block(agent, {"segment": seg, "entry_transition": "cut", "identities": identities}, world, [])

            Image.new("RGB", (64, 64)).save(root / "view-0.png")
            opening_camera._match(agent, root, img1, [{"position": [0, 1, 2], "target": [0, 1, 0], "fov": 45}], world["entities"])

            opening_alignment.compare(agent, img1, img2, [])
            opening_layers.collect(agent, img1, img2, {"fingerprint": "fp", "observation": "ok"}, root / "layers")
            opening_layers.intact(agent, img1, root / "integrity.json")
            opening_landmarks.locate(agent, img1, img2, {"observation": "ok"}, root / "landmarks")

            fit_shot = {
                **shot,
                "tracks": [{"entity_id": "lantern", "action": "rests", "keys": [{"frame": 0, "position": [0.6, 0.8, 0.2], "yaw": 0}]}],
            }
            with patch("movie.rebuild_delta._sheet", return_value=img1):
                rebuild_delta.fit(
                    {"duration": 4, "shots": [fit_shot], "opening_frame": {"description": "Opening.", "reference_ids": []}},
                    seg,
                    96,
                    None,
                    None,
                    world,
                    agent,
                    root / "rebuild",
                )

        # Direct prompt builders for prepare, review-verdict, review, plan
        captured["prepare"] = build_agent_prompt(
            "prepare",
            {"story": "s", "segment": seg, "world": world, "initial": False, "identities": identities},
        )
        captured["review-verdict"] = visual_verdict.prompt(
            {"world": world, "evidence": {"sampled_frames": [0]}, "plan": seg, "identities": identities}
        )
        captured["review"] = build_agent_prompt(
            "review",
            {"story": "s", "plan": seg, "world": world, "has_proxy": True, "evidence": {"sampled_frames": [0]}},
        )
        captured["plan"] = build_agent_prompt("plan", {"story": "s"})

        self.assertEqual(set(captured), {stage for stage, _ in EXPECTED_STAGE_MARKERS})
        for stage, marker in EXPECTED_STAGE_MARKERS:
            with self.subTest(stage=stage):
                self.assertIn(marker, captured[stage])
                self.assertEqual(_detect_stage(captured[stage]), stage)

    def test_static_genericity_audit_across_movie_modules_and_instructions(self):
        forbidden_tokens = (
            "雨夜",
            "returning-kite",
            "过山的人",
            "ten-years-horse",
            "周宁",
            "老许",
            "林岚",
            "小满",
            "consistency-cut-eval",
        )
        benchmark_id_re = re.compile(r"\b[A-E][1-6]-[a-z0-9-]+\b")
        legacy_md_re = re.compile(r"\bcodex(?:-white-model)?\b|gpt-6|atlascloud|openai/", re.IGNORECASE)

        files = sorted((ROOT / "movie").glob("*.py")) + sorted(INSTRUCTIONS_DIR.glob("*.md"))
        for fpath in files:
            content = fpath.read_text(encoding="utf-8")
            for tok in forbidden_tokens:
                self.assertNotIn(tok, content, f"Forbidden token {tok!r} in {fpath}")
            self.assertIsNone(benchmark_id_re.search(content), f"Benchmark ID in {fpath}")
            if fpath.suffix == ".md":
                self.assertIsNone(legacy_md_re.search(content), f"Legacy token in {fpath}")


class StageIsolationAndPureGeometryTests(unittest.TestCase):
    def test_retrieve_rejects_geometry_keys_from_agent_or_dirty_cache(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_img = root / "r0.jpg"
            Image.new("RGB", (64, 64), "#887766").save(ref_img)
            refs = [{"id": "r0", "file": "r0.jpg", "kind": "scene", "target_id": "room", "view": "wide", "reason": "set"}]
            seg = {"prompt": "Room", "shots": [{"scene_id": "room", "identity_ids": [], "description": "Wide view."}]}
            world = {"connections": []}

            for rogue in (
                {"picks": [], "scenes": [{"id": "rogue"}]},
                {"picks": [], "entities": [{"id": "rogue", "parts": []}]},
                {"picks": [{"tile": 1, "use": "video", "why": "ok", "parts": []}]},
            ):
                agent = Mock()
                agent._request.return_value = rogue
                cache_dir = root / "bad_agent"
                with self.assertRaises(InvalidModelData) as ctx:
                    reference_agent.retrieve(agent, root, refs, seg, world, [], cache_dir, transition="cut")
                self.assertIsInstance(ctx.exception, ValueError)
                self.assertFalse((cache_dir / "retrieval.json").exists())

            # Clean retrieval caches properly, then dirty cache is rejected and overwritten.
            good_agent = Mock()
            good_agent._request.return_value = {"picks": [{"tile": 1, "use": "video", "why": "Room layout."}]}
            cache_dir = root / "cache_test"
            first = reference_agent.retrieve(good_agent, root, refs, seg, world, [], cache_dir, transition="cut")
            second = reference_agent.retrieve(good_agent, root, refs, seg, world, [], cache_dir, transition="cut")
            self.assertEqual(first, second)
            good_agent._request.assert_called_once()

            # Tamper retrieval.json with top-level rogue geometry key
            cached = json.loads((cache_dir / "retrieval.json").read_text(encoding="utf-8"))
            cached["entities"] = [{"id": "rogue"}]
            (cache_dir / "retrieval.json").write_text(json.dumps(cached), encoding="utf-8")
            refreshed = reference_agent.retrieve(good_agent, root, refs, seg, world, [], cache_dir, transition="cut")
            self.assertEqual(good_agent._request.call_count, 2)
            self.assertNotIn("entities", json.loads((cache_dir / "retrieval.json").read_text(encoding="utf-8")))
            validate_retrieval_output(refreshed)

            # Tamper retrieval.json answer with rogue geometry key
            cached2 = json.loads((cache_dir / "retrieval.json").read_text(encoding="utf-8"))
            cached2["answer"]["parts"] = []
            (cache_dir / "retrieval.json").write_text(json.dumps(cached2), encoding="utf-8")
            reference_agent.retrieve(good_agent, root, refs, seg, world, [], cache_dir, transition="cut")
            self.assertEqual(good_agent._request.call_count, 3)

    def test_callers_reject_custom_retrieve_returning_geometry_keys(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "story.txt").write_text("Hero in room.", encoding="utf-8")
            write(root / "progress.json", {"segments": [], "initial_references": []})
            bad_retrieval = {"opening": [], "video": [], "selected": [], "entities": [{"id": "rogue"}]}

            # 1. Movie.generate_segment
            agent = Mock()
            agent.retrieve.return_value = bad_retrieval
            movie = Movie(root, agent, Mock())
            seg = {"duration": 4, "prompt": "Hero", "shots": [{"start_frame": 0, "scene_id": "room", "description": "Hero"}]}
            with self.assertRaises(InvalidModelData):
                movie.generate_segment(2, seg, root / "segment-02", _pure_world(), [], transition="cut",
                                       prior_frame=None, identities=[], identity_history={})

            # 2. retake.run_retake
            retake_dir = root / "retake"
            retake_dir.mkdir()
            (retake_dir / "story.txt").write_text("Hero", encoding="utf-8")
            write(retake_dir / "progress.json", {"segments": []})
            plan = {
                "duration": 4,
                "prompt": "Hero",
                "shots": [{"start_frame": 0, "scene_id": "room", "description": "Hero",
                           "camera": [{"frame": 0, "position": [0, 1, 2], "target": [0, 1, 0], "fov": 45}],
                           "tracks": []}],
                "setup": {"scenes": [], "entities": []},
                "references": [],
                "opening_frame": {"description": "Opening.", "reference_ids": []},
            }
            write(retake_dir / "retake.json", {
                "inputs": {},
                "world": _pure_world(),
                "plan": plan,
                "identities": [],
                "references": [],
                "identity_history": {},
            })
            with self.assertRaises(InvalidModelData):
                retake.run_retake(Movie(retake_dir, agent, Mock()))

            # 3. rebuild._rebuild_clip
            with patch("movie.rebuild._footage_timeline", return_value=(seg, 96, [])), \
                 patch("movie.rebuild.evidence", return_value=({"frame_count": 96, "panels": []}, [])):
                with self.assertRaises(InvalidModelData):
                    rebuild._rebuild_clip(root, root / "rb", seg, root / "arch", root / "v.mp4",
                                          _pure_world(), agent, [], [])

    def test_extend_and_bootstrap_prompts_omit_appearance_and_identity_color(self):
        captured = {}

        def capture(stage, prompt, *_args, **_kwargs):
            captured[stage] = prompt
            if stage == "extend-world":
                return {
                    "regions": [{"id": "room", "kind": "room", "x_cm": 0, "floor_y_cm": 0, "z_cm": 0,
                                 "width_cm": 400, "height_cm": 300, "depth_cm": 400}],
                    "links": [],
                    "openings": [],
                    "assets": [],
                    "parts": [],
                    "description": "Room.",
                }
            return {"lines": []}

        agent = Mock()
        agent._request.side_effect = capture
        identities = [
            {"id": "hero", "kind": "person", "prompt_name": "Hero", "color": "#e03460",
             "identity_color": "#e03460", "appearance": "Worn navy wool coat with brass buttons"},
        ]
        seg = {
            "duration": 4,
            "prompt": "Hero enters.",
            "shots": [{"start_frame": 0, "scene_id": "room", "description": "Hero stands.", "identity_ids": ["hero"],
                       "camera": [{"frame": 0, "position": [0, 1.5, 2], "target": [0, 1, 0], "fov": 45}]}],
        }

        extend_agent.extend(agent, {"world": {"scenes": [], "entities": []}, "segment": seg, "identities": identities}, [])
        ext_payload = json.loads(captured["extend-world"].rsplit("\n", 1)[1])
        self.assertEqual(ext_payload["registered"], [["hero", "person", "Hero"]])
        self.assertNotIn("Worn navy wool coat", captured["extend-world"])
        self.assertNotIn("#e03460", captured["extend-world"])

        with TemporaryDirectory() as tmp:
            img = Path(tmp) / "f.png"
            Image.new("RGB", (64, 64)).save(img)
            with patch("movie.bootstrap_recovery.request_or_replay", side_effect=lambda ag, req, *_a: (ag._request("build-first-world", req), {"entities": []})):
                bootstrap_agent.reconstruct(
                    agent,
                    {"plan": seg, "evidence": {"sampled_frames": [0], "panels": []}, "identities": identities},
                    [img],
                )
        boot_payload = json.loads(captured["build-first-world"].rsplit("\n", 1)[1])
        self.assertEqual(boot_payload["identities"], [["hero", "person", "Hero"]])
        self.assertNotIn("#e03460", captured["build-first-world"])
        self.assertNotIn("Worn navy wool coat", captured["build-first-world"])

    def test_block_agent_resolves_appearance_library_without_mutating_staging(self):
        staging = _pure_world()
        staging["entities"].append({
            "id": "discovered_amulet",
            "scene_id": "yard",
            "label": "Amulet",
            "kind": "prop",
            "structure_type": "custom",
            "granularity": "medium",
            "position": [0.2, 0.9, 0.1],
            "yaw": 0,
            "size": [0.1, 0.1, 0.1],
            "parts": [_pure_part("body")],
        })
        staging_before = copy.deepcopy(staging)
        captured = {}

        def fake_req(stage, prompt, *_a, **_kw):
            captured["prompt"] = prompt
            return {
                "shots": [{"c": [[0, 1.5, 1.5, 3.0, 0, 1.0, 0, 45]], "m": []}],
                "opening": "Carved Jade Amulet rests in the workshop.",
            }

        agent = Mock()
        agent._request.side_effect = fake_req
        context = {
            "segment": {
                "duration": 4,
                "prompt": "Check amulet.",
                "shots": [{"start_frame": 0, "scene_id": "room",
                           "description": "Close-up of the Carved Jade Amulet on the hand."}],
            },
            "entry_transition": "cut",
            "identities": [],
            "appearance_library": [
                {"id": "discovered_amulet", "kind": "prop", "prompt_name": "Carved Jade Amulet",
                 "color": "#30b771", "appearance": "Green jade disc"}
            ],
        }
        shots, opening = block_agent.block(agent, context, staging, [])
        block_payload = json.loads(captured["prompt"].rsplit("\n", 1)[1])
        self.assertIn("yard", block_payload["set"])
        self.assertIn("discovered_amulet", block_payload["set"]["yard"][0])
        self.assertEqual(block_payload["shots"][0][4], ["insert", "discovered_amulet", "S"])
        self.assertIn("Carved Jade Amulet", opening)
        self.assertEqual(len(shots), 1)
        self.assertEqual(staging, staging_before)
        self.assertEqual(find_forbidden_keys(staging, FORBIDDEN_WORLD_APPEARANCE_KEYS), [])

    def test_pure_geometry_enforcement_across_pipeline_build_and_review_delta(self):
        world = _pure_world()
        shot = {
            "start_frame": 0,
            "scene_id": "room",
            "description": "Hero enters.",
            "identity_ids": ["hero"],
            "camera": [{"frame": 0, "position": [0, 1.5, 3], "target": [0, 1, 0], "fov": 45}],
            "tracks": [],
        }
        plan = {
            "duration": 4,
            "prompt": "Hero enters.",
            "shots": [shot],
            "setup": {"scenes": [], "entities": [], "connections": []},
            "references": [],
        }
        seg = {"duration": 4, "shots": [{"start_frame": 0, "scene_id": "room"}]}

        # normalize_prep rejects leaked keys in shots/root, not just setup
        leaked_shot_plan = copy.deepcopy(plan)
        leaked_shot_plan["shots"][0]["color"] = "#e03460"
        with self.assertRaises(InvalidModelData):
            normalize_prep(leaked_shot_plan, seg, world, [], True)

        # build_agent.prepare rejects geometry in retrieval and appearance in setup
        with self.assertRaises(InvalidModelData):
            build_agent.prepare(Mock(), {"retrieval": {"opening": [], "video": [], "entities": []}, "segment": seg, "world": world, "identities": []}, [])

        with patch("movie.build_agent._build", return_value=({"scenes": [], "entities": [{**world["entities"][1], "color": "#e03460"}], "connections": []}, world)):
            with self.assertRaises(InvalidModelData):
                build_agent.prepare(Mock(), {"retrieval": {"opening": [], "video": []}, "segment": seg, "world": world, "identities": []}, [])

        # extend_agent._compile rejects appearance keys
        with self.assertRaises(InvalidModelData):
            extend_agent._compile({"regions": [], "links": [], "openings": [], "assets": [], "parts": [], "description": "x", "color": "#112233"},
                                  {"world": world, "segment": seg})

        # review_delta.proposed_prop & expand reject appearance keys
        dirty_prop = {**world["entities"][2], "parts": [_pure_part("body"), _pure_part("rim", "body")], "color": "#e03460"}
        prop_plan = {
            "shots": [{**shot, "tracks": [{"entity_id": "new_prop", "keys": [{"frame": 0, "position": [0, 1, 0], "yaw": 0}]}]}],
            "setup": {"entities": [{**dirty_prop, "id": "new_prop"}]},
        }
        with self.assertRaises(InvalidModelData):
            review_delta.proposed_prop({"world": world, "plan": prop_plan})

        with self.assertRaises(InvalidModelData):
            review_delta.expand(
                {
                    "end": [[0, 0]],
                    "confirmed_prop": {"entity": {**dirty_prop, "id": "new_prop"}, "frame": 0, "note": "leaked"},
                    "new": [],
                    "findings": [],
                    "refs": [],
                    "cuts": [],
                    "state": "ok",
                },
                {"world": world, "plan": prop_plan, "evidence": {"sampled_frames": [0]}},
            )

        # Movie.accepted rejects leaked world
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "story.txt").write_text("Hero", encoding="utf-8")
            write(root / "progress.json", {"segments": [], "initial_references": []})
            movie = Movie(root, Mock(), Mock())
            dirty_world = copy.deepcopy(world)
            dirty_world["entities"][1]["prompt_name"] = "Leaked"
            vid = root / "segment-01" / "attempt-01" / "video.mp4"
            vid.parent.mkdir(parents=True)
            vid.write_bytes(b"mp4")
            with self.assertRaises(InvalidModelData):
                movie.accepted(
                    root / "segment-01",
                    {
                        "candidate": dirty_world,
                        "people": [],
                        "props": [],
                        "attempt": 1,
                        "plan": plan,
                        "review": {"entity_updates": [], "reference_candidates": [], "observations": "ok"},
                        "grade": {"pass": True},
                        "video": vid,
                    },
                    [],
                )

    def test_offline_two_segment_run_separates_artifacts_and_strict_resumes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "story.txt").write_text("Hero walks in a workshop.", encoding="utf-8")
            write(root / "progress.json", {"segments": [], "initial_references": []})

            agent = Mock()
            agent.plan.return_value = {
                "title": "Workshop",
                "identities": [
                    {"id": "hero", "kind": "person", "prompt_name": "Hero", "color": "#e03460", "appearance": "Wool coat"},
                ],
                "segments": [
                    {"duration": 4, "entry_transition": "opening", "prompt": "Seg 1",
                     "shots": [{"start_frame": 0, "scene_id": "room", "description": "Seg 1", "identity_ids": ["hero"]}]},
                    {"duration": 4, "entry_transition": "cut", "prompt": "Seg 2",
                     "shots": [{"start_frame": 0, "scene_id": "room", "description": "Seg 2", "identity_ids": ["hero"]}]},
                ],
            }
            agent.plan_with_opening.side_effect = agent.plan
            agent.retrieve.return_value = {"opening": [], "video": [], "selected": []}

            pure_world = _pure_world()

            def fake_prepare(ctx, _images):
                shot = ctx["segment"]["shots"][0]
                return {
                    "duration": ctx["segment"]["duration"],
                    "prompt": ctx["segment"]["prompt"],
                    "shots": [{**shot, "camera": [{"frame": 0, "position": [0, 1.5, 3], "target": [0, 1, 0], "fov": 45}], "tracks": []}],
                    "setup": {"scenes": [], "entities": [], "connections": []},
                    "opening_frame": {"description": "Hero in workshop.", "reference_ids": []},
                    "references": [],
                }

            def fake_review(ctx, _images):
                return {
                    "observed_cuts": [],
                    "issues": [],
                    "observations": "Hero stands in room.",
                    "scene_updates": [{"scene": copy.deepcopy(pure_world["scenes"][0]), "evidence_frame": 0}],
                    "entity_updates": [{"entity": copy.deepcopy(e), "evidence_frame": 0, "state_note": "ok"} for e in pure_world["entities"]],
                    "reference_candidates": [
                        {"kind": "identity", "id": "hero", "frame": 0, "bbox": [0.2, 0.1, 0.3, 0.7],
                         "view": "front", "reason": "Hero visible."},
                    ],
                }

            fake_review.__name__ = "review"
            agent.prepare.side_effect = fake_prepare
            agent.prepare.__name__ = "prepare"
            agent.review.side_effect = fake_review
            agent.review.__name__ = "review"

            service = Mock()
            service.submit.side_effect = ["t1", "t2"]
            service.status.return_value = {"status": "succeeded", "content": {"url": "https://example.test/clip"}}
            service.download.side_effect = lambda _url, out: out.write_bytes(b"mp4") or out

            img_gen = Mock()
            img_gen.generate.side_effect = lambda _d, _s, out: Image.new("RGB", (64, 64)).save(out) or out

            def render_stub(world, plan, attempt):
                proxy = attempt / "proxy.mp4"
                proxy.write_bytes(b"proxy")
                write(attempt / "camera_trajectory.json", {"trajectory": [{"frame": 0, **plan["shots"][0]["camera"][0]}]})
                return proxy

            def evidence_stub(_video, _proxy, plan, folder):
                f0 = folder / "output" / "0000.png"
                f0.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 64)).save(f0)
                return {"sampled_frames": [0], "frame_count": plan["duration"] * 24, "panels": ["output/0000.png"]}, [f0]

            movie = Movie(root, agent, service, image_generator=img_gen)
            with patch("movie.pipeline.render_proxy", side_effect=render_stub), \
                 patch("movie.pipeline.evidence", side_effect=evidence_stub), \
                 patch("movie.pipeline.join", side_effect=lambda _clips, out: out.write_bytes(b"film")), \
                 patch("movie.screen_guidance.screen_guidance", return_value=None), \
                 patch.object(movie, "prepare_opening", return_value={"file": "opening.png", "source": "ark-seedream"}), \
                 patch.object(movie, "render_from_photo", side_effect=lambda att, _st, pl, _op, **_kw: render_stub(None, pl, att)):
                film = movie.run()

            self.assertTrue(film.is_file())
            world_disk = read(root / "world.json")
            assert_pure_world(world_disk)
            app_disk = validate_appearance_db(read(root / "appearance.json"))
            self.assertIn("hero", app_disk["identities"])
            for idx in (1, 2):
                acc = read(root / f"segment-{idx:02d}" / "accepted.json")
                assert_pure_world(acc["world"])

            # Strict resume: tampering segment-01/accepted.json when appearance.json exists raises InvalidModelData.
            tampered = read(root / "segment-01" / "accepted.json")
            tampered["world"]["entities"][0]["color"] = "#e03460"
            write(root / "segment-01" / "accepted.json", tampered)
            with self.assertRaises(InvalidModelData):
                Movie(root, agent, service, image_generator=img_gen).run()

            # Legacy resume (no appearance.json) still normalizes segment-01 in memory without mutating disk.
            (root / "appearance.json").unlink()
            seg1_bytes_before = (root / "segment-01" / "accepted.json").read_bytes()
            with patch("movie.pipeline.join", side_effect=lambda _clips, out: out.write_bytes(b"film")):
                Movie(root, agent, service, image_generator=img_gen).run()
            self.assertEqual((root / "segment-01" / "accepted.json").read_bytes(), seg1_bytes_before)

    def test_retake_never_invokes_story_bootstrap_or_extend_stages(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "story.txt").write_text("Hero in workshop.", encoding="utf-8")
            write(root / "progress.json", {"segments": []})
            world = _pure_world()
            plan = {
                "duration": 4,
                "prompt": "Hero",
                "shots": [{"start_frame": 0, "scene_id": "room", "description": "Hero",
                           "camera": [{"frame": 0, "position": [0, 1.5, 3], "target": [0, 1, 0], "fov": 45}],
                           "tracks": []}],
                "setup": {"scenes": [], "entities": []},
                "references": [],
                "opening_frame": {"description": "Opening.", "reference_ids": []},
            }
            write(root / "retake.json", {
                "inputs": {},
                "world": world,
                "plan": plan,
                "identities": [],
                "references": [],
                "identity_history": {},
            })
            vid = root / "segment-02" / "attempt-01" / "video.mp4"
            vid.parent.mkdir(parents=True)
            vid.write_bytes(b"mp4")

            called_stages = []
            agent = Mock()
            agent.retrieve.side_effect = lambda *_a, **_kw: called_stages.append("retrieve") or {"opening": [], "video": [], "selected": []}
            agent._request.side_effect = lambda stage, *_a, **_kw: called_stages.append(stage) or {}

            movie = Movie(root, agent, Mock())
            with patch.object(movie, "generate_segment", return_value={
                "world": world,
                "references": [],
                "attempt": 1,
                "people": [],
                "props": [],
                "grade": {"pass": True},
                "video": "attempt-01/video.mp4",
            }):
                retake.run_retake(movie)

            self.assertEqual(called_stages, ["retrieve"])
            for forbidden in ("story-plan", "build-first-world", "extend-world"):
                self.assertNotIn(forbidden, called_stages)


if __name__ == "__main__":
    unittest.main()
