import copy
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from movie import __main__ as cli
from movie.agent import _validate
from movie.appearance_db import (
    APPEARANCE_DB_VERSION,
    FORBIDDEN_APPEARANCE_GEOMETRY_KEYS,
    FORBIDDEN_WORLD_APPEARANCE_KEYS,
    assert_pure_world,
    build_appearance_db,
    find_forbidden_keys,
    identity_colors,
    load_run_appearance,
    normalize_legacy_world,
    prompt_names,
    resolve_identity_color,
    resolve_prompt_name,
    validate_appearance_db,
)
from movie.geometry import build_simulation
from movie.interaction_visibility import _spans
from movie.node_runtime import resolve_node_binary
from movie.opening_seed import seeded_image_prompt
from movie.people import appearance_library, modeled_people, modeled_props, prompt_name
from movie.pipeline import InvalidModelData, Movie, normalize_prep, overlay, read, valid_review, valid_world, write
from movie.proxy_quality import _cast_colors
from movie.rebuild_delta import fit as rebuild_fit
from movie.retake import run_retake
from movie.screen_guidance import _palette
from movie.shape_feedback import _views
from movie.viewer import export_world_viewer
from movie.visual_verdict import prompt as verdict_prompt

ROOT = Path(__file__).resolve().parents[1]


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
        "scenes": [{"id": "room", "description": "Workshop", "enclosure": None}],
        "entities": [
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
                "structure_type": "lantern",
                "granularity": "high",
                "position": [0.6, 0.8, 0.2],
                "yaw": 0,
                "size": [0.2, 0.3, 0.2],
                "parts": [_pure_part("body"), _pure_part("handle", "body")],
            },
        ],
        "connections": [],
    }


def _sample_appearance_db():
    return {
        "version": 1,
        "identities": {
            "hero": {
                "id": "hero",
                "kind": "person",
                "prompt_name": "Traveler Lin",
                "identity_color": "#e03460",
                "appearance": "Wears a dark slate coat.",
                "appearance_refs": [],
                "dynamic_scenes": [],
            },
            "lantern": {
                "id": "lantern",
                "kind": "prop",
                "prompt_name": "Brass Lantern",
                "identity_color": "#338bed",
                "appearance": "Hammered brass frame with warm glass.",
                "appearance_refs": [],
                "dynamic_scenes": [],
            },
        },
        "scenes": {
            "room": {
                "id": "room",
                "appearance": "Timber workshop",
                "appearance_refs": [],
            }
        },
    }


def _run_cli(*args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    return subprocess.run(
        [sys.executable, "-m", "movie", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )


class AppearanceSchemaAndDBTests(unittest.TestCase):
    def test_schemas_enforce_pure_geometry_and_v1_appearance_contract(self):
        common = read(ROOT / "movie/schemas/common.json")
        prepare = read(ROOT / "movie/schemas/prepare.json")
        appearance_schema = read(ROOT / "movie/schemas/appearance.json")

        entity_def = common["$defs"]["entity"]
        self.assertIs(entity_def["additionalProperties"], False)
        self.assertEqual(common["$defs"]["granularity"]["enum"], ["low", "medium", "high"])
        self.assertIn("structure_type", entity_def["properties"])
        self.assertIn("granularity", entity_def["properties"])
        self.assertIn("granularity", prepare["properties"]["setup"]["properties"])
        for forbidden in ("color", "prompt_name", "appearance", "texture", "textures"):
            self.assertNotIn(forbidden, entity_def["properties"])
            self.assertNotIn(forbidden, entity_def["required"])

        part_shapes = common["$defs"]["part"]["properties"]["shape"]["anyOf"][0]["enum"]
        for expected_shape in ("gable", "wedge", "hip", "arch"):
            self.assertIn(expected_shape, part_shapes)
        self.assertNotIn("pyramid_unknown", part_shapes)

        self.assertEqual(find_forbidden_keys(appearance_schema, FORBIDDEN_APPEARANCE_GEOMETRY_KEYS), [])
        db = validate_appearance_db(_sample_appearance_db())
        self.assertEqual(db["version"], APPEARANCE_DB_VERSION)

        # Verify pure-geometry entity passes common.json entity validation while leaked color fails.
        pure_ent = _pure_world()["entities"][0]
        _validate(pure_ent, entity_def, common["$defs"])
        leaked_ent = {**pure_ent, "color": "#e03460"}
        with self.assertRaises(Exception):
            _validate(leaked_ent, entity_def, common["$defs"])

    def test_valid_world_overlay_prepare_review_reject_leaked_appearance_keys(self):
        world = _pure_world()
        self.assertIs(assert_pure_world(world), world)
        valid_world(world, connected=False, strict_pure=True)

        bad_world = copy.deepcopy(world)
        bad_world["entities"][0]["color"] = "#e03460"
        with self.assertRaises(InvalidModelData):
            valid_world(bad_world, strict_pure=True)
        valid_world(bad_world, allow_legacy=True)

        bad_gran = copy.deepcopy(world)
        bad_gran["entities"][0]["granularity"] = "ultra"
        with self.assertRaises(InvalidModelData):
            valid_world(bad_gran, strict_pure=True)

        with self.assertRaises(InvalidModelData):
            overlay({"scenes": [], "entities": []}, {"scenes": [], "entities": [bad_world["entities"][0]]})

        plan = {
            "duration": 4,
            "prompt": "Show room.",
            "shots": [
                {
                    "start_frame": 0,
                    "scene_id": "room",
                    "description": "Hero enters.",
                    "identity_ids": ["hero"],
                    "camera": [{"frame": 0, "position": [2, 1.5, 2], "target": [0, 1, 0], "fov": 45}],
                    "tracks": [],
                }
            ],
            "setup": {
                "scenes": [{"id": "room", "description": "Workshop", "enclosure": None}],
                "entities": [bad_world["entities"][0]],
                "connections": [],
            },
            "references": [],
        }
        with self.assertRaises(InvalidModelData):
            normalize_prep(plan, {"duration": 4, "shots": [{"start_frame": 0, "scene_id": "room"}]},
                           {"scenes": [], "entities": []}, [], True)

        review = {
            "observed_cuts": [],
            "issues": [],
            "observations": "ok",
            "scene_updates": [{"scene": {"id": "room", "description": "Workshop", "enclosure": None}, "evidence_frame": 0}],
            "entity_updates": [{"entity": {**world["entities"][0], "prompt_name": "Leaked"}, "evidence_frame": 0, "state_note": "ok"}],
            "reference_candidates": [],
        }
        with self.assertRaises(InvalidModelData):
            valid_review(review, [0], {"scenes": [], "entities": []}, plan)

    def test_load_run_appearance_authoritative_when_present_and_non_mutating_for_legacy(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            # Authoritative empty appearance.json must NOT be backfilled from plan.json.
            write(run_dir / "world.json", _pure_world())
            write(run_dir / "appearance.json", {"version": 1, "identities": {}})
            write(run_dir / "plan.json", {
                "title": "Test",
                "identities": [{"id": "hero", "kind": "person", "prompt_name": "Hero", "color": "#e03460", "appearance": "coat"}],
                "segments": [],
            })
            loaded = load_run_appearance(run_dir)
            self.assertEqual(loaded["identities"], {})
            self.assertIsNone(resolve_identity_color(_pure_world()["entities"][0], loaded))
            self.assertEqual(resolve_prompt_name(_pure_world()["entities"][0], loaded), "Hero")

        # Legacy run normalization must not mutate source files on disk.
        legacy_run = ROOT / "runs" / "rain-detail-h3-20261129-085352"
        if legacy_run.is_dir():
            raw_bytes = (legacy_run / "world.json").read_bytes()
            sha_before = hashlib.sha256(raw_bytes).hexdigest()
            raw_world = json.loads(raw_bytes.decode("utf-8"))
            pure, extracted = normalize_legacy_world(raw_world)
            self.assertEqual(find_forbidden_keys(pure, FORBIDDEN_WORLD_APPEARANCE_KEYS), [])
            validate_appearance_db(extracted)
            loaded_legacy = load_run_appearance(legacy_run)
            self.assertTrue(loaded_legacy["identities"])
            self.assertEqual(hashlib.sha256((legacy_run / "world.json").read_bytes()).hexdigest(), sha_before)
            self.assertFalse((legacy_run / "appearance.json").exists())

    def test_people_helpers_and_bindings_on_pure_geometry(self):
        world = _pure_world()
        db = _sample_appearance_db()
        plan = {
            "duration": 4,
            "opening_frame": {"description": "Hero holds lantern.", "reference_ids": []},
            "shots": [
                {
                    "start_frame": 0,
                    "scene_id": "room",
                    "description": "Hero holds lantern.",
                    "identity_ids": ["hero", "lantern"],
                    "camera": [{"frame": 0, "position": [2, 1.5, 2], "target": [0, 1, 0], "fov": 45}],
                    "tracks": [{"entity_id": "lantern", "action": "glows", "keys": [{"frame": 0, "position": [0.6, 0.8, 0.2], "yaw": 0}]}],
                }
            ],
        }
        people = modeled_people(world, plan, appearance=db)
        props = modeled_props(world, plan, appearance=db)
        self.assertEqual(people[0]["color"], "#e03460")
        self.assertEqual(people[0]["prompt_name"], "Traveler Lin")
        self.assertEqual(props[0]["color"], "#338bed")
        self.assertEqual(props[0]["prompt_name"], "Brass Lantern")

        lib = appearance_library(world, [], {}, appearance=db)
        self.assertEqual(find_forbidden_keys(lib, FORBIDDEN_APPEARANCE_GEOMETRY_KEYS), [])
        self.assertEqual(identity_colors(db)["hero"], "#e03460")
        self.assertEqual(prompt_names(db)["lantern"], "Brass Lantern")
        self.assertEqual(prompt_name(world["entities"][0], db), "Traveler Lin")

        sim = build_simulation(world, plan, appearance=db)
        self.assertEqual(sim["prop_colors"], {"lantern": "#338bed"})
        self.assertEqual(sim["identity_colors"], {"hero": "#e03460", "lantern": "#338bed"})
        self.assertEqual(find_forbidden_keys(sim["world"], FORBIDDEN_WORLD_APPEARANCE_KEYS), [])

        empty_db = {"version": 1, "identities": {}}
        sim_empty = build_simulation(world, plan, appearance=empty_db)
        self.assertEqual(sim_empty["prop_colors"], {})
        self.assertEqual(sim_empty["identity_colors"], {})

        # Guidance, cast check, spans, verdict, rebuild_delta, opening_seed, shape_feedback
        self.assertEqual(set(_palette(world, plan["shots"], appearance=db)), {"hero", "lantern"})
        self.assertEqual(_cast_colors(world, plan["shots"][0], appearance=db), ([], [], {}))
        rail_world = {
            "entities": [{"id": "rail", "kind": "architecture", "label": "wood", "parts": [{"id": "top", "size": [2, 0.1, 0.1]}]}]
        }
        self.assertEqual(_spans(rail_world, plan["shots"][0], appearance={"rail": {"prompt_name": "handrail"}}), [["rail", "top", 0]])

        seed_text = seeded_image_prompt("Brief.", [], [], world, plan, appearance=db)
        self.assertIn("#e03460 marks Traveler Lin", seed_text)
        self.assertIn("#338bed marks Brass Lantern", seed_text)

        ctx = {
            "world": world,
            "appearance": db,
            "evidence": {"sampled_frames": [0]},
            "plan": plan,
        }
        v_prompt = verdict_prompt(ctx)
        self.assertIn("Brass Lantern", v_prompt)
        self.assertIn("#338bed", v_prompt)

        agent = Mock(detail="low")
        agent._request.return_value = {"deep": 1, "points": [], "supports": [], "note": "n"}
        with TemporaryDirectory() as tmp, patch("movie.rebuild_delta._sheet", return_value=Path(tmp) / "s.jpg"):
            rebuild_fit(plan, plan, 24, None, None, world, agent, Path(tmp), appearance=db)
        payload = json.loads(agent._request.call_args.args[1].rsplit("\n", 1)[1])
        self.assertEqual(payload["entities"]["1"][1:3], ["Brass Lantern", "#338bed"])

        raw_views = bytes((i * 37) % 256 for i in range(176 * 176 * 3 * 2))
        with TemporaryDirectory() as tmp, patch("movie.shape_feedback._render") as mock_render, \
             patch("movie.shape_feedback.ffmpeg", return_value=raw_views):
            _views(world["entities"][1], Path(tmp), [(-0.2, 0.2), (0, 1.0), (-0.2, 0.2)], appearance=db)
            sim_view = mock_render.call_args.args[0]
            self.assertEqual(sim_view["prop_colors"], {"lantern": "#338bed"})
            self.assertEqual(sim_view["identity_colors"], {"lantern": "#338bed"})


class RendererAndCLIBindingTests(unittest.TestCase):
    def test_threejs_make_white_models_binds_identity_colors_for_person_and_prop(self):
        node = resolve_node_binary()
        if not node:
            self.skipTest("Node.js is required for Three.js white-model binding check")
        script = """
import * as THREE from './movie/web/vendor/three.module.js';
import { makeWhiteModels } from './movie/web/white-model.js';
const part = { id: 'body', parent_id: null, shape: 'box', position: [0, 0.5, 0], rotation: [0, 0, 0], size: [0.4, 1, 0.4] };
const pure = {
  entities: [
    { id: 'p', kind: 'person', position: [0, 0, 0], yaw: 0, parts: [part] },
    { id: 'k', kind: 'prop', position: [1, 0, 0], yaw: 0, parts: [part] },
    { id: 'missing', kind: 'person', position: [2, 0, 0], yaw: 0, parts: [part] },
  ]
};
const models4 = makeWhiteModels(THREE, pure, new Map([['k', '#338bed']]), new Map([['p', '#e03460'], ['k', '#338bed']]));
const models2 = makeWhiteModels(THREE, pure);
console.log(JSON.stringify({
  c4: models4.map(m => m.nodes.get('body').children[0].material.color.getHexString()),
  c2: models2.map(m => m.nodes.get('body').children[0].material.color.getHexString()),
}));
"""
        proc = subprocess.run(
            [node, "--input-type=module", "-e", script],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        out = json.loads(proc.stdout)
        # p and k must be distinct from each other and from neutral missing entity; 2-arg call keeps neutral.
        self.assertNotEqual(out["c4"][0], out["c4"][2])
        self.assertNotEqual(out["c4"][1], out["c4"][2])
        self.assertNotEqual(out["c4"][0], out["c4"][1])
        self.assertEqual(out["c2"][0], out["c4"][2])

    def test_export_world_viewer_pure_missing_and_legacy(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            run_dir = tmp_path / "pure"
            run_dir.mkdir()
            world = _pure_world()
            write(run_dir / "world.json", world)
            write(run_dir / "appearance.json", _sample_appearance_db())
            write(run_dir / "references.json", [])
            write(run_dir / "segment-01" / "plan.json", {
                "shots": [{
                    "scene_id": "room",
                    "camera": [{"position": [2, 1.5, 2], "target": [0, 1, 0], "fov": 45}],
                    "tracks": [{"entity_id": "lantern"}],
                }]
            })
            viewer_html = export_world_viewer(run_dir, tmp_path / "viewer.html")
            html = viewer_html.read_text(encoding="utf-8")
            self.assertIn("#e03460", html)
            self.assertIn("#338bed", html)
            self.assertEqual(read(run_dir / "world.json"), world)

            # Missing identity in appearance.json -> no crash
            empty_dir = tmp_path / "empty_app"
            empty_dir.mkdir()
            write(empty_dir / "world.json", world)
            write(empty_dir / "appearance.json", {"version": 1, "identities": {}})
            viewer_empty = export_world_viewer(empty_dir, tmp_path / "viewer_empty.html")
            self.assertTrue(viewer_empty.is_file())

    def test_seed_references_validation_rejects_all_bad_manifests_cleanly(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img1 = tmp_path / "img1.png"
            img2 = tmp_path / "img2.png"
            Image.new("RGB", (64, 64), "#aa3344").save(img1)
            Image.new("RGB", (64, 64), "#3344aa").save(img2)

            bad_cases = []
            # 1. Malformed JSON
            p1 = tmp_path / "bad1.json"
            p1.write_text("{not-json", encoding="utf-8")
            bad_cases.append(("malformed", p1))
            # 2. Root not list
            p2 = tmp_path / "bad2.json"
            write(p2, {"kind": "identity"})
            bad_cases.append(("non-list", p2))
            # 3. Empty target_id
            p3 = tmp_path / "bad3.json"
            write(p3, [{"kind": "identity", "target_id": "", "view": "front", "file": img1.name}])
            bad_cases.append(("empty-target", p3))
            # 4. Missing image file
            p4 = tmp_path / "bad4.json"
            write(p4, [{"kind": "identity", "target_id": "hero", "view": "front", "file": "missing.png"}])
            bad_cases.append(("missing-file", p4))
            # 5. Duplicate identity_color across distinct target_id
            p5 = tmp_path / "bad5.json"
            write(p5, [
                {"kind": "identity", "target_id": "hero", "view": "front", "file": img1.name, "identity_color": "#e03460"},
                {"kind": "identity", "target_id": "lantern", "view": "front", "file": img2.name, "identity_color": "#E03460"},
            ])
            bad_cases.append(("dup-color", p5))
            # 6. Duplicate (target_id, view)
            p6 = tmp_path / "bad6.json"
            write(p6, [
                {"kind": "identity", "target_id": "hero", "view": "Front", "file": img1.name},
                {"kind": "identity", "target_id": "hero", "view": "front", "file": img2.name},
            ])
            bad_cases.append(("dup-view", p6))
            # 7. Conflicting kind for same target_id
            p7 = tmp_path / "bad7.json"
            write(p7, [
                {"kind": "identity", "target_id": "hero", "view": "front", "file": img1.name},
                {"kind": "scene", "target_id": "hero", "view": "wide", "file": img2.name},
            ])
            bad_cases.append(("conflict-kind", p7))

            for label, manifest_path in bad_cases:
                with self.subTest(label=label):
                    out_dir = tmp_path / f"out_{label}"
                    proc = _run_cli("run", "A story.", "--references", str(manifest_path), "--output", str(out_dir))
                    self.assertEqual(proc.returncode, 1, proc.stderr)
                    self.assertNotIn("Traceback", proc.stderr)
                    self.assertFalse((out_dir / "progress.json").exists())

    def test_refine_world_and_restart_from_validation(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Leaked world.json when appearance.json already exists -> exit 1 cleanly
            leaked_dir = tmp_path / "leaked"
            leaked_dir.mkdir()
            leaked_world = _pure_world()
            leaked_world["entities"][0]["color"] = "#e03460"
            write(leaked_dir / "world.json", leaked_world)
            write(leaked_dir / "appearance.json", _sample_appearance_db())
            proc_leaked = _run_cli("refine-world", str(leaked_dir), "--output", str(tmp_path / "leaked_out"))
            self.assertEqual(proc_leaked.returncode, 1, proc_leaked.stderr)
            self.assertNotIn("Traceback", proc_leaked.stderr)

            # Legacy mixed world.json without appearance.json -> normalizes to pure world.json + appearance.json
            legacy_dir = tmp_path / "legacy"
            legacy_dir.mkdir()
            write(legacy_dir / "world.json", leaked_world)
            write(legacy_dir / "references.json", [])
            legacy_sha = hashlib.sha256((legacy_dir / "world.json").read_bytes()).hexdigest()
            refined_out = tmp_path / "legacy_out"
            proc_legacy = _run_cli("refine-world", str(legacy_dir), "--output", str(refined_out))
            self.assertEqual(proc_legacy.returncode, 0, proc_legacy.stderr)
            self.assertEqual(hashlib.sha256((legacy_dir / "world.json").read_bytes()).hexdigest(), legacy_sha)
            self.assertEqual(find_forbidden_keys(read(refined_out / "world.json"), FORBIDDEN_WORLD_APPEARANCE_KEYS), [])
            validate_appearance_db(read(refined_out / "appearance.json"))

            # restart-from with missing refs/*.jpg in appearance.json -> exit 1 cleanly
            missing_dir = tmp_path / "missing_ref_run"
            missing_dir.mkdir()
            (missing_dir / "story.txt").write_text("Story.\n", encoding="utf-8")
            write(missing_dir / "plan.json", {
                "title": "T",
                "identities": [{"id": "hero", "kind": "person", "prompt_name": "Hero", "color": "#e03460", "appearance": "coat"}],
                "segments": [
                    {"duration": 4, "entry_transition": "opening", "prompt": "S1", "shots": [{"start_frame": 0, "scene_id": "room"}]},
                    {"duration": 4, "entry_transition": "cut", "prompt": "S2", "shots": [{"start_frame": 0, "scene_id": "room"}]},
                ],
            })
            write(missing_dir / "progress.json", {"segments": [{"segment": 1}], "initial_references": []})
            seg1 = missing_dir / "segment-01"
            seg1.mkdir()
            (seg1 / "video.mp4").write_bytes(b"mp4")
            write(seg1 / "accepted.json", {"video": "video.mp4", "references": []})
            app_missing = _sample_appearance_db()
            app_missing["identities"]["hero"]["appearance_refs"] = [
                {"id": "ref-1", "kind": "identity", "target_id": "hero", "view": "front", "file": "refs/missing.jpg"}
            ]
            write(missing_dir / "appearance.json", app_missing)
            proc_restart = _run_cli(
                "restart-from", str(missing_dir), "--segment", "2", "--prepare-only", "--output", str(tmp_path / "rs_out")
            )
            self.assertEqual(proc_restart.returncode, 1, proc_restart.stderr)
            self.assertNotIn("Traceback", proc_restart.stderr)

    def test_overlay_normalize_prep_and_valid_review_reject_root_and_connection_forbidden_keys(self):
        base_world = {"scenes": [{"id": "room", "description": "Workshop", "enclosure": None}], "entities": []}
        base_conn = {
            "id": "link_1",
            "from_scene": "room",
            "to_scene": "yard",
            "kind": "offscreen_route",
            "position": None,
            "anchor_entity_id": None,
            "description": "Exit path",
        }
        base_plan = {
            "duration": 4,
            "prompt": "Show room.",
            "shots": [
                {
                    "start_frame": 0,
                    "scene_id": "room",
                    "description": "Hero enters.",
                    "identity_ids": [],
                    "camera": [{"frame": 0, "position": [2, 1.5, 2], "target": [0, 1, 0], "fov": 45}],
                    "tracks": [],
                }
            ],
            "setup": {"scenes": [], "entities": [], "connections": []},
            "references": [],
        }
        segment = {"duration": 4, "shots": [{"start_frame": 0, "scene_id": "room"}]}

        for key in sorted(FORBIDDEN_WORLD_APPEARANCE_KEYS):
            with self.subTest(location="setup_root", key=key):
                with self.assertRaises(InvalidModelData):
                    overlay(base_world, {"scenes": [], "entities": [], key: "bad"})
                bad_plan = copy.deepcopy(base_plan)
                bad_plan["setup"][key] = "bad"
                with self.assertRaises(InvalidModelData):
                    normalize_prep(bad_plan, segment, base_world, [], True)

            with self.subTest(location="setup_connections", key=key):
                bad_conn = {**base_conn, key: "bad"}
                with self.assertRaises(InvalidModelData):
                    overlay(base_world, {"scenes": [], "entities": [], "connections": [bad_conn]})
                bad_plan = copy.deepcopy(base_plan)
                bad_plan["setup"]["scenes"] = [{"id": "yard", "description": "Yard", "enclosure": None}]
                bad_plan["setup"]["connections"] = [bad_conn]
                with self.assertRaises(InvalidModelData):
                    normalize_prep(bad_plan, segment, base_world, [], True)

            with self.subTest(location="review_updates", key=key):
                bad_review = {
                    "observed_cuts": [],
                    "issues": [],
                    "observations": "ok",
                    "scene_updates": [{"scene": {"id": "room", "description": "Workshop", "enclosure": None}, "evidence_frame": 0}],
                    "entity_updates": [{"entity": _pure_world()["entities"][0], "evidence_frame": 0, "state_note": "ok"}],
                    "connection_updates": [{"connection": {**base_conn, key: "bad"}, "evidence_frame": 0}],
                    "reference_candidates": [],
                }
                with self.assertRaises(InvalidModelData):
                    valid_review(bad_review, [0], {"scenes": [], "entities": []}, base_plan)

    def test_valid_review_rejects_all_forbidden_keys_on_root_and_updates(self):
        base_conn = {
            "id": "link_1",
            "from_scene": "room",
            "to_scene": "yard",
            "kind": "offscreen_route",
            "position": None,
            "anchor_entity_id": None,
            "description": "Exit path",
        }
        base_plan = {
            "duration": 4,
            "prompt": "Show room.",
            "shots": [
                {
                    "start_frame": 0,
                    "scene_id": "room",
                    "description": "Hero enters.",
                    "identity_ids": [],
                    "camera": [{"frame": 0, "position": [2, 1.5, 2], "target": [0, 1, 0], "fov": 45}],
                    "tracks": [],
                }
            ],
            "setup": {"scenes": [], "entities": [], "connections": []},
            "references": [],
        }
        for key in sorted(FORBIDDEN_WORLD_APPEARANCE_KEYS):
            with self.subTest(location="review_root", key=key):
                bad_review = {
                    "observed_cuts": [],
                    "issues": [],
                    "observations": "ok",
                    "scene_updates": [{"scene": {"id": "room", "description": "Workshop", "enclosure": None}, "evidence_frame": 0}],
                    "entity_updates": [{"entity": _pure_world()["entities"][0], "evidence_frame": 0, "state_note": "ok"}],
                    "connection_updates": [],
                    "reference_candidates": [],
                    key: "bad",
                }
                with self.assertRaises(InvalidModelData):
                    valid_review(bad_review, [0], {"scenes": [], "entities": []}, base_plan)

            with self.subTest(location="scene_updates", key=key):
                bad_review = {
                    "observed_cuts": [],
                    "issues": [],
                    "observations": "ok",
                    "scene_updates": [{"scene": {"id": "room", "description": "Workshop", "enclosure": None, key: "bad"}, "evidence_frame": 0}],
                    "entity_updates": [{"entity": _pure_world()["entities"][0], "evidence_frame": 0, "state_note": "ok"}],
                    "connection_updates": [],
                    "reference_candidates": [],
                }
                with self.assertRaises(InvalidModelData):
                    valid_review(bad_review, [0], {"scenes": [], "entities": []}, base_plan)

            with self.subTest(location="entity_updates", key=key):
                bad_review = {
                    "observed_cuts": [],
                    "issues": [],
                    "observations": "ok",
                    "scene_updates": [{"scene": {"id": "room", "description": "Workshop", "enclosure": None}, "evidence_frame": 0}],
                    "entity_updates": [{"entity": {**_pure_world()["entities"][0], key: "bad"}, "evidence_frame": 0, "state_note": "ok"}],
                    "connection_updates": [],
                    "reference_candidates": [],
                }
                with self.assertRaises(InvalidModelData):
                    valid_review(bad_review, [0], {"scenes": [], "entities": []}, base_plan)

            with self.subTest(location="connection_updates", key=key):
                bad_review = {
                    "observed_cuts": [],
                    "issues": [],
                    "observations": "ok",
                    "scene_updates": [{"scene": {"id": "room", "description": "Workshop", "enclosure": None}, "evidence_frame": 0}],
                    "entity_updates": [{"entity": _pure_world()["entities"][0], "evidence_frame": 0, "state_note": "ok"}],
                    "connection_updates": [{"connection": {**base_conn, key: "bad"}, "evidence_frame": 0}],
                    "reference_candidates": [],
                }
                with self.assertRaises(InvalidModelData):
                    valid_review(bad_review, [0], {"scenes": [], "entities": []}, base_plan)

    def test_export_world_viewer_includes_registered_prop_without_segments_or_references(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            run_dir = tmp_path / "pure_no_segments"
            run_dir.mkdir()
            world = _pure_world()
            world["entities"].append({
                "id": "untracked_crate",
                "scene_id": "room",
                "label": "Crate",
                "kind": "prop",
                "structure_type": "crate",
                "granularity": "low",
                "position": [-1.0, 0.25, 0.0],
                "yaw": 0,
                "size": [0.5, 0.5, 0.5],
                "parts": [_pure_part("body"), _pure_part("lid", "body")],
            })
            write(run_dir / "world.json", world)
            write(run_dir / "appearance.json", _sample_appearance_db())
            # plan.json lists untracked_crate, which is intentionally omitted from appearance.json
            write(run_dir / "plan.json", {
                "title": "Viewer Test",
                "identities": [
                    {"id": "hero", "kind": "person", "prompt_name": "Traveler Lin", "color": "#e03460", "appearance": "coat"},
                    {"id": "lantern", "kind": "prop", "prompt_name": "Brass Lantern", "color": "#338bed", "appearance": "brass"},
                    {"id": "untracked_crate", "kind": "prop", "prompt_name": "Crate", "color": "#30b771", "appearance": "wood"},
                ],
                "segments": [],
            })

            viewer_html = export_world_viewer(run_dir, tmp_path / "viewer.html")
            html = viewer_html.read_text(encoding="utf-8")
            match = re.search(
                r'<script type="application/json" id="code-for-movies-world-data">(.*?)</script>',
                html,
                re.DOTALL,
            )
            self.assertIsNotNone(match)
            payload = json.loads(match.group(1))
            self.assertEqual(payload["identity_colors"], {"hero": "#e03460", "lantern": "#338bed"})
            self.assertEqual(payload["prop_colors"], {"lantern": "#338bed"})
            preset_ids = {p["entity_id"] for p in payload["presets"] if "entity_id" in p}
            self.assertEqual(preset_ids, {"hero", "lantern"})

    def test_run_retake_preserves_existing_appearance_db(self):
        with TemporaryDirectory() as tmp:
            retake_dir = Path(tmp)
            world = _pure_world()
            world["entities"] = [world["entities"][0]]
            custom_app = {
                "version": 1,
                "identities": {
                    "hero": {
                        "id": "hero",
                        "kind": "person",
                        "prompt_name": "Custom Hero",
                        "identity_color": "#338bed",
                        "appearance": "Custom coat.",
                        "appearance_refs": [],
                        "dynamic_scenes": [],
                    },
                    "extra_prop": {
                        "id": "extra_prop",
                        "kind": "prop",
                        "prompt_name": "Extra Relic",
                        "identity_color": "#30b771",
                        "appearance": "Silver relic.",
                        "appearance_refs": [],
                        "dynamic_scenes": [],
                    },
                },
                "scenes": {
                    "room": {
                        "id": "room",
                        "appearance": "custom rainy room",
                        "appearance_refs": [],
                    }
                },
            }
            write(retake_dir / "appearance.json", custom_app)
            (retake_dir / "story.txt").write_text("Hero in room.", encoding="utf-8")
            write(retake_dir / "progress.json", {"segments": []})
            seg_dir = retake_dir / "segment-02" / "attempt-01"
            seg_dir.mkdir(parents=True)
            (seg_dir / "video.mp4").write_bytes(b"mp4-data")
            plan = {
                "duration": 4,
                "prompt": "Hero enters.",
                "shots": [{
                    "start_frame": 0,
                    "scene_id": "room",
                    "description": "Hero enters.",
                    "identity_ids": ["hero"],
                    "camera": [{"frame": 0, "position": [2, 1.5, 2], "target": [0, 1, 0], "fov": 45}],
                    "tracks": [],
                }],
                "setup": {"scenes": [], "entities": []},
                "references": [],
                "opening_frame": {"description": "Opening.", "reference_ids": []},
            }
            write(retake_dir / "retake.json", {
                "inputs": {},
                "world": world,
                "plan": plan,
                "identities": [
                    {"id": "hero", "kind": "person", "prompt_name": "Hero", "color": "#e03460", "appearance": "Default coat"},
                ],
                "references": [],
                "identity_history": {},
            })
            agent = Mock()
            agent.retrieve.return_value = {"opening": [], "video": [], "selected": []}
            movie = Movie(retake_dir, agent, Mock())
            result = {
                "world": world,
                "references": [],
                "attempt": 1,
                "people": [],
                "props": [],
                "grade": {"pass": True},
                "video": "attempt-01/video.mp4",
            }
            with patch.object(movie, "generate_segment", return_value=result):
                run_retake(movie)

            saved_app = read(retake_dir / "appearance.json")
            self.assertEqual(saved_app["identities"]["hero"]["identity_color"], "#338bed")
            self.assertEqual(saved_app["identities"]["hero"]["prompt_name"], "Custom Hero")
            self.assertIn("extra_prop", saved_app["identities"])
            self.assertEqual(saved_app["identities"]["extra_prop"]["identity_color"], "#30b771")
            self.assertEqual(saved_app["scenes"]["room"]["appearance"], "custom rainy room")


if __name__ == "__main__":
    unittest.main()
