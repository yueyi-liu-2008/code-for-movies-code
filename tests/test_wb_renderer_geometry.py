import json
import math
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from movie.block_agent import _camera_cue, _preset_rows, block
from movie.camera_clearance import _min_box_margin, _screen_xy, clear_shots
from movie.geometry import PROXY_VERSION, build_simulation
from movie.media import ffmpeg
from movie.node_runtime import resolve_node_binary
from movie.opening_alignment import (
    CHECKS,
    check,
    repair_image,
    require,
    verify_seed_alignment,
)
from movie.opening_camera import (
    _angles,
    _refine_local,
    _scene_blocking_boxes,
    _screen,
    camera_clearance_margin,
    solve_camera,
)
from movie.opening_seed import seed_anchors, seeded_image_prompt
from movie.pipeline import PipelineError, projected_layout, valid_world
from movie.proxy_quality import ProxyQualityError, check_opening_alignment, failure, inspect_proxy
from movie.rebuild_delta import _blocked, _blocking_boxes
from movie.screen_guidance import screen_guidance
from movie.structure_geometry import classify_structure, refine_structure, refine_structures

ROOT = Path(__file__).resolve().parents[1]


class WhiteBoxRendererAndGeometryTests(unittest.TestCase):
    def test_white_model_edges_and_reduced_emissive_on_tinted_props_and_humanoids(self):
        node = resolve_node_binary()
        if not node:
            self.skipTest("Node.js is required for Three.js white-model checks")
        script = r"""
import * as THREE from './movie/web/vendor/three.module.js';
import { makeWhiteModels } from './movie/web/white-model.js';

const world = {
  entities: [
    {
      id: 'wall_box',
      kind: 'architecture',
      structure_type: 'building',
      position: [0, 0, 0],
      yaw: 0,
      parts: [{ id: 'sg_wall_main', parent_id: null, shape: 'box', position: [0, 1.5, 0], rotation: [0, 0, 0], size: [2, 3, 0.3] }],
    },
    {
      id: 'parcel',
      kind: 'prop',
      position: [2, 0, 0],
      yaw: 0,
      parts: [{ id: 'body', parent_id: null, shape: 'box', position: [0, 0.25, 0], rotation: [0, 0, 0], size: [0.4, 0.5, 0.3] }],
    },
    {
      id: 'actor',
      kind: 'person',
      position: [4, 0, 0],
      yaw: 0,
      parts: [
        { id: 'torso', parent_id: null, shape: 'torso_form', position: [0, 1.1, 0], rotation: [0, 0, 0], size: [0.42, 0.52, 0.26] },
        { id: 'arm_l', parent_id: 'torso', shape: 'arm_form', position: [-0.28, 0.1, 0], rotation: [0, 0, 0], size: [0.11, 0.30, 0.11] },
        { id: 'pack', parent_id: 'torso', shape: 'box', position: [0, 0, -0.18], rotation: [0, 0, 0], size: [0.25, 0.32, 0.14] },
      ],
    },
    {
      id: 'legacy_net',
      kind: 'architecture',
      structure_type: 'scaffolding',
      position: [-3, 0, 0],
      yaw: 0,
      parts: [{ id: 'mesh_bay_1', parent_id: null, shape: 'box', position: [0, 1.1, 0], rotation: [0, 0, 0], size: [2.4, 2.2, 0.05] }],
    },
  ],
};

const idMap = new Map([['parcel', '#e03460'], ['actor', '#338bed']]);
const models = makeWhiteModels(THREE, world, new Map(), idMap);

const wallMesh = models[0].nodes.get('sg_wall_main').children[0];
const propGroup = models[1].nodes.get('body');
const propMesh = propGroup.children[0];
const torsoMesh = models[2].nodes.get('torso').children[0];
const packMesh = models[2].nodes.get('pack').children[0];
const netMesh = models[3].nodes.get('mesh_bay_1').children[0];

models[1].root.updateMatrixWorld(true);
const propBox = new THREE.Box3().setFromObject(models[1].root);

const emissiveRatio = propMesh.material.color.r > 0 ? propMesh.material.emissive.r / propMesh.material.color.r : 0;

console.log(JSON.stringify({
  wallEdges: wallMesh.children.filter(c => c.isLineSegments).length,
  propEdges: propMesh.children.filter(c => c.isLineSegments).length,
  propEdgeNonRay: propMesh.children.find(c => c.isLineSegments)?.userData?.nonRay === true,
  propGroupChildren: propGroup.children.length,
  torsoEdges: torsoMesh.children.filter(c => c.isLineSegments).length,
  packEdges: packMesh.children.filter(c => c.isLineSegments).length,
  emissiveRatio,
  polygonOffset: propMesh.material.polygonOffset === true,
  propBoxMin: propBox.min.toArray(),
  propBoxMax: propBox.max.toArray(),
  netTransparent: netMesh.material.transparent === true && netMesh.material.opacity < 0.5,
}));
"""
        proc = subprocess.run(
            [node, "--input-type=module", "-e", script],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(data["wallEdges"], 1)
        self.assertEqual(data["propEdges"], 1)
        self.assertTrue(data["propEdgeNonRay"])
        self.assertEqual(data["propGroupChildren"], 1)
        self.assertEqual(data["torsoEdges"], 1)
        self.assertEqual(data["packEdges"], 1)
        self.assertLessEqual(data["emissiveRatio"], 0.025)
        self.assertTrue(data["polygonOffset"])
        self.assertTrue(data["netTransparent"])
        for a, b in zip(data["propBoxMin"], [1.8, 0.0, -0.15]):
            self.assertAlmostEqual(a, b, places=6)
        for a, b in zip(data["propBoxMax"], [2.2, 0.5, 0.15]):
            self.assertAlmostEqual(a, b, places=6)

    def test_scene_and_lighting_mood_background_and_architectural_shadows(self):
        self.assertEqual(PROXY_VERSION, 11)
        world = {
            "scenes": [{"id": "yard", "description": "Outdoor courtyard.", "enclosure": None}],
            "entities": [{"id": "hall", "scene_id": "yard", "kind": "architecture", "position": [0, 0, 0], "yaw": 0, "size": [4, 3, 4], "parts": []}],
        }
        plan = {"duration": 2, "look": "Overcast dusk lighting.", "shots": [{"start_frame": 0, "scene_id": "yard", "description": "Wide shot.", "camera": [{"frame": 0, "position": [0, 2, 5], "target": [0, 1, 0], "fov": 45}], "tracks": []}]}
        sim = build_simulation(world, plan)
        self.assertEqual(sim["look"], "Overcast dusk lighting.")

        scene_js = (ROOT / "movie/web/scene.js").read_text(encoding="utf-8")
        self.assertIn("inferShotMood", scene_js)
        self.assertIn("#1d2430", scene_js)
        self.assertIn("#525a64", scene_js)
        self.assertIn("#8b98a4", scene_js)

        node = resolve_node_binary()
        if not node:
            self.skipTest("Node.js is required for lighting.js shadow tests")
        script = r"""
import * as THREE from './movie/web/vendor/three.module.js';
import { makeWhiteModels } from './movie/web/white-model.js';
import { guideLighting } from './movie/web/lighting.js';

const world = {
  entities: [
    {
      id: 'ext_building',
      kind: 'architecture',
      structure_type: 'building',
      position: [0, 0, 0],
      yaw: 0,
      parts: [
        { id: 'sg_mass', parent_id: null, shape: 'box', position: [0, 3, 0], rotation: [0, 0, 0], size: [24, 6, 10] },
        { id: 'sg_roof', parent_id: null, shape: 'gable', position: [0, 7, 0], rotation: [0, 0, 0], size: [24, 2, 10] },
      ],
    },
    {
      id: 'room_shell',
      kind: 'architecture',
      structure_type: 'room_enclosure',
      position: [0, 0, 0],
      yaw: 0,
      parts: [
        { id: 'floor', parent_id: null, shape: 'box', position: [0, -0.05, 0], rotation: [0, 0, 0], size: [5, 0.1, 5] },
        { id: 'ceiling', parent_id: null, shape: 'box', position: [0, 3.05, 0], rotation: [0, 0, 0], size: [5, 0.1, 5] },
        { id: 'wall_0_0', parent_id: null, shape: 'box', position: [0, 1.5, -2.5], rotation: [0, 0, 0], size: [5, 3, 0.1] },
        { id: 'jamb_0', parent_id: null, shape: 'box', position: [0.8, 1.1, 2.5], rotation: [0, 0, 0], size: [0.1, 2.2, 0.15] },
      ],
    },
    {
      id: 'actor',
      kind: 'person',
      position: [0, 0, 0],
      yaw: 0,
      parts: [{ id: 'torso', parent_id: null, shape: 'box', position: [0, 1.1, 0], rotation: [0, 0, 0], size: [0.4, 0.6, 0.3] }],
    },
  ],
};

const scene = new THREE.Scene();
const renderer = { shadowMap: { enabled: false, type: null } };
const models = makeWhiteModels(THREE, world, new Map(), new Map([['actor', '#338bed']]));
for (const m of models) scene.add(m.root);
const lightAt = guideLighting(THREE, renderer, scene, models);
lightAt(0, 1, 0);

const dirLight = scene.children.find(c => c.isDirectionalLight && c.castShadow);
const massMesh = models[0].nodes.get('sg_mass').children[0];
const roofMesh = models[0].nodes.get('sg_roof').children[0];
const floorMesh = models[1].nodes.get('floor').children[0];
const ceilMesh = models[1].nodes.get('ceiling').children[0];
const wallMesh = models[1].nodes.get('wall_0_0').children[0];
const jambMesh = models[1].nodes.get('jamb_0').children[0];
const actorMesh = models[2].nodes.get('torso').children[0];

lightAt(0, 1, 0, {
  hemiSky: 0x6b82a3, hemiGround: 0x2b2f38, hemiIntensity: 0.62,
  keyColor: 0xdce8ff, keyIntensity: 1.35,
  rimColor: 0x9ab8e8, rimIntensity: 0.72,
});

console.log(JSON.stringify({
  mapSize: dirLight.shadow.mapSize.x,
  shadowRight: dirLight.shadow.camera.right,
  massCast: massMesh.castShadow,
  roofCast: roofMesh.castShadow,
  floorCast: floorMesh.castShadow,
  ceilCast: ceilMesh.castShadow,
  wallCast: wallMesh.castShadow,
  jambCast: jambMesh.castShadow,
  actorCast: actorMesh.castShadow,
  nightKeyIntensity: dirLight.intensity,
}));
"""
        proc = subprocess.run(
            [node, "--input-type=module", "-e", script],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(data["mapSize"], 2048)
        self.assertGreater(data["shadowRight"], 8.0)
        self.assertTrue(data["massCast"])
        self.assertTrue(data["roofCast"])
        self.assertFalse(data["floorCast"])
        self.assertFalse(data["ceilCast"])
        self.assertFalse(data["wallCast"])
        self.assertTrue(data["jambCast"])
        self.assertTrue(data["actorCast"])
        self.assertAlmostEqual(data["nightKeyIntensity"], 1.35, places=3)

    def test_bridge_omits_railings_when_slab_or_railing_free_and_keeps_them_by_default(self):
        slab_bridge = {
            "id": "stone_bridge",
            "scene_id": "canal",
            "kind": "architecture",
            "structure_type": "bridge",
            "position": [0, 0, 0],
            "yaw": 0,
            "size": [1.4, 0.65, 3.8],
            "parts": [],
        }
        shots = [{"scene_id": "canal", "description": "Close view on the third stone slab edge."}]
        low = refine_structure(slab_bridge, "low", shots=shots)
        med = refine_structure(slab_bridge, "medium", shots=shots)
        high = refine_structure(slab_bridge, "high", shots=shots)
        self.assertGreaterEqual(len(low["parts"]), 4)
        self.assertGreater(len(med["parts"]), len(low["parts"]))
        self.assertGreater(len(high["parts"]), len(med["parts"]))
        self.assertEqual(refine_structure(high, "high", shots=shots), high)
        for p in high["parts"]:
            self.assertFalse(
                p["id"].startswith(("sg_railing_", "sg_rail_", "sg_curb_", "sg_baluster_", "sg_newel_")),
                p["id"],
            )

        std_bridge = {
            "id": "arch_bridge",
            "scene_id": "river",
            "kind": "architecture",
            "structure_type": "bridge",
            "position": [0, 0, 0],
            "yaw": 0,
            "size": [10.0, 2.6, 3.0],
            "parts": [],
        }
        w1 = {"scenes": [{"id": "river", "description": "Sunny alpine stone bridge over river.", "enclosure": None}], "entities": [std_bridge], "connections": []}
        w2 = {"scenes": [{"id": "river", "description": "Dark neon cyber alley with rain puddles.", "enclosure": None}], "entities": [std_bridge], "connections": []}
        r1 = refine_structures(w1, "high")
        r2 = refine_structures(w2, "high")
        self.assertEqual(r1["entities"], r2["entities"])
        self.assertTrue(any(p["id"].startswith("sg_railing_") for p in r1["entities"][0]["parts"]))

    def test_tree_canopy_sparser_and_respects_authored_foliage(self):
        unparted = {
            "id": "oak_tree",
            "scene_id": "yard",
            "kind": "architecture",
            "structure_type": "tree",
            "position": [0, 0, 0],
            "yaw": 0,
            "size": [3.6, 5.2, 3.6],
            "parts": [],
        }
        low = refine_structure(unparted, "low")
        med = refine_structure(unparted, "medium")
        high = refine_structure(unparted, "high")
        self.assertGreater(len(med["parts"]), len(low["parts"]))
        self.assertGreater(len(high["parts"]), len(med["parts"]))
        self.assertEqual(refine_structure(high, "high"), high)
        canopy_parts = [p for p in high["parts"] if "canopy" in p["id"] or "crown" in p["id"]]
        self.assertTrue(canopy_parts)
        for p in canopy_parts:
            self.assertLessEqual(p["size"][0], 0.35 * 3.6 + 1e-6, p["id"])

        authored = {
            **unparted,
            "id": "willow_tree",
            "parts": [
                {"id": "trunk", "parent_id": None, "shape": "cylinder", "position": [0, 1.5, 0], "rotation": [0, 0, 0], "size": [0.4, 3.0, 0.4]},
                {"id": "crown_top", "parent_id": None, "shape": "dome", "position": [0, 4.2, 0], "rotation": [0, 0, 0], "size": [1.8, 1.2, 1.8]},
            ],
        }
        authored_high = refine_structure(authored, "high")
        self.assertEqual(refine_structure(authored_high, "high"), authored_high)
        part_ids = {p["id"] for p in authored_high["parts"]}
        self.assertNotIn("sg_canopy_core", part_ids)
        self.assertNotIn("sg_canopy_lobe_0", part_ids)

    def test_scaffolding_and_thin_netting_are_open_frame_without_solid_slabs(self):
        scaff = {
            "id": "facade_scaffolding",
            "scene_id": "street",
            "kind": "architecture",
            "position": [0, 0, 0],
            "yaw": 0,
            "size": [6.0, 5.5, 1.2],
            "parts": [],
        }
        self.assertEqual(classify_structure(scaff), "scaffolding")
        low = refine_structure(scaff, "low")
        med = refine_structure(scaff, "medium")
        high = refine_structure(scaff, "high")
        self.assertGreater(len(med["parts"]), len(low["parts"]))
        self.assertGreater(len(high["parts"]), len(med["parts"]))
        high_ids = {p["id"] for p in high["parts"]}
        self.assertFalse(any(pid.startswith("sg_net_frame_") for pid in high_ids))
        self.assertTrue(any(pid.startswith("sg_net_diag_") for pid in high_ids))

        net = {
            "id": "safety_net",
            "scene_id": "street",
            "kind": "architecture",
            "position": [0, 0, 0],
            "yaw": 0,
            "size": [8.0, 2.2, 0.06],
            "parts": [
                {"id": "mesh_bay_1", "parent_id": None, "shape": "box", "position": [-2.6, 1.1, 0], "rotation": [0, 0, 0], "size": [2.5, 2.1, 0.05]},
                {"id": "mesh_bay_2", "parent_id": None, "shape": "box", "position": [0.0, 1.1, 0], "rotation": [0, 0, 0], "size": [2.5, 2.1, 0.05]},
                {"id": "mesh_bay_3", "parent_id": None, "shape": "box", "position": [2.6, 1.1, 0], "rotation": [0, 0, 0], "size": [2.5, 2.1, 0.05]},
            ],
        }
        self.assertEqual(classify_structure(net), "scaffolding")
        net_high = refine_structure(net, "high")
        self.assertEqual(refine_structure(net_high, "high"), net_high)
        valid_world({"scenes": [{"id": "street", "description": "s", "enclosure": None}], "entities": [net_high]}, strict_pure=True)
        for p in net_high["parts"]:
            self.assertFalse(p["id"] in {"mesh_bay_1", "mesh_bay_2", "mesh_bay_3"}, p["id"])
            if p["size"][0] >= 0.45 and p["size"][1] >= 0.45:
                self.fail(f"Found solid panel slab in open-frame netting: {p}")

    def test_shot2_closeup_targets_active_tabletop_prop_not_static_chest_prop_or_torso(self):
        workbench = {
            "id": "workbench", "kind": "architecture", "structure_type": "table", "scene_id": "shop",
            "position": [0, 0, 0.16], "yaw": 0, "size": [1.6, 0.84, 0.7],
            "parts": [{"id": "top", "parent_id": None, "shape": "box", "position": [0, 0.8, 0], "rotation": [0, 0, 0], "size": [1.6, 0.08, 0.7]}],
        }
        actor = {
            "id": "actor", "kind": "person", "scene_id": "shop",
            "position": [0, 0, -0.45], "yaw": 0, "size": [0.5, 1.7, 0.4], "parts": [],
        }
        pocket_tool = {
            "id": "pocket_tool", "kind": "prop", "scene_id": "shop",
            "position": [0.11, 1.22, -0.3], "yaw": 0, "size": [0.03, 0.16, 0.03], "parts": [],
        }
        leather_boot = {
            "id": "leather_boot", "kind": "prop", "scene_id": "shop",
            "position": [0, 0.84, 0.16], "yaw": 0, "size": [0.28, 0.12, 0.12], "parts": [],
        }
        entities = [workbench, actor, pocket_tool, leather_boot]
        shot1 = {"description": "Medium shot at the workbench.", "identity_ids": ["actor", "pocket_tool", "leather_boot"], "start_frame": 0, "scene_id": "shop"}
        shot2 = {"description": "Hard cut to tabletop close-up, hands turning the leather boot on the workbench while keeping the pocket tool visible.", "identity_ids": ["actor", "pocket_tool", "leather_boot"], "start_frame": 48, "scene_id": "shop"}
        self.assertEqual(_camera_cue(shot2, entities, []), ["insert", "leather_boot", "actor"])

        agent = Mock()
        agent._request.return_value = {
            "opening": "Actor stands at the workbench.",
            "shots": [
                {"c": [[0, "actor", "S", "M"]], "m": []},
                {
                    "c": [],
                    "m": [
                        {"id": "pocket_tool", "k": [[0, "xyz", 0.11, 1.22, -0.3, 0]]},
                        {"id": "leather_boot", "k": [[0, "xyz", 0, 0.84, 0.16, 0], [12, "xyz", 0.02, 0.88, 0.16, 0.4], [24, "xyz", 0, 0.84, 0.16, 0.8]]},
                    ],
                },
            ],
        }
        staging = {"scenes": [{"id": "shop", "enclosure": None}], "entities": entities, "connections": []}
        shots, _ = block(agent, {"segment": {"duration": 4, "shots": [shot1, shot2]}, "entry_transition": "cut"}, staging, [])
        clear_shots(shots, staging)

        # Contact/carry keyframes ("carry" / "on" containing entity ID strings) must not raise ValueError in block()
        carry_agent = Mock()
        carry_agent._request.return_value = {
            "opening": "Actor holds leather boot at the workbench.",
            "shots": [{
                "c": [[0, "actor", "S", "M"]],
                "m": [{"id": "leather_boot", "k": [[0, "carry", "actor", 0.0, 0.9, 0.3], [24, "on", "workbench", 0.0, 0.0]]}],
            }],
        }
        carry_shots, _ = block(carry_agent, {"segment": {"duration": 2, "shots": [shot1]}, "entry_transition": "cut"}, staging, [])
        self.assertEqual(len(carry_shots), 1)
        cam2 = shots[1]["camera"][0]
        self.assertGreaterEqual(cam2["fov"], 28)
        self.assertLess(cam2["target"][1], 1.0)
        self.assertAlmostEqual(cam2["target"][2], 0.16, delta=0.1)
        boxes = _blocking_boxes(entities)
        self.assertFalse(_blocked(cam2["position"], cam2["position"], boxes))

        # Direct clear_shots torso-aim retarget check
        bad_shots = [
            {"scene_id": "shop", "description": "Wide shot.", "camera": [{"frame": 0, "position": [0, 1.5, 2.2], "target": [0, 1.0, 0], "fov": 45}], "tracks": []},
            {
                "scene_id": "shop",
                "description": "Close-up of hands working on the workbench.",
                "camera": [{"frame": 48, "position": [0, 1.15, 0.85], "target": [0, 1.25, -0.45], "fov": 40}],
                "tracks": [
                    {"entity_id": "actor", "keys": [{"frame": 48, "position": [0, 0, -0.45], "yaw": 0}]},
                    {"entity_id": "pocket_tool", "keys": [{"frame": 48, "position": [0.11, 1.22, -0.3], "yaw": 0}]},
                    {"entity_id": "leather_boot", "keys": [{"frame": 48, "position": [0, 0.84, 0.16], "yaw": 0}, {"frame": 70, "position": [0.05, 0.89, 0.16], "yaw": 0.4}]},
                ],
            },
        ]
        clear_shots(bad_shots, staging)
        self.assertLess(bad_shots[1]["camera"][0]["target"][1], 1.0)
        self.assertGreaterEqual(bad_shots[1]["camera"][0]["fov"], 28)

    def test_opening_camera_blocks_wall_penetration_and_falls_back_safely(self):
        rng = np.random.default_rng(123)
        xyz = rng.uniform([-1.5, 0.2, -1.5], [1.5, 2.2, 1.5], size=(14, 3))
        true_cam = {"frame": 0, "position": [0.0, 1.6, 3.5], "target": [0.0, 1.2, 0.0], "fov": 44.0}
        obs, depth = _screen(xyz, true_cam["position"], 0.0, -math.atan2(0.4, 3.5), 44.0, 16 / 9)
        self.assertTrue(np.all(depth > 0.5))
        matches = [
            {"name": f"pt_{i}", "world": xyz[i].tolist(), "photo_xy": obs[i].tolist(), "entity": "wall", "entity_id": "wall"}
            for i in range(len(xyz))
        ]
        pillar = {
            "id": "pillar", "kind": "architecture", "scene_id": "room",
            "position": [-0.65, 0.0, 3.5], "yaw": 0.0, "size": [1.0, 3.0, 0.4],
            "parts": [{"id": "col", "parent_id": None, "shape": "box", "position": [0, 1.5, 0], "rotation": [0, 0, 0], "size": [1.0, 3.0, 0.4]}],
        }
        world = {"scenes": [{"id": "room", "enclosure": None}], "entities": [pillar]}
        boxes = _scene_blocking_boxes(world, {"scene_id": "room"})

        # Case A: _refine_local rejects blocked local proposal from propose() when bisection cannot clear
        blocked_pose = {**true_cam, "position": [-1.0, 1.5, 3.5]}
        self.assertTrue(_blocked(blocked_pose["position"], blocked_pose["position"], boxes))
        with patch("movie.camera_local_refine.propose", return_value=blocked_pose):
            res = _refine_local(true_cam, true_cam, matches, set(), {}, {}, boxes=boxes)
        self.assertFalse(_blocked(res["camera"]["position"], res["camera"]["position"], boxes))
        self.assertTrue(any(r.get("blocked_by_architecture") for r in res["rounds"]))

        # Case A2: narrow pillar allows bisected proposal while remaining unblocked
        narrow = {
            "id": "narrow", "kind": "architecture", "scene_id": "room",
            "position": [-1.0, 0.0, 3.5], "yaw": 0.0, "size": [0.24, 3.0, 0.24],
            "parts": [{"id": "col", "parent_id": None, "shape": "box", "position": [0, 1.5, 0], "rotation": [0, 0, 0], "size": [0.24, 3.0, 0.24]}],
        }
        narrow_boxes = _blocking_boxes([narrow])
        with patch("movie.camera_local_refine.propose", return_value=blocked_pose):
            res_narrow = _refine_local(true_cam, true_cam, matches, set(), {}, {}, boxes=narrow_boxes)
        self.assertFalse(_blocked(res_narrow["camera"]["position"], res_narrow["camera"]["position"], narrow_boxes))

        # Case B: box enclosing unconstrained solution pushes out or raises common camera pose error
        enclosing = {
            "id": "enclosing", "kind": "architecture", "scene_id": "room",
            "position": [0.0, 1.6, 3.5], "yaw": 0.0, "size": [0.3, 0.5, 0.3],
            "parts": [{"id": "blk", "parent_id": None, "shape": "box", "position": [0, 0, 0], "rotation": [0, 0, 0], "size": [0.3, 0.5, 0.3]}],
        }
        enc_boxes = _blocking_boxes([enclosing])
        try:
            cam, _ = solve_camera(
                {**true_cam, "position": [0.25, 1.6, 3.5]},
                xyz,
                obs,
                boxes=enc_boxes,
            )
            self.assertFalse(_blocked(cam["position"], cam["position"], enc_boxes))
        except PipelineError as exc:
            self.assertIn("common camera pose", str(exc).lower())

        # Case C: camera_clearance.clear_shots moves an eye < 0.08m from a pillar to >= 0.08m
        near_pillar = {
            "id": "near_col", "kind": "architecture", "scene_id": "room",
            "position": [0.0, 0.0, 3.0], "yaw": 0.0, "size": [0.3, 3.0, 0.3],
            "parts": [{"id": "col", "parent_id": None, "shape": "box", "position": [0, 1.5, 0], "rotation": [0, 0, 0], "size": [0.3, 3.0, 0.3]}],
        }
        staging = {"scenes": [{"id": "room", "enclosure": None}], "entities": [near_pillar]}
        shots = [{"scene_id": "room", "description": "Wide view.", "camera": [{"frame": 0, "position": [0.0, 1.5, 3.19], "target": [0.0, 1.2, 0.0], "fov": 45}], "tracks": []}]
        self.assertLess(_min_box_margin(shots[0]["camera"][0]["position"], _blocking_boxes([near_pillar])), 0.08)
        clear_shots(shots, staging)
        self.assertGreaterEqual(_min_box_margin(shots[0]["camera"][0]["position"], _blocking_boxes([near_pillar])), 0.08)

    def test_opening_seed_anchors_and_alignment_gates(self):
        arch_world = {
            "scenes": [{
                "id": "courtyard",
                "description": "Stone courtyard.",
                "enclosure": {"floor": [{"entity_id": "ground_shell", "part_id": "floor"}], "ceiling": [], "walls": []},
            }],
            "entities": [
                {"id": "ground_shell", "scene_id": "courtyard", "kind": "architecture", "structure_type": "terrain", "size": [20, 0.2, 20], "parts": [{"id": "floor"}]},
                {"id": "arch_bridge", "scene_id": "courtyard", "kind": "architecture", "structure_type": "arch_bridge", "label": "Stone Arch Bridge", "size": [8, 3, 2.5], "parts": []},
                {"id": "tower", "scene_id": "courtyard", "kind": "architecture", "structure_type": "tower", "label": "Watch Tower", "size": [3, 6, 3], "parts": []},
            ],
            "connections": [],
        }
        plan = {"duration": 3, "shots": [{"start_frame": 0, "scene_id": "courtyard", "identity_ids": [], "tracks": [], "camera": [{"frame": 0, "position": [0, 2, 8], "target": [0, 1, 0], "fov": 45}]}]}
        anchors = seed_anchors(arch_world, plan)
        anchor_ids = [a["id"] for a in anchors]
        self.assertIn("arch_bridge", anchor_ids)
        self.assertIn("tower", anchor_ids)
        self.assertNotIn("ground_shell", anchor_ids)

        prompt = seeded_image_prompt(
            "Dusk over the courtyard.",
            ["Weathered stone."],
            [{"kind": "scene", "target_id": "courtyard", "view": "wide"}],
            arch_world,
            plan,
        )
        self.assertIn("Image 1 is the complete frame", prompt)
        self.assertIn("NEVER copy their camera angle", prompt)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            guide = root / "guide.png"
            g_img = Image.new("RGB", (320, 180), "#404040")
            ImageDraw.Draw(g_img).rectangle((40, 30, 140, 150), fill="#d0d0d0")
            g_img.save(guide)

            # Aspect mismatch short-circuits without calling agent
            bad_aspect = root / "bad_aspect.png"
            Image.new("RGB", (180, 320), "#909090").save(bad_aspect)
            agent = Mock()
            res_aspect = check(agent, guide, bad_aspect, [{"id": "arch_bridge"}], root / "rep1.json")
            self.assertFalse(res_aspect["passed"])
            agent.compare_opening.assert_not_called()

            # Flat image short-circuits without calling agent
            flat_img = root / "flat.png"
            Image.new("RGB", (320, 180), "#777777").save(flat_img)
            res_flat = check(agent, guide, flat_img, [{"id": "arch_bridge"}], root / "rep2.json")
            self.assertFalse(res_flat["passed"])
            agent.compare_opening.assert_not_called()

            # Structured image calls agent and records deterministic telemetry
            good_img = root / "good.png"
            g_img.save(good_img)
            agent.compare_opening.return_value = {
                "anchors": [{"id": "arch_bridge", "guide_box": [12, 16, 44, 83], "image_box": [12, 16, 44, 83]}],
                "checks": dict.fromkeys(CHECKS, "match"),
                "evidence": "Aligned.",
                "fix": "",
            }
            res_good = check(agent, guide, good_img, [{"id": "arch_bridge"}], root / "rep3.json")
            self.assertTrue(res_good["passed"])
            self.assertIn("deterministic", res_good)
            self.assertGreater(res_good["deterministic"]["edge_cosine"], 0.9)

            # verify_seed_alignment thresholds
            self.assertTrue(verify_seed_alignment({"seed_median_error_pp": 1.2, "fit_median_error_pp": 0.9})["aligned"])
            drifted = verify_seed_alignment({"seed_median_error_pp": 12.5, "fit_median_error_pp": 1.0})
            self.assertFalse(drifted["aligned"])
            self.assertTrue(any("seed_median_error_pp" in iss for iss in drifted["issues"]))

            # repair_image detects .ark.json and handles empty anchors/fix
            out_png = root / "repaired.png"
            out_png.with_suffix(".ark.json").write_text("{}", encoding="utf-8")
            gen = Mock()
            repair_image(gen, out_png, guide, flat_img, res_flat, "Stone.")
            gen.resume.assert_called_once()
            gen.generate.assert_not_called()

            # require() catches OSError from optional opening_layers rescue and raises PipelineError
            rep_dir = root / "req"
            rep_dir.mkdir()
            g_path = rep_dir / "guide.png"
            c_path = rep_dir / "cand.png"
            g_img.save(g_path)
            c_img = Image.new("RGB", (320, 180), "#404040")
            ImageDraw.Draw(c_img).rectangle((200, 30, 300, 150), fill="#d0d0d0")
            c_img.save(c_path)
            req_agent = Mock()
            req_agent._request = Mock()
            req_agent.compare_opening.return_value = {
                "anchors": [{"id": "arch_bridge", "guide_box": [12, 16, 44, 83], "image_box": [62, 16, 94, 83]}],
                "checks": {**dict.fromkeys(CHECKS, "match"), "scene_layout": "different"},
                "evidence": "Shifted.",
                "fix": "Move left.",
            }
            with patch("movie.opening_layers.compose", side_effect=OSError("no swift")):
                with self.assertRaises(PipelineError):
                    require(
                        req_agent,
                        g_path,
                        c_path,
                        [{"id": "arch_bridge"}],
                        lambda fixed, _: c_img.save(fixed),
                    )

    def test_proxy_quality_multiregion_and_opening_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Smooth horizontal gradient (global span ~18 > 9, 0 sharp edges / 0 active 4x3 tiles)
            grad = Image.new("RGB", (160, 90))
            px = grad.load()
            for y in range(90):
                for x in range(160):
                    v = 80 + int(18 * x / 159)
                    px[x, y] = (v, v, v)
            grad_png = root / "grad.png"
            grad.save(grad_png)
            grad_mp4 = root / "grad.mp4"
            ffmpeg("-loglevel", "error", "-loop", "1", "-i", grad_png, "-t", "1", "-r", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", grad_mp4)
            sim = {"frames": 24, "fps": 24, "shots": [{"start_frame": 0, "end_frame": 24, "description": "Wide shot.", "camera": [{"frame": 0, "fov": 45}], "tracks": []}]}
            grad_res = inspect_proxy(grad_mp4, sim)
            self.assertFalse(grad_res[0]["passed"])
            self.assertEqual(grad_res[0]["low_detail_frames"], 24)

            # Structured multi-region frame
            good = Image.new("RGB", (320, 180), "#353535")
            draw = ImageDraw.Draw(good)
            draw.rectangle((30, 20, 140, 150), fill="#d0d0d0")
            draw.rectangle((180, 60, 290, 160), fill="#888888")
            good_png = root / "good.png"
            good.save(good_png)
            good_mp4 = root / "good.mp4"
            ffmpeg("-loglevel", "error", "-loop", "1", "-i", good_png, "-t", "1", "-r", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", good_mp4)
            self.assertTrue(inspect_proxy(good_mp4, sim)[0]["passed"])

            # Aligned vs misaligned opening frame
            aligned_open = root / "aligned.png"
            good.save(aligned_open)
            align_metrics = check_opening_alignment(good_mp4, aligned_open)
            self.assertTrue(align_metrics["passed"])
            self.assertGreaterEqual(align_metrics["edge_cosine"], 0.55)

            misaligned = Image.new("RGB", (320, 180), "#d0d0d0")
            ImageDraw.Draw(misaligned).rectangle((120, 10, 200, 170), fill="#101010")
            mis_open = root / "misaligned.png"
            misaligned.save(mis_open)
            with self.assertRaises(ProxyQualityError):
                check_opening_alignment(good_mp4, mis_open)

            mis_res = inspect_proxy(good_mp4, sim, opening_image=mis_open)
            self.assertFalse(mis_res[0]["passed"])
            self.assertIn("alignment_error", mis_res[0])
            self.assertIn("disagrees with opening frame", failure(mis_res))

    def test_screen_guidance_emits_structural_landmarks_without_people(self):
        world = {
            "scenes": [{
                "id": "canal",
                "description": "Stone canal.",
                "enclosure": {"floor": [{"entity_id": "canal_shell", "part_id": "floor"}], "ceiling": [], "walls": []},
            }],
            "entities": [
                {"id": "canal_shell", "scene_id": "canal", "kind": "architecture", "structure_type": "terrain", "position": [0, 0, 0], "yaw": 0, "size": [30, 0.2, 30], "parts": [{"id": "floor", "parent_id": None, "shape": "box", "position": [0, -0.1, 0], "rotation": [0, 0, 0], "size": [30, 0.2, 30]}]},
                {"id": "arch_bridge", "scene_id": "canal", "kind": "architecture", "structure_type": "arch_bridge", "label": "Stone Arch Bridge", "position": [0, 0, 0], "yaw": 0, "size": [6, 2.5, 2.4], "parts": [{"id": "deck", "parent_id": None, "shape": "box", "position": [0, 1.5, 0], "rotation": [0, 0, 0], "size": [6, 0.4, 2.4]}]},
                {"id": "lamp_post", "scene_id": "canal", "kind": "prop", "structure_type": "utility_pole", "label": "Canal Lamp", "position": [3.5, 0, 1.0], "yaw": 0, "size": [0.3, 3.2, 0.3], "parts": [{"id": "shaft", "parent_id": None, "shape": "cylinder", "position": [0, 1.6, 0], "rotation": [0, 0, 0], "size": [0.25, 3.2, 0.25]}]},
            ],
            "connections": [],
        }
        plan = {
            "duration": 2,
            "shots": [{
                "start_frame": 0,
                "scene_id": "canal",
                "description": "Wide view of the bridge.",
                "identity_ids": [],
                "tracks": [],
                "camera": [{"frame": 0, "position": [0, 2.2, 8.5], "target": [0, 1.2, 0], "fov": 45}],
            }],
        }
        with patch("movie.screen_guidance.ffmpeg") as mock_ffmpeg:
            guidance = screen_guidance(None, plan, world, max_rows=6)
            mock_ffmpeg.assert_not_called()
        self.assertEqual(guidance["columns"], ["frame", "id", "cx", "cy", "w", "h"])
        self.assertTrue(guidance["rows"])
        self.assertLessEqual(len(guidance["rows"]), 6)
        ids = {r[1] for r in guidance["rows"]}
        self.assertIn("arch_bridge", ids)
        self.assertNotIn("canal_shell", ids)
        formatted = projected_layout(guidance["rows"], {e["id"]: e for e in world["entities"]}, room=2000)
        self.assertIn("Stone Arch Bridge", formatted)

        # Empty scene without camera returns rows == [] without calling ffmpeg
        empty_plan = {"duration": 1, "shots": [{"start_frame": 0, "scene_id": "elsewhere", "identity_ids": [], "tracks": []}]}
        with patch("movie.screen_guidance.ffmpeg") as mock_ffmpeg:
            self.assertEqual(screen_guidance(None, empty_plan, world)["rows"], [])
            mock_ffmpeg.assert_not_called()

    def test_rotated_and_multibay_netting_decomposition(self):
        net_rot = {
            "id": "safety_net_rot",
            "scene_id": "s",
            "kind": "architecture",
            "position": [0, 0, 0],
            "yaw": 0,
            "size": [0.06, 2.2, 2.6],
            "parts": [
                {
                    "id": "mesh_bay_0",
                    "parent_id": None,
                    "shape": "box",
                    "position": [0, 1.1, 0],
                    "rotation": [0, math.pi / 2, 0],
                    "size": [2.5, 2.1, 0.05],
                }
            ],
        }
        res_rot = refine_structure(net_rot, "high")
        self.assertEqual(refine_structure(res_rot, "high"), res_rot)
        valid_world({"scenes": [{"id": "s", "description": "s", "enclosure": None}], "entities": [res_rot]}, strict_pure=True)
        by_id = {p["id"]: p for p in res_rot["parts"]}
        bar_l = by_id["mesh_bay_0_bar_l"]
        bar_r = by_id["mesh_bay_0_bar_r"]
        self.assertLess(abs(bar_l["position"][0]), 0.05)
        self.assertGreater(bar_l["position"][2], 1.0)
        self.assertLess(bar_r["position"][2], -1.0)
        # Verify diagonal rotation is composed in the panel's Y-rotated YZ plane
        from movie.subject_geometry import _basis, _rotate
        diag_axis = _rotate(_basis(by_id["mesh_bay_0_diag_a"]["rotation"]), [0, 1, 0])
        self.assertLess(abs(diag_axis[0]), 0.05)
        self.assertGreater(abs(diag_axis[2]), 0.5)

        net_10bay = {
            "id": "safety_net_10",
            "scene_id": "s",
            "kind": "architecture",
            "position": [0, 0, 0],
            "yaw": 0,
            "size": [25.0, 2.2, 0.06],
            "parts": [
                {
                    "id": f"mesh_bay_{i}",
                    "parent_id": None,
                    "shape": "box",
                    "position": [(i - 4.5) * 2.5, 1.1, 0],
                    "rotation": [0, 0, 0],
                    "size": [2.4, 2.1, 0.05],
                }
                for i in range(10)
            ],
        }
        low10 = refine_structure(net_10bay, "low")
        med10 = refine_structure(net_10bay, "medium")
        high10 = refine_structure(net_10bay, "high")
        self.assertGreater(len(med10["parts"]), len(low10["parts"]))
        self.assertGreater(len(high10["parts"]), len(med10["parts"]))
        self.assertEqual(refine_structure(high10, "high"), high10)

    def test_stationary_tabletop_closeup_and_long_shot_grazing_clearance(self):
        workbench = {
            "id": "workbench", "kind": "architecture", "structure_type": "table", "scene_id": "shop",
            "position": [0, 0, 0.16], "yaw": 0, "size": [1.6, 0.84, 0.7],
            "parts": [{"id": "top", "parent_id": None, "shape": "box", "position": [0, 0.8, 0], "rotation": [0, 0, 0], "size": [1.6, 0.08, 0.7]}],
        }
        actor = {
            "id": "actor", "kind": "person", "scene_id": "shop",
            "position": [0, 0, -0.45], "yaw": 0, "size": [0.5, 1.7, 0.4], "parts": [],
        }
        pocket_tool = {
            "id": "pocket_tool", "kind": "prop", "scene_id": "shop",
            "position": [0.11, 1.22, -0.3], "yaw": 0, "size": [0.03, 0.16, 0.03], "parts": [],
        }
        tiny_washer = {
            "id": "tiny_washer", "kind": "prop", "scene_id": "shop",
            "position": [0, 0.84, 0.16], "yaw": 0, "size": [0.06, 0.02, 0.06], "parts": [],
        }
        bg_cart = {
            "id": "bg_cart", "kind": "prop", "scene_id": "shop",
            "position": [4.0, 0.0, 4.0], "yaw": 0, "size": [0.4, 0.4, 0.4], "parts": [],
        }
        entities = [workbench, actor, pocket_tool, tiny_washer, bg_cart]
        staging = {"scenes": [{"id": "shop", "enclosure": None}], "entities": entities, "connections": []}

        # Stationary tiny_washer on workbench must beat taller chest pocket_tool and distant moving bg_cart
        shots = [
            {"scene_id": "shop", "description": "Wide shot.", "camera": [{"frame": 0, "position": [0, 1.5, 2.0], "target": [0, 1, 0], "fov": 45}], "tracks": []},
            {
                "scene_id": "shop",
                "description": "Close-up of hands working on the workbench.",
                "camera": [{"frame": 48, "position": [0, 1.15, 0.85], "target": [0, 1.25, -0.45], "fov": 40}],
                "tracks": [
                    {"entity_id": "actor", "keys": [{"frame": 48, "position": [0, 0, -0.45], "yaw": 0}]},
                    {"entity_id": "pocket_tool", "keys": [{"frame": 48, "position": [0.11, 1.22, -0.3], "yaw": 0}]},
                    {"entity_id": "tiny_washer", "keys": [{"frame": 48, "position": [0, 0.84, 0.16], "yaw": 0}]},
                    {"entity_id": "bg_cart", "keys": [{"frame": 48, "position": [4.0, 0.0, 4.0], "yaw": 0}, {"frame": 72, "position": [4.5, 0.0, 4.0], "yaw": 0}]},
                ],
            },
        ]
        clear_shots(shots, staging)
        self.assertAlmostEqual(shots[1]["camera"][0]["target"][1], 0.85, delta=0.05)
        self.assertAlmostEqual(shots[1]["camera"][0]["target"][2], 0.16, delta=0.05)

        # _preset_rows must not swap stationary tabletop insert for unrelated bg_cart or carried chest pocket_tool
        rows_bg = _preset_rows(
            [],
            ["insert", "tiny_washer", "actor"],
            [
                {"entity_id": "tiny_washer", "keys": [{"frame": 0, "position": [0, 0.84, 0.16], "yaw": 0}]},
                {"entity_id": "bg_cart", "keys": [{"frame": 0, "position": [4.0, 0.0, 4.0], "yaw": 0}, {"frame": 24, "position": [4.6, 0.0, 4.0], "yaw": 0}]},
            ],
            0, 24, entities,
        )
        self.assertEqual(rows_bg, [[0, "insert", "tiny_washer", "actor"]])
        rows_carried = _preset_rows(
            [],
            ["insert", "tiny_washer", "actor"],
            [
                {"entity_id": "tiny_washer", "keys": [{"frame": 0, "position": [0, 0.84, 0.16], "yaw": 0}]},
                {"entity_id": "pocket_tool", "keys": [{"frame": 0, "position": [0.11, 1.22, -0.3], "yaw": 0}, {"frame": 24, "position": [0.13, 1.22, -0.28], "yaw": 0}]},
            ],
            0, 24, entities, scene_id="shop", identity_ids=["actor", "pocket_tool", "tiny_washer"],
        )
        self.assertEqual(rows_carried, [[0, "insert", "tiny_washer", "actor"]])

        # Long multi-sample shot with one grazing wall sample still clears >= 0.08m even when score <= 0.35
        near_pillar = {
            "id": "near_col", "kind": "architecture", "scene_id": "room",
            "position": [0.0, 0.0, 3.0], "yaw": 0.0, "size": [0.3, 3.0, 0.3],
            "parts": [{"id": "col", "parent_id": None, "shape": "box", "position": [0, 1.5, 0], "rotation": [0, 0, 0], "size": [0.3, 3.0, 0.3]}],
        }
        long_shot = [{
            "scene_id": "room",
            "description": "Slow pan.",
            "camera": [
                {"frame": 0, "position": [0.0, 1.5, 3.19], "target": [0.0, 1.2, 0.0], "fov": 45},
                {"frame": 96, "position": [0.0, 1.5, 4.2], "target": [0.0, 1.2, 0.0], "fov": 45},
            ],
            "tracks": [],
        }]
        clear_shots(long_shot, {"scenes": [{"id": "room", "enclosure": None}], "entities": [near_pillar]})
        self.assertGreaterEqual(_min_box_margin(long_shot[0]["camera"][0]["position"], _blocking_boxes([near_pillar])), 0.08)

        # Shot 2+ close-up framing tracked person + active prop restores clipped headroom without clipping prop
        mug = {
            "id": "mug", "kind": "prop", "scene_id": "shop",
            "position": [0.0, 1.15, -0.20], "yaw": 0, "size": [0.09, 0.12, 0.09], "parts": [],
        }
        mcu_shots = [
            {"scene_id": "shop", "description": "Wide shot.", "camera": [{"frame": 0, "position": [0, 1.5, 2.5], "target": [0, 1, 0], "fov": 45}], "tracks": []},
            {
                "scene_id": "shop",
                "description": "Close-up of the actor inspecting the mug.",
                "identity_ids": ["actor", "mug"],
                "camera": [{"frame": 48, "position": [0.15, 1.32, 0.80], "target": [0.0, 1.25, -0.35], "fov": 40}],
                "tracks": [
                    {"entity_id": "actor", "keys": [{"frame": 48, "position": [0, 0, -0.45], "yaw": 0}]},
                    {"entity_id": "mug", "keys": [{"frame": 48, "position": [0.0, 1.15, -0.20], "yaw": 0}, {"frame": 72, "position": [0.02, 1.18, -0.20], "yaw": 0.1}]},
                ],
            },
        ]
        pre_head = _screen_xy([0, 1.7 * 1.02, -0.45], mcu_shots[1]["camera"][0])
        self.assertLess(pre_head[1], 0.0)
        clear_shots(mcu_shots, {"scenes": [{"id": "shop", "enclosure": None}], "entities": [actor, mug], "connections": []})
        mcu_cam = mcu_shots[1]["camera"][0]
        post_head = _screen_xy([0, 1.7 * 1.02, -0.45], mcu_cam)
        post_prop_bot = _screen_xy([0.0, 1.15, -0.20], mcu_cam)
        self.assertGreaterEqual(post_head[1], 6.0)
        self.assertLessEqual(post_prop_bot[1], 94.0)
        self.assertLessEqual(mcu_cam["fov"], 56.0)

        # Pure disembodied tabletop/hand insert (head far above frame) must NOT be widened/raised
        pure_insert = [
            {"scene_id": "shop", "description": "Wide shot.", "camera": [{"frame": 0, "position": [0, 1.5, 2.5], "target": [0, 1, 0], "fov": 45}], "tracks": []},
            {
                "scene_id": "shop",
                "description": "Tabletop close-up of hands on workbench.",
                "identity_ids": ["actor", "tiny_washer"],
                "camera": [{"frame": 48, "position": [0, 1.15, 0.85], "target": [0, 0.85, 0.16], "fov": 36}],
                "tracks": [
                    {"entity_id": "actor", "keys": [{"frame": 48, "position": [0, 0, -0.45], "yaw": 0}]},
                    {"entity_id": "tiny_washer", "keys": [{"frame": 48, "position": [0, 0.84, 0.16], "yaw": 0}]},
                ],
            },
        ]
        clear_shots(pure_insert, staging)
        self.assertLess(pure_insert[1]["camera"][0]["target"][1], 0.95)
        self.assertLessEqual(pure_insert[1]["camera"][0]["fov"], 36)

    def test_opening_camera_enforces_min_clearance_on_grazing_pose(self):
        rng = np.random.default_rng(7)
        xyz = rng.uniform([-1.5, 0.2, -1.5], [1.5, 2.2, 1.5], size=(12, 3))
        near_cam = {"frame": 0, "position": [0.0, 1.6, 3.11], "target": [0.0, 1.2, 0.0], "fov": 45.0}
        obs_near, depth = _screen(xyz, near_cam["position"], *_angles(near_cam), near_cam["fov"], 16 / 9)
        self.assertTrue(np.all(depth > 0.5))
        thin_wall = {
            "id": "thin_wall", "kind": "architecture", "scene_id": "room",
            "position": [0.0, 0.0, 3.0], "yaw": 0.0, "size": [6.0, 3.0, 0.2],
            "parts": [{"id": "w", "parent_id": None, "shape": "box", "position": [0, 1.5, 0], "rotation": [0, 0, 0], "size": [6.0, 3.0, 0.2]}],
        }
        tw_boxes = _blocking_boxes([thin_wall])
        self.assertLess(camera_clearance_margin(near_cam["position"], tw_boxes), 0.08)
        cam_out, _ = solve_camera(near_cam, xyz, obs_near, boxes=tw_boxes, min_clearance=0.08)
        self.assertGreaterEqual(camera_clearance_margin(cam_out["position"], tw_boxes), 0.08)

        # _refine_local rejects grazing proposal < min_clearance when incumbent has >= min_clearance
        safe_cam = {**near_cam, "position": [0.0, 1.6, 3.25]}
        obs_safe, _ = _screen(xyz, safe_cam["position"], *_angles(safe_cam), safe_cam["fov"], 16 / 9)
        matches = [
            {"name": f"pt_{i}", "world": xyz[i].tolist(), "photo_xy": obs_safe[i].tolist(), "entity": "wall", "entity_id": "wall"}
            for i in range(len(xyz))
        ]
        grazing_prop = {**near_cam, "position": [0.0, 1.6, 3.11]}
        with patch("movie.camera_local_refine.propose", return_value=grazing_prop):
            res = _refine_local(safe_cam, safe_cam, matches, set(), {}, {}, boxes=tw_boxes, min_clearance=0.08)
        self.assertGreaterEqual(camera_clearance_margin(res["camera"]["position"], tw_boxes), 0.08)

    def test_lighting_typed_shell_transparent_netting_and_scene_daytime_mood(self):
        node = resolve_node_binary()
        if not node:
            self.skipTest("Node.js is required for lighting.js and scene.js checks")
        script = r"""
import fs from 'node:fs';
import * as THREE from './movie/web/vendor/three.module.js';
import { makeWhiteModels } from './movie/web/white-model.js';
import { guideLighting } from './movie/web/lighting.js';

const world = {
  entities: [
    {
      id: 'workshop_shell',
      kind: 'architecture',
      structure_type: 'workshop',
      position: [0, 0, 0],
      yaw: 0,
      parts: [
        { id: 'floor', parent_id: null, shape: 'box', position: [0, -0.05, 0], rotation: [0, 0, 0], size: [6, 0.1, 6] },
        { id: 'ceiling', parent_id: null, shape: 'box', position: [0, 3.05, 0], rotation: [0, 0, 0], size: [6, 0.1, 6] },
        { id: 'wall_0_0', parent_id: null, shape: 'box', position: [0, 1.5, -3], rotation: [0, 0, 0], size: [6, 3, 0.1] },
        { id: 'jamb_0', parent_id: null, shape: 'box', position: [0.8, 1.1, 3], rotation: [0, 0, 0], size: [0.1, 2.2, 0.15] },
      ],
    },
    {
      id: 'legacy_net',
      kind: 'architecture',
      structure_type: 'scaffolding',
      position: [5, 0, 0],
      yaw: 0,
      parts: [{ id: 'mesh_bay_1', parent_id: null, shape: 'box', position: [0, 1.1, 0], rotation: [0, 0, 0], size: [2.4, 2.2, 0.05] }],
    },
  ],
};

const scene = new THREE.Scene();
const renderer = { shadowMap: { enabled: false, type: null } };
const models = makeWhiteModels(THREE, world, new Map(), new Map());
for (const m of models) scene.add(m.root);
guideLighting(THREE, renderer, scene, models);

const wsCeil = models[0].nodes.get('ceiling').children[0];
const wsWall = models[0].nodes.get('wall_0_0').children[0];
const wsJamb = models[0].nodes.get('jamb_0').children[0];
const netMesh = models[1].nodes.get('mesh_bay_1').children[0];

const lightingSrc = fs.readFileSync('./movie/web/lighting.js', 'utf8');
const exportCount = (lightingSrc.match(/\bexport\s+function\b/g) ?? []).length;

const sceneSrc = fs.readFileSync('./movie/web/scene.js', 'utf8');
const moodSlice = sceneSrc.slice(sceneSrc.indexOf('const MOOD_PRESETS'), sceneSrc.indexOf('const scene = new THREE.Scene'));
const makeMoodFn = new Function('data', `
  const worldScenesById = new Map((data.world.scenes ?? []).map(s => [s.id, s]));
  ${moodSlice.replace('const worldScenesById = new Map((data.world.scenes ?? []).map(s => [s.id, s]));', '')}
  return inferShotMood;
`);
const inferShotMood = makeMoodFn({
  look: 'Day courtyard transitioning to midnight rain.',
  world: {
    scenes: [{ id: 'yard', description: 'Open stone courtyard.', enclosure: null }],
    entities: [],
  },
});
const shot0Mood = inferShotMood({ scene_id: 'yard', description: 'Bright daytime courtyard wide shot.' }).mood;
const shot1Mood = inferShotMood({ scene_id: 'yard', description: 'Midnight courtyard under streetlamps.' }).mood;
const neutralMood = inferShotMood({ scene_id: 'yard', description: 'Wide shot.' }).mood;

console.log(JSON.stringify({
  wsCeilCast: wsCeil.castShadow,
  wsWallCast: wsWall.castShadow,
  wsJambCast: wsJamb.castShadow,
  netCast: netMesh.castShadow,
  exportCount,
  shot0Mood,
  shot1Mood,
  neutralMood,
}));
"""
        proc = subprocess.run(
            [node, "--input-type=module", "-e", script],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertFalse(data["wsCeilCast"])
        self.assertFalse(data["wsWallCast"])
        self.assertTrue(data["wsJambCast"])
        self.assertFalse(data["netCast"])
        self.assertEqual(data["exportCount"], 1)
        self.assertEqual(data["shot0Mood"], "day")
        self.assertEqual(data["shot1Mood"], "night")
        self.assertEqual(data["neutralMood"], "night")

    def test_screen_guidance_cyclic_parent_guard_and_proxy_quality_ffmpeg_call(self):
        cyc_world = {
            "scenes": [{"id": "s", "description": "s", "enclosure": None}],
            "entities": [
                {
                    "id": "cyc_tower",
                    "scene_id": "s",
                    "kind": "architecture",
                    "structure_type": "tower",
                    "position": [0, 0, 0],
                    "yaw": 0,
                    "size": [2, 3, 2],
                    "parts": [
                        {"id": "p1", "parent_id": "p2", "shape": "box", "position": [0, 1, 0], "rotation": [0, 0, 0], "size": [1, 1, 1]},
                        {"id": "p2", "parent_id": "p1", "shape": "box", "position": [0, 1, 0], "rotation": [0, 0, 0], "size": [1, 1, 1]},
                    ],
                }
            ],
            "connections": [],
        }
        cyc_plan = {
            "duration": 1,
            "shots": [{"start_frame": 0, "scene_id": "s", "description": "Wide", "identity_ids": [], "tracks": [], "camera": [{"frame": 0, "position": [0, 2, 6], "target": [0, 1, 0], "fov": 45}]}],
        }
        with patch("movie.screen_guidance.ffmpeg") as mock_ffmpeg:
            sg = screen_guidance(None, cyc_plan, cyc_world)
            mock_ffmpeg.assert_not_called()
        self.assertEqual(sg["rows"], [])

        import io
        img = Image.new("RGB", (320, 180), "#353535")
        ImageDraw.Draw(img).rectangle((30, 20, 140, 150), fill="#d0d0d0")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        with tempfile.TemporaryDirectory() as tmp:
            open_png = Path(tmp) / "open.png"
            img.save(open_png)
            with patch("movie.proxy_quality.ffmpeg", return_value=buf.getvalue()) as mock_ff:
                res = check_opening_alignment(Path(tmp) / "proxy.mp4", open_png)
                self.assertTrue(res["passed"])
                mock_ff.assert_called_once()
                self.assertEqual(mock_ff.call_args.kwargs, {})

    def test_structural_prop_blocking_and_sightline_occlusion_guard(self):
        from movie.opening_camera import _push_out_of_boxes, _sightline_blocked
        shopfront = {
            "id": "left_shopfront",
            "kind": "prop",
            "scene_id": "alley",
            "position": [-2.1, 0.0, -6.0],
            "yaw": 0.0,
            "size": [1.2, 6.2, 18.0],
            "parts": [
                {"id": "wall_front_pier", "parent_id": None, "shape": "box", "position": [-0.25, 3.0, 4.5], "rotation": [0, 0, 0], "size": [0.5, 6.0, 7.0]},
            ],
        }
        net_prop = {
            "id": "safety_netting",
            "kind": "prop",
            "scene_id": "alley",
            "position": [0.0, 0.0, 0.0],
            "yaw": 0.0,
            "size": [4.0, 2.5, 0.05],
            "parts": [
                {"id": "front_panel", "parent_id": None, "shape": "box", "position": [0, 1.25, 0], "rotation": [0, 0, 0], "size": [4.0, 2.5, 0.03]},
            ],
        }
        self.assertEqual(_blocking_boxes([shopfront, net_prop], include_structural_props=False), [])
        boxes = _blocking_boxes([shopfront, net_prop], include_structural_props=True)
        self.assertEqual(len(boxes), 1)
        outside_eye = [-3.48, 1.044, -1.59]
        target = [[-0.34, 0.594, -0.42]]
        self.assertTrue(_sightline_blocked(outside_eye, target, boxes))
        pushed = _push_out_of_boxes(outside_eye, boxes, target_points=target)
        self.assertTrue(pushed)
        self.assertFalse(_sightline_blocked(pushed[0], target, boxes))
        self.assertGreater(pushed[0][0], -2.1)

        # Central-pillar two-shot with clear actor sightlines is NOT sightline-blocked
        pillar = {
            "id": "center_pier",
            "kind": "prop",
            "scene_id": "hall",
            "position": [0.0, 0.0, 0.0],
            "yaw": 0.0,
            "size": [0.5, 3.0, 0.5],
            "parts": [{"id": "wall_pier", "parent_id": None, "shape": "box", "position": [0, 1.5, 0], "rotation": [0, 0, 0], "size": [0.5, 3.0, 0.5]}],
        }
        p_boxes = _blocking_boxes([pillar], include_structural_props=True)
        self.assertFalse(_sightline_blocked([0.0, 1.4, 2.0], [[-0.8, 1.2, -1.0], [0.8, 1.2, -1.0]], p_boxes))

    def test_building_omits_unevidenced_porch_and_duplicate_windows_and_netting_tree_js(self):
        from movie.bootstrap_agent import _furniture
        boot_building = _furniture("building", [6.0, 6.0, 4.0], 0, 0)
        boot_ids = {p["id"] for p in boot_building}
        self.assertFalse(any(pid.startswith(("sg_porch_", "sg_win_")) for pid in boot_ids))

        house = {
            "id": "main_house", "kind": "architecture", "structure_type": "building", "scene_id": "s",
            "position": [0.0, 0.0, -3.0], "yaw": 0.0, "size": [8.0, 6.0, 4.0], "parts": [],
        }
        door = {
            "id": "front_door", "kind": "architecture", "structure_type": "door", "scene_id": "s",
            "position": [0.0, 0.0, -1.0], "yaw": 0.0, "size": [1.0, 2.2, 0.2], "parts": [],
        }
        win = {
            "id": "window_ul", "kind": "architecture", "structure_type": "window", "scene_id": "s",
            "position": [-2.0, 3.8, -1.0], "yaw": 0.0, "size": [1.0, 1.2, 0.2], "parts": [],
        }
        refined_w = refine_structures({"scenes": [{"id": "s", "enclosure": None}], "entities": [house, door, win], "connections": []}, "high")
        house_ids = {p["id"] for p in refined_w["entities"][0]["parts"]}
        self.assertFalse(any(pid.startswith(("sg_porch_", "sg_entry_steps", "sg_win_", "sg_balcony_")) for pid in house_ids))

        # Netting wrap decomposes *_panel parts and omits sg_deck_*
        net_wrap = {
            "id": "first_floor_green_netting", "kind": "architecture", "scene_id": "s",
            "position": [0, 0, 0], "yaw": 0, "size": [9.06, 2.88, 1.00],
            "parts": [
                {"id": "front_panel", "parent_id": None, "shape": "box", "position": [0, 1.44, 0.5], "rotation": [0, 0, 0], "size": [9.04, 2.88, 0.02]},
                {"id": "left_return_panel", "parent_id": None, "shape": "box", "position": [-4.52, 1.44, 0.0], "rotation": [0, 0, 0], "size": [0.02, 2.88, 0.98]},
            ],
        }
        self.assertEqual(classify_structure(net_wrap), "scaffolding")
        net_high = refine_structure(net_wrap, "high")
        self.assertEqual(refine_structure(net_high, "high"), net_high)
        nh_ids = {p["id"] for p in net_high["parts"]}
        self.assertNotIn("front_panel", nh_ids)
        self.assertNotIn("left_return_panel", nh_ids)
        self.assertFalse(any(pid.startswith(("sg_deck_", "sg_toeboard_")) for pid in nh_ids))
        self.assertIn("front_panel_bar_l", nh_ids)

        # Hanging foliage curtains decompose into slender strands, authored canopy skips sg_canopy_cluster_*,
        # and ground-carpet-without-trunk does not classify as tree
        hanging_tree = {
            "id": "weeping_tree", "kind": "architecture", "structure_type": "tree", "scene_id": "s",
            "position": [0, 0, 0], "yaw": 0, "size": [4.0, 5.0, 4.0],
            "parts": [
                {"id": "trunk", "parent_id": None, "shape": "cylinder", "position": [0, 1.5, 0], "rotation": [0, 0, 0], "size": [0.4, 3.0, 0.4]},
                {"id": "canopy_crown", "parent_id": None, "shape": "dome", "position": [0, 4.0, 0], "rotation": [0, 0, 0], "size": [3.5, 2.0, 3.5]},
                {"id": "fronds_left", "parent_id": None, "shape": "cylinder", "position": [-1.2, 2.2, 0], "rotation": [0, 0, 0], "size": [1.2, 3.0, 1.2]},
            ],
        }
        tree_high = refine_structure(hanging_tree, "high")
        self.assertEqual(refine_structure(tree_high, "high"), tree_high)
        th_ids = {p["id"] for p in tree_high["parts"]}
        self.assertNotIn("fronds_left", th_ids)
        self.assertIn("fronds_left_strand_0", th_ids)
        self.assertFalse(any(pid.startswith(("sg_canopy_cluster_", "sg_crown_tuft_")) for pid in th_ids))

        carpet_entity = {
            "id": "autumn_foliage_and_fallen_leaves", "kind": "architecture", "scene_id": "s",
            "position": [0, 0, 0], "yaw": 0, "size": [4.0, 3.5, 3.0],
            "parts": [
                {"id": "fallen_carpet", "parent_id": None, "shape": "box", "position": [0, 0.03, 0], "rotation": [0, 0, 0], "size": [4.0, 0.06, 3.0]},
                {"id": "canopy_top", "parent_id": None, "shape": "dome", "position": [0.8, 2.5, -0.4], "rotation": [0, 0, 0], "size": [2.2, 1.4, 2.0]},
            ],
        }
        self.assertNotEqual(classify_structure(carpet_entity), "tree")

        node = resolve_node_binary()
        if node:
            js_check = r"""
import * as THREE from './movie/web/vendor/three.module.js';
import { makeWhiteModels } from './movie/web/white-model.js';
const world = {
  entities: [
    {
      id: 'first_floor_green_netting', kind: 'architecture', structure_type: 'scaffolding',
      position: [0, 0, 0], yaw: 0,
      parts: [{ id: 'front_panel', parent_id: null, shape: 'box', position: [0, 1.4, 0], rotation: [0, 0, 0], size: [4.0, 2.8, 0.02] }],
    },
    {
      id: 'courtyard_tree', kind: 'architecture', structure_type: 'tree',
      position: [5, 0, 0], yaw: 0,
      parts: [
        { id: 'trunk', parent_id: null, shape: 'cylinder', position: [0, 1.5, 0], rotation: [0, 0, 0], size: [0.4, 3.0, 0.4] },
        { id: 'canopy_crown', parent_id: null, shape: 'dome', position: [0, 4.0, 0], rotation: [0, 0, 0], size: [3.0, 2.0, 3.0] },
      ],
    },
  ],
};
const models = makeWhiteModels(THREE, world, new Map(), new Map());
const netM = models[0].nodes.get('front_panel').children[0].material;
const trunkM = models[1].nodes.get('trunk').children[0].material;
const canopyM = models[1].nodes.get('canopy_crown').children[0].material;
console.log(JSON.stringify({
  netTrans: netM.transparent === true && netM.opacity < 0.5,
  trunkOpaque: trunkM.transparent === false,
  canopyTrans: canopyM.transparent === true && canopyM.opacity < 0.5,
}));
"""
            proc = subprocess.run([node, "--input-type=module", "-e", js_check], cwd=ROOT, capture_output=True, text=True, check=True)
            out = json.loads(proc.stdout)
            self.assertTrue(out["netTrans"])
            self.assertTrue(out["trunkOpaque"])
            self.assertTrue(out["canopyTrans"])

    def test_hedge_canopy_and_ground_scatter_materials_are_translucent(self):
        node = resolve_node_binary()
        self.assertTrue(node)
        js_check = r"""
import * as THREE from './movie/web/vendor/three.module.js';
import { makeWhiteModels } from './movie/web/white-model.js';
const world = {
  entities: [
    {
      id: 'left_trees', kind: 'architecture', structure_type: 'tree',
      position: [0, 0, 0], yaw: 0,
      parts: [
        { id: 'trunk', parent_id: null, shape: 'cylinder', position: [0, 1.0, 0], rotation: [0, 0, 0], size: [0.3, 2.0, 0.3] },
        { id: 'hedge_base', parent_id: null, shape: 'box', position: [0, 0.65, 0], rotation: [0, 0, 0], size: [2.2, 1.3, 3.4] },
      ],
    },
    {
      id: 'autumn_foliage', kind: 'architecture', structure_type: 'custom_structure',
      position: [3, 0, 0], yaw: 0,
      parts: [
        { id: 'leaf_carpet', parent_id: null, shape: 'box', position: [0, 0.04, 0], rotation: [0, 0, 0], size: [3.0, 0.08, 3.0] },
      ],
    },
  ],
};
const models = makeWhiteModels(THREE, world, new Map(), new Map());
const hedgeMesh = models[0].nodes.get('hedge_base').children[0];
const scatterMesh = models[1].nodes.get('leaf_carpet').children[0];
console.log(JSON.stringify({
  hedgeTrans: hedgeMesh.material.transparent === true && hedgeMesh.material.opacity < 0.5,
  scatterTrans: scatterMesh.material.transparent === true && scatterMesh.material.opacity <= 0.25,
  scatterEdges: scatterMesh.children.length,
}));
"""
        proc = subprocess.run([node, "--input-type=module", "-e", js_check], cwd=ROOT, capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout)
        self.assertTrue(out["hedgeTrans"])
        self.assertTrue(out["scatterTrans"])
        self.assertEqual(out["scatterEdges"], 0)


if __name__ == "__main__":
    unittest.main()
