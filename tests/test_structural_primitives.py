import copy
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from movie.agent import _validate
from movie.bootstrap_agent import SHAPES, expand, part_shape
from movie.extend_agent import _compile
from movie.geometry import PROXY_VERSION
from movie.node_runtime import resolve_node_binary
from movie.pipeline import EMPTY_WORLD, InvalidModelData, overlay, valid_world
from movie.viewer import export_world_viewer
from movie.visual_verdict import expand as verdict_expand

ROOT = Path(__file__).resolve().parents[1]


class StructuralPrimitivesTests(unittest.TestCase):
    def test_proxy_version_and_common_schema_support_new_primitives(self):
        self.assertGreaterEqual(PROXY_VERSION, 10)
        common = json.loads((ROOT / "movie/schemas/common.json").read_text(encoding="utf-8"))
        defs = common["$defs"]
        part_rule = defs["part"]
        base_part = {
            "id": "roof",
            "parent_id": None,
            "shape": "box",
            "position": [0, 1, 0],
            "rotation": [0, 0, 0],
            "size": [4, 2, 4],
        }
        for shape in (
            "gable",
            "wedge",
            "hip",
            "arch",
            {"arch_span": {"axis": "x", "rise": 0.45, "thickness": 0.18, "segments": 12}},
            {"arch_span": {"axis": "z", "rise": 0.5, "thickness": 0.15, "segments": 8}},
            {"stairs": {"axis": "z+", "steps": 6}},
            {"stairs": {"axis": "x-", "steps": 4}},
        ):
            _validate({**base_part, "shape": shape}, part_rule, defs)

        for bad_shape in (
            "pyramid_unknown",
            {"arch_span": {"axis": "y", "rise": 0.45, "thickness": 0.18, "segments": 12}},
            {"stairs": {"axis": "y+", "steps": 6}},
        ):
            with self.assertRaises(ValueError):
                _validate({**base_part, "shape": bad_shape}, part_rule, defs)

    def test_bootstrap_and_extend_decode_new_primitives_and_13col_rotations(self):
        for token in ("gable", "wedge", "hip", "arch"):
            self.assertIn(token, SHAPES)
            self.assertEqual(part_shape(token), token)
        self.assertEqual(part_shape("gable_roof"), "gable")
        self.assertEqual(part_shape("hip_roof"), "hip")
        self.assertEqual(part_shape("stairs:z+:8"), {"stairs": {"axis": "z+", "steps": 8}})
        self.assertEqual(
            part_shape("arch_span:z,40,15,10"),
            {"arch_span": {"axis": "z", "rise": 0.4, "thickness": 0.15, "segments": 10}},
        )
        for bad in ("stairs:y+,6", "stairs:z+,1", "arch_span:x,0,15,10", "arch_span:x,40,60,10"):
            with self.assertRaises(InvalidModelData):
                part_shape(bad)

        draft = {
            "regions": [{"id": "yard", "kind": "ground", "x_cm": 0, "floor_y_cm": 0, "z_cm": 0, "width_cm": 800, "height_cm": 300, "depth_cm": 800}],
            "links": [],
            "openings": [],
            "description": "Courtyard.",
            "assets": [["pavilion_1", "yard", "custom", 0, 0, 0, 400, 300, 400, 0, 0, 0]],
            "parts": [
                ["pavilion_1", "base", "", "box", 0, 100, 0, 300, 200, 300],
                ["pavilion_1", "roof", "base", "gable", 0, 160, 0, 320, 120, 320, 0, 90, 0],
                ["pavilion_1", "steps", "", "stairs:z+,5", 0, 25, 180, 120, 50, 80],
            ],
        }
        setup = _compile(draft, {"world": EMPTY_WORLD, "identities": [], "segment": {"shots": [{"scene_id": "yard"}]}})
        pav = next(e for e in setup["entities"] if e["id"] == "pavilion_1")
        parts = {p["id"]: p for p in pav["parts"]}
        self.assertEqual(parts["roof"]["shape"], "gable")
        self.assertAlmostEqual(parts["roof"]["rotation"][1], 1.57079632679, places=5)
        self.assertEqual(parts["steps"]["shape"], {"stairs": {"axis": "z+", "steps": 5}})

    def test_valid_world_and_visual_verdict_validate_new_shapes_and_limits(self):
        base_part = {
            "id": "p0",
            "parent_id": None,
            "shape": "arch",
            "position": [0, 1, 0],
            "rotation": [0, 0, 0],
            "size": [2, 2, 1],
        }
        world = {
            "scenes": [{"id": "s1", "description": "Scene", "enclosure": None}],
            "granularity": "high",
            "entities": [
                {
                    "id": "b1",
                    "scene_id": "s1",
                    "label": "Gate",
                    "kind": "architecture",
                    "structure_type": "building",
                    "granularity": "high",
                    "position": [0, 0, 0],
                    "yaw": 0,
                    "size": [2, 2, 1],
                    "parts": [
                        base_part,
                        {**base_part, "id": "p1", "shape": {"arch_span": {"axis": "x", "rise": 0.45, "thickness": 0.18, "segments": 12}}},
                        {**base_part, "id": "p2", "shape": {"stairs": {"axis": "z+", "steps": 4}}},
                    ],
                }
            ],
            "connections": [],
        }
        valid_world(world, strict_pure=True)

        bad_world = copy.deepcopy(world)
        bad_world["granularity"] = "ultra"
        with self.assertRaises(InvalidModelData):
            valid_world(bad_world, strict_pure=True)

        too_many = copy.deepcopy(world)
        too_many["entities"][0]["parts"] = [{**base_part, "id": f"p{i}"} for i in range(257)]
        with self.assertRaises(InvalidModelData):
            valid_world(too_many, strict_pure=True)

        bad_shape = copy.deepcopy(world)
        bad_shape["entities"][0]["parts"][0]["shape"] = {"stairs": {"axis": "y+", "steps": 4}}
        with self.assertRaises(InvalidModelData):
            valid_world(bad_shape, strict_pure=True)

        # visual_verdict supports new structural shapes from SHAPES
        ctx = {
            "world": world,
            "evidence": {"sampled_frames": [0]},
            "plan": {"shots": [{"start_frame": 0, "scene_id": "s1", "description": "Shot", "tracks": []}]},
        }
        res = verdict_expand(
            {
                "cuts": [],
                "at": [],
                "fix": [],
                "fact": "Gate stands steady.",
                "diff": [],
                "extra": [["part", 0, 0, "roof_cap", "gable", 0, 2.2, 0, 1.5, 0.8, 1.5]],
            },
            ctx,
        )
        added_parts = {p["id"]: p for u in res["entity_updates"] for p in u["entity"]["parts"]}
        self.assertEqual(added_parts["roof_cap"]["shape"], "gable")

        # overlay preserves structure_type and granularity
        merged = overlay(world, {"scenes": [], "entities": [{**world["entities"][0], "parts": [base_part]}]})
        merged_ent = merged["entities"][0]
        self.assertEqual(merged_ent["structure_type"], "building")
        self.assertEqual(merged_ent["granularity"], "high")

    def test_threejs_primitives_bounds_normals_watertight_edges_and_scenery_shading(self):
        node = resolve_node_binary()
        if not node:
            self.skipTest("Node.js is required for Three.js white-model geometry checks")
        script = r"""
import * as THREE from './movie/web/vendor/three.module.js';
import { makeWhiteModels } from './movie/web/white-model.js';

const testShapes = [
  'gable',
  'wedge',
  'hip',
  'arch',
  { arch_span: { axis: 'x', rise: 0.45, thickness: 0.18, segments: 12 } },
  { arch_span: { axis: 'z', rise: 0.5, thickness: 0.16, segments: 9 } },
  { stairs: { axis: 'z+', steps: 6 } },
  { stairs: { axis: 'z-', steps: 4 } },
  { stairs: { axis: 'x+', steps: 5 } },
  { stairs: { axis: 'x-', steps: 7 } },
];

function signedVolume(geometry) {
  const pos = geometry.attributes.position;
  const idx = geometry.index;
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), cross = new THREE.Vector3();
  let vol = 0;
  const count = idx ? idx.count : pos.count;
  for (let i = 0; i < count; i += 3) {
    const ia = idx ? idx.getX(i) : i;
    const ib = idx ? idx.getX(i + 1) : i + 1;
    const ic = idx ? idx.getX(i + 2) : i + 2;
    a.fromBufferAttribute(pos, ia);
    b.fromBufferAttribute(pos, ib);
    c.fromBufferAttribute(pos, ic);
    cross.crossVectors(b, c);
    vol += a.dot(cross) / 6.0;
  }
  return vol;
}

const entities = testShapes.map((shape, i) => ({
  id: 's' + i,
  kind: 'architecture',
  label: 'wood timber rubber',
  structure_type: 'building',
  position: [0, 0, 0],
  yaw: 0,
  parts: [{ id: 'part_' + i, parent_id: null, shape, position: [0, 0, 0], rotation: [0, 0, 0], size: [2, 3, 4] }],
}));

// Also check label-independence & edge placement on box + tinted prop + person
entities.push(
  {
    id: 'wall_box',
    kind: 'architecture',
    label: 'wood timber rubber',
    structure_type: 'building',
    position: [0, 0, 0],
    yaw: 0,
    parts: [{ id: 'sg_wall_main', parent_id: null, shape: 'box', position: [0, 0, 0], rotation: [0, 0, 0], size: [2, 3, 4] }],
  },
  {
    id: 'tinted_prop',
    kind: 'prop',
    label: 'Prop',
    position: [5, 0, 0],
    yaw: 0,
    parts: [{ id: 'body', parent_id: null, shape: 'box', position: [0, 0.5, 0], rotation: [0, 0, 0], size: [0.5, 1, 0.5] }],
  },
  {
    id: 'actor',
    kind: 'person',
    label: 'Actor',
    position: [7, 0, 0],
    yaw: 0,
    parts: [{ id: 'chest', parent_id: null, shape: 'box', position: [0, 1, 0], rotation: [0, 0, 0], size: [0.4, 0.6, 0.3] }],
  }
);

const idMap = new Map([['tinted_prop', '#e03460'], ['actor', '#338bed']]);
const models = makeWhiteModels(THREE, { entities }, new Map(), idMap);

const results = [];
for (let i = 0; i < testShapes.length; i++) {
  const m = models[i];
  m.root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(m.root);
  const group = m.nodes.get('part_' + i);
  const mesh = group.children[0];
  const n = mesh.geometry.attributes.normal;
  let badNormals = 0;
  for (let k = 0; k < n.count; k++) {
    const len = Math.hypot(n.getX(k), n.getY(k), n.getZ(k));
    if (!Number.isFinite(len) || Math.abs(len - 1) > 1e-4) badNormals++;
  }
  const edgeChildren = mesh.children.filter(c => c.isLineSegments);
  results.push({
    min: box.min.toArray(),
    max: box.max.toArray(),
    badNormals,
    vol: signedVolume(mesh.geometry),
    groupChildren: group.children.length,
    isMeshFirst: group.children[0] === mesh,
    hasNonRayEdge: edgeChildren.length === 1 && edgeChildren[0].userData.nonRay === true,
  });
}

const wallMesh = models[testShapes.length].nodes.get('sg_wall_main').children[0];
const hsl = {};
wallMesh.material.color.getHSL(hsl);
const tintedMesh = models[testShapes.length + 1].nodes.get('body').children[0];
const actorMesh = models[testShapes.length + 2].nodes.get('chest').children[0];

console.log(JSON.stringify({
  results,
  wallHex: wallMesh.material.color.getHexString(),
  wallSat: hsl.s,
  wallEdgeCount: wallMesh.children.filter(c => c.isLineSegments).length,
  tintedEdgeCount: tintedMesh.children.filter(c => c.isLineSegments).length,
  actorEdgeCount: actorMesh.children.filter(c => c.isLineSegments).length,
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
        for row in data["results"]:
            for actual, expected in zip(row["min"], [-1.0, -1.5, -2.0]):
                self.assertAlmostEqual(actual, expected, places=7)
            for actual, expected in zip(row["max"], [1.0, 1.5, 2.0]):
                self.assertAlmostEqual(actual, expected, places=7)
            self.assertEqual(row["badNormals"], 0)
            self.assertGreater(row["vol"], 0.05)
            self.assertEqual(row["groupChildren"], 1)
            self.assertTrue(row["isMeshFirst"])
            self.assertTrue(row["hasNonRayEdge"])

        # Label 'wood timber rubber' must NOT tint wall_box to timber/rubber
        self.assertEqual(data["wallHex"], "dad8d1")
        self.assertLess(data["wallSat"], 0.1)
        self.assertEqual(data["wallEdgeCount"], 1)
        self.assertEqual(data["tintedEdgeCount"], 1)
        self.assertEqual(data["actorEdgeCount"], 1)

    def test_white_model_js_single_export_and_viewer_bundling(self):
        js_text = (ROOT / "movie/web/white-model.js").read_text(encoding="utf-8")
        self.assertEqual(js_text.count("export function"), 1)
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            world = {
                "scenes": [{"id": "s1", "description": "Scene", "enclosure": None}],
                "entities": [
                    {
                        "id": "b1",
                        "scene_id": "s1",
                        "label": "Hall",
                        "kind": "architecture",
                        "structure_type": "building",
                        "granularity": "low",
                        "position": [0, 0, 0],
                        "yaw": 0,
                        "size": [4, 3, 4],
                        "parts": [
                            {"id": "mass", "parent_id": None, "shape": "box", "position": [0, 1, 0], "rotation": [0, 0, 0], "size": [4, 2, 4]},
                            {"id": "roof", "parent_id": None, "shape": "gable", "position": [0, 2.5, 0], "rotation": [0, 0, 0], "size": [4.2, 1, 4.2]},
                        ],
                    }
                ],
                "connections": [],
            }
            out_html = export_world_viewer(run_dir, Path(tmp) / "viewer.html", world=world, appearance={"version": 1, "identities": {}})
            html = out_html.read_text(encoding="utf-8")
            self.assertIn("EdgesGeometry", html)
            self.assertIn("LineBasicMaterial", html)
            self.assertIn("LineSegments", html)


if __name__ == "__main__":
    unittest.main()
