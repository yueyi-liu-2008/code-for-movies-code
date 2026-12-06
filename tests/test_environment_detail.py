import copy
import json
import math
import subprocess
import unittest
from pathlib import Path

from movie.agent import _validate
from movie.bootstrap_agent import SHAPES, _furniture
from movie.environment_detail import refine_environment
from movie.extend_agent import _arcade, _opened
from movie.node_runtime import resolve_node_binary
from movie.pipeline import overlay

ROOT = Path(__file__).resolve().parents[1]


def by_id(parts):
    return {p["id"]: p for p in parts}


class EnvironmentDetailTests(unittest.TestCase):
    def test_old_lamp_migrates_once_without_replacing_edited_parts(self):
        enriched = _furniture("lamp", [0.35, 0.42, 0.32], 0, 0)
        old = {
            "id": "desk_fixture",
            "yaw": 0.14,
            "color": "#f03741",
            "parts": copy.deepcopy(enriched[:4]),
        }
        old["parts"][2]["rotation"][0] = 0.9
        original = copy.deepcopy(old)
        updated = refine_environment(old)
        self.assertEqual(old, original)
        self.assertEqual(updated["parts"][:4], original["parts"])
        self.assertIs(refine_environment(updated), updated)
        nodes = by_id(updated["parts"])
        self.assertEqual(nodes["shade_profile"]["parent_id"], "shade")
        self.assertEqual(nodes["shade_profile"]["shape"], "dome")
        self.assertEqual(nodes["shade"]["shape"], "cone")
        # The old cone is enclosed rather than sharing an end cap with the new profile.
        dome, shade = nodes["shade_profile"], nodes["shade"]
        self.assertLess(dome["position"][1] - dome["size"][1] / 2, -shade["size"][1] / 2)
        self.assertGreater(dome["position"][1] + dome["size"][1] / 2, shade["size"][1] / 2)
        custom = copy.deepcopy(old)
        custom["parts"][-1]["size"][1] *= 0.65
        self.assertIs(refine_environment(custom), custom)

    def test_single_operable_leaf_and_drawer_hardware(self):
        parts = _furniture("door", [0.9, 2.1, 0.09], 0, 0)
        door = {
            "id": "door",
            "kind": "architecture",
            "yaw": 0,
            "scene_id": "r",
            "position": [0, 0, 0],
            "size": [0.9, 2.1, 0.09],
            "parts": parts,
        }
        opened = _opened(door)
        self.assertEqual([x["id"] for x in opened["parts"]], ["leaf"])
        moved = overlay({"scenes": [], "entities": [door]}, {"scenes": [], "entities": [opened]})[
            "entities"
        ][0]
        self.assertEqual(len(parts), len(moved["parts"]))
        self.assertAlmostEqual(by_id(moved["parts"])["leaf"]["rotation"][1], math.pi / 2)
        self.assertTrue(
            all(
                by_id(moved["parts"])[s]["parent_id"] == "leaf"
                for s in ["handle", "handle_backplate", "hinge_knuckle_0", "hinge_knuckle_1"]
            )
        )
        cabinet = by_id(_furniture("cabinet", [2.5, 1, 0.48], 3, 2))
        for row in range(2):
            for col in range(3):
                drawer = f"drawer_{row}_{col}"
                self.assertEqual(cabinet[f"pull_{drawer}_plate"]["parent_id"], f"pull_{drawer}")
                self.assertEqual(cabinet[f"pull_{drawer}"]["parent_id"], drawer)

    def test_arcade_detail_stays_above_heads_and_travels_with_authored_columns(self):
        shell = {"size": [5, 2.8, 2], "parts": []}
        _arcade(shell, "z-")
        parts = by_id(shell["parts"])
        for part in shell["parts"]:
            if part["id"].startswith("roof_tie_"):
                roof = parts[part["parent_id"]]
                self.assertGreater(roof["position"][1] + part["position"][1] - part["size"][1] / 2, 2.3)
        self.assertIs(refine_environment(shell), shell)
        original = {"parts": copy.deepcopy([x for x in shell["parts"] if x["parent_id"] is None])}
        by_id(original["parts"])["outer_pillar_2"]["position"][2] += 0.5
        self.assertIs(refine_environment(original), original)

    def test_dome_renders_with_centered_bounds_and_matches_all_decoders(self):
        defs = json.loads((ROOT / "movie/schemas/common.json").read_text())["$defs"]
        _validate("dome", defs["part"]["properties"]["shape"], defs)
        self.assertIn("dome", SHAPES)
        # Use the actual Three.js mesh to measure the world-space extents for a non-uniform shade.
        rc = subprocess.run(
            [
                resolve_node_binary() or "node",
                "--input-type=module",
                "-e",
                """
        import * as THREE from './movie/web/vendor/three.module.js';
        import {makeWhiteModels} from './movie/web/white-model.js';
        const part={id:'shade',parent_id:null,shape:'dome',position:[0,0,0],rotation:[0,0,0],size:[2,3,4]};
        const world={entities:[{id:'l',kind:'prop',position:[0,0,0],yaw:0,parts:[part]}]};
        const [{root}]=makeWhiteModels(THREE,world);root.updateMatrixWorld(true);
        const b=new THREE.Box3().setFromObject(root);
        console.log(JSON.stringify([b.min.toArray(),b.max.toArray()]));
        """,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        bounds = json.loads(rc.stdout)
        for point, want in zip(bounds, ([-1, -1.5, -2], [1, 1.5, 2])):
            for coordinate, expected in zip(point, want):
                self.assertAlmostEqual(coordinate, expected)
