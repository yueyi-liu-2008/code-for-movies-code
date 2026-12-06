import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from movie.bootstrap_agent import _furniture
from movie.pipeline import read, valid_world, write
from movie.rebuild_delta import _blocked, _blocking_boxes
from movie.structure_geometry import (
    MAX_PARTS_PER_ENTITY,
    classify_structure,
    normalize_granularity,
    refine_structure,
    refine_structures,
    structural_part_budget,
)
from movie.subject_geometry import _basis, _rotate
from movie.vehicle_geometry import _is_passenger, vehicle_parts

ROOT = Path(__file__).resolve().parents[1]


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


def _entity(eid, kind, stype=None, size=(4.0, 3.0, 4.0), parts=(), sid="s1"):
    ent = {
        "id": eid,
        "scene_id": sid,
        "label": eid.replace("_", " "),
        "kind": kind,
        "position": [0.0, 0.0, 0.0],
        "yaw": 0.0,
        "size": list(size),
        "parts": list(parts),
    }
    if stype is not None:
        ent["structure_type"] = stype
    return ent


class StructureGeometryTests(unittest.TestCase):
    def test_normalize_granularity_and_budget_clamping(self):
        self.assertEqual(normalize_granularity(None), "medium")
        self.assertEqual(normalize_granularity("LOW"), "low")
        self.assertEqual(normalize_granularity(" medium "), "medium")
        self.assertEqual(normalize_granularity("HiGh"), "high")
        self.assertEqual(normalize_granularity(1), "low")
        self.assertEqual(normalize_granularity(2), "medium")
        self.assertEqual(normalize_granularity(3), "high")
        self.assertEqual(normalize_granularity(-5), "low")
        self.assertEqual(normalize_granularity(99), "high")
        self.assertEqual(normalize_granularity("-5"), "low")
        self.assertEqual(normalize_granularity("99"), "high")

        for bad in ("ultra", True, False, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                normalize_granularity(bad)

        self.assertEqual(structural_part_budget("low"), 16)
        self.assertEqual(structural_part_budget("medium"), 48)
        self.assertEqual(structural_part_budget("high"), 160)
        self.assertLessEqual(structural_part_budget("high"), MAX_PARTS_PER_ENTITY)

    def test_all_six_families_granularity_scaling_and_idempotency(self):
        from movie.bootstrap_agent import _furniture

        enclosure_parts = [
            {"id": "floor", "parent_id": None, "shape": "box", "position": [0, -0.05, 0], "rotation": [0, 0, 0], "size": [5, 0.1, 4]},
            {"id": "ceiling", "parent_id": None, "shape": "box", "position": [0, 2.85, 0], "rotation": [0, 0, 0], "size": [5, 0.1, 4]},
            {"id": "wall_0_0", "parent_id": None, "shape": "box", "position": [0, 1.4, -2], "rotation": [0, 0, 0], "size": [5, 2.8, 0.1]},
            {"id": "wall_1_0", "parent_id": None, "shape": "box", "position": [0, 1.4, 2], "rotation": [0, 0, 0], "size": [5, 2.8, 0.1]},
            {"id": "wall_2_0", "parent_id": None, "shape": "box", "position": [-2.5, 1.4, 0], "rotation": [0, 0, 0], "size": [0.1, 2.8, 4]},
            {"id": "wall_3_0", "parent_id": None, "shape": "box", "position": [2.5, 1.4, 0], "rotation": [0, 0, 0], "size": [0.1, 2.8, 4]},
        ]
        enc = {
            "floor": [{"entity_id": "room_shell", "part_id": "floor"}],
            "ceiling": [{"entity_id": "room_shell", "part_id": "ceiling"}],
            "walls": [[{"entity_id": "room_shell", "part_id": f"wall_{i}_0"}] for i in range(4)],
        }
        world = {
            "scenes": [
                {"id": "s1", "description": "Scene 1", "enclosure": None},
                {"id": "s2", "description": "Scene 2", "enclosure": enc},
            ],
            "entities": [
                _entity("house_1", "architecture", "timber_building", (6.0, 5.8, 4.5)),
                _entity("bridge_1", "architecture", "arch_bridge", (10.0, 2.6, 3.0)),
                _entity("truss_1", "architecture", "truss_bridge", (12.0, 3.2, 3.2)),
                _entity("room_shell", "architecture", "room_enclosure", (5.0, 2.8, 4.0), enclosure_parts, sid="s2"),
                _entity("car_1", "prop", "car", (1.84, 1.34, 4.21), _furniture("car", [1.84, 1.34, 4.21], 0, 0)),
                _entity("truck_1", "prop", "truck", (2.3, 2.7, 6.2)),
                _entity("boat_1", "prop", "boat", (2.4, 1.8, 6.5)),
                _entity("train_1", "prop", "train", (2.8, 3.4, 9.0)),
                _entity("cart_1", "prop", "cart", (1.3, 1.1, 2.1)),
                _entity("yard_1", "architecture", "courtyard_terrain", (10.0, 0.8, 10.0)),
                _entity("canal_1", "architecture", "canal_bank", (10.0, 1.2, 12.0)),
                _entity("hill_1", "architecture", "hillside", (12.0, 2.0, 12.0)),
                _entity("road_1", "architecture", "road_terrain", (16.0, 0.6, 8.0)),
                _entity("lantern_1", "prop", "lantern", (0.25, 0.38, 0.25)),
                _entity("crate_1", "prop", "crate", (0.6, 0.5, 0.5)),
                _entity("actor_1", "person", "humanoid", (0.45, 1.70, 0.32), _furniture("person", [0.45, 1.70, 0.32], 30, 45)),
                _entity("custom_box", "prop", None, (0.2, 0.15, 0.15), [
                    {"id": "body", "parent_id": None, "shape": "box", "position": [0, 0.05, 0], "rotation": [0, 0, 0], "size": [0.2, 0.1, 0.15]},
                    {"id": "lid", "parent_id": "body", "shape": "box", "position": [0, 0.06, 0], "rotation": [0, 0, 0], "size": [0.2, 0.02, 0.15]},
                    {"id": "seam", "parent_id": "lid", "shape": "box", "position": [0, 0.01, 0], "rotation": [0, 0, 0], "size": [0.05, 0.01, 0.02]},
                ]),
            ],
            "connections": [
                {"id": "s1__s2", "from_scene": "s1", "to_scene": "s2", "kind": "offscreen_route", "position": None, "anchor_entity_id": None, "description": "path"}
            ],
        }

        low = refine_structures(world, "low")
        med = refine_structures(world, "medium")
        high = refine_structures(world, "high")

        for g, refined in (("low", low), ("medium", med), ("high", high)):
            valid_world(refined, connected=True, strict_pure=True)
            # Strict idempotency
            self.assertEqual(refine_structures(refined, g), refined)
            for ent in refined["entities"]:
                self.assertTrue(1 <= len(ent["parts"]) <= MAX_PARTS_PER_ENTITY, ent["id"])

        low_by = {e["id"]: e for e in low["entities"]}
        med_by = {e["id"]: e for e in med["entities"]}
        high_by = {e["id"]: e for e in high["entities"]}

        # Every typed family scales strictly upward from low -> high
        for eid in (
            "house_1", "bridge_1", "truss_1", "room_shell", "car_1", "truck_1", "boat_1",
            "train_1", "cart_1", "yard_1", "canal_1", "hill_1", "road_1", "lantern_1", "crate_1", "actor_1",
        ):
            self.assertGreater(len(high_by[eid]["parts"]), len(low_by[eid]["parts"]), eid)
            self.assertGreaterEqual(len(med_by[eid]["parts"]), len(low_by[eid]["parts"]), eid)

        # Buildings & bridges >= 4 parts even at low
        for eid in ("house_1", "bridge_1", "truss_1"):
            self.assertGreaterEqual(len(low_by[eid]["parts"]), 4, eid)

        # Terrain IDs must never contain "wall"
        for eid in ("yard_1", "canal_1", "hill_1", "road_1"):
            for p in high_by[eid]["parts"]:
                self.assertNotIn("wall", p["id"].lower())

        # Person retains hand-contact.js hierarchy at all granularities
        for refined_actor in (low_by["actor_1"], med_by["actor_1"], high_by["actor_1"]):
            aparts = {p["id"]: p for p in refined_actor["parts"]}
            for side in ("left", "right"):
                self.assertEqual(aparts[f"forearm_{side}"]["parent_id"], f"upper_arm_{side}")
                self.assertEqual(aparts[f"hand_{side}"]["parent_id"], f"forearm_{side}")

        # Untyped custom_box remains untouched
        self.assertEqual([p["id"] for p in high_by["custom_box"]["parts"]], ["body", "lid", "seam"])

    def test_prose_independence_and_no_prompt_name_in_vehicle_classifier(self):
        w1 = {
            "scenes": [{"id": "s1", "description": "Sunny alpine stone bridge over river.", "enclosure": None}],
            "entities": [
                _entity("b1", "architecture", "bridge", (9.0, 2.4, 3.0)),
                _entity("b2", "architecture", "timber_building", (5.0, 4.0, 4.0)),
            ],
            "connections": [],
        }
        w2 = copy.deepcopy(w1)
        w2["scenes"][0]["description"] = "Dark neon cyber alley with rain puddles and velvet curtains."
        self.assertEqual(
            refine_structures(w1, "high")["entities"],
            refine_structures(w2, "high")["entities"],
        )

        # _is_passenger must ignore prompt_name and must classify truck as non-passenger
        truck_like = {
            "id": "haul_unit",
            "kind": "prop",
            "label": "Haul Unit",
            "prompt_name": "sports car coupe",
            "size": [2.2, 2.5, 6.0],
            "parts": [{"id": "body", "parent_id": None, "shape": "box", "position": [0, 1, 0], "rotation": [0, 0, 0], "size": [2.2, 1.5, 6.0]}],
        }
        self.assertFalse(_is_passenger(truck_like))
        typed_truck = {**truck_like, "structure_type": "truck"}
        self.assertFalse(_is_passenger(typed_truck))
        self.assertEqual(classify_structure(typed_truck), "truck")

    def test_blocking_boxes_supports_tilted_parts_glazing_and_arch_voids(self):
        arch_ent = _entity(
            "gate",
            "architecture",
            "building",
            (4.0, 3.0, 1.0),
            parts=[
                {"id": "arch_portal", "parent_id": None, "shape": "arch", "position": [0, 1.5, 0], "rotation": [0, 0, 0], "size": [4.0, 3.0, 1.0]},
                {"id": "glass_pane", "parent_id": None, "shape": "box", "position": [0, 1.5, 0], "rotation": [0, 0, 0], "size": [1.5, 1.5, 0.02]},
            ],
        )
        boxes = _blocking_boxes([arch_ent])
        # Central archway opening is passable
        self.assertFalse(_blocked([0, 1.0, 2.0], [0, 1.0, -2.0], boxes))
        # Left & right arch piers block rays
        self.assertTrue(_blocked([-1.65, 1.0, 2.0], [-1.65, 1.0, -2.0], boxes))
        self.assertTrue(_blocked([1.65, 1.0, 2.0], [1.65, 1.0, -2.0], boxes))

        # Tilted wedge blocks ray in its world footprint
        wedge_ent = _entity(
            "ramp_block",
            "architecture",
            "terrain",
            (2.0, 2.0, 2.0),
            parts=[
                {"id": "ramp", "parent_id": None, "shape": "wedge", "position": [0, 1.0, 0], "rotation": [math.pi / 4, 0, 0], "size": [2.0, 2.0, 2.0]},
            ],
        )
        wedge_boxes = _blocking_boxes([wedge_ent])
        self.assertTrue(_blocked([0, 1.0, 3.0], [0, 1.0, -3.0], wedge_boxes))

        # arch_span keeps span center open
        span_ent = _entity(
            "span_gate",
            "architecture",
            "bridge",
            (6.0, 3.0, 1.5),
            parts=[
                {"id": "rib", "parent_id": None, "shape": {"arch_span": {"axis": "x", "rise": 0.45, "thickness": 0.18, "segments": 12}}, "position": [0, 1.5, 0], "rotation": [0, 0, 0], "size": [6.0, 3.0, 1.5]},
            ],
        )
        span_boxes = _blocking_boxes([span_ent])
        self.assertFalse(_blocked([0, 1.0, 2.0], [0, 1.0, -2.0], span_boxes))

    def test_cli_granularity_flag_on_run_and_refine_world(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Invalid granularity rejected cleanly on run
            proc_bad = _run_cli("run", "A story.", "--granularity", "ultra", "--output", str(tmp_path / "bad_run"))
            self.assertEqual(proc_bad.returncode, 1)
            self.assertNotIn("Traceback", proc_bad.stderr)

            # 2. refine-world --granularity -5 clamps cleanly to low, ultra exits 1 cleanly
            src = tmp_path / "src"
            src.mkdir()
            write(src / "world.json", {
                "scenes": [{"id": "s1", "description": "Yard", "enclosure": None}],
                "entities": [_entity("bridge_01", "architecture", "bridge", (8.0, 2.2, 2.6))],
                "connections": [],
            })
            write(src / "appearance.json", {"version": 1, "identities": {}})
            proc_clamp = _run_cli("refine-world", str(src), "--granularity", "-5", "--output", str(tmp_path / "clamped"))
            self.assertEqual(proc_clamp.returncode, 0, proc_clamp.stderr)
            clamped_world = read(tmp_path / "clamped" / "world.json")
            self.assertEqual(clamped_world["granularity"], "low")
            self.assertEqual(clamped_world["entities"][0]["granularity"], "low")

            proc_ultra = _run_cli("refine-world", str(src), "--granularity", "ultra", "--output", str(tmp_path / "ultra"))
            self.assertEqual(proc_ultra.returncode, 1)
            self.assertNotIn("Traceback", proc_ultra.stderr)

    def test_bridge_ramp_curb_and_wingwall_wedges_face_deck_center(self):
        for eid, size, along_x in (
            ("br_arch_x", (10.0, 2.6, 3.0), True),
            ("br_beam_z", (3.0, 2.4, 10.0), False),
        ):
            refined = refine_structure(_entity(eid, "architecture", "arch_bridge", size), "high")
            parts = {p["id"]: p for p in refined["parts"]}
            for pid in (
                "sg_ramp_l", "sg_ramp_r",
                "sg_ramp_curb_l_0", "sg_ramp_curb_l_1",
                "sg_ramp_curb_r_0", "sg_ramp_curb_r_1",
                "sg_wingwall_l_0", "sg_wingwall_l_1",
                "sg_wingwall_r_0", "sg_wingwall_r_1",
            ):
                p = parts[pid]
                high_dir = _rotate(_basis(p["rotation"]), [0.0, 0.0, 1.0])
                axis_val = p["position"][0 if along_x else 2]
                to_center = [-math.copysign(1.0, axis_val), 0.0, 0.0] if along_x else [0.0, 0.0, -math.copysign(1.0, axis_val)]
                dot = sum(a * b for a, b in zip(high_dir, to_center))
                self.assertAlmostEqual(dot, 1.0, places=6, msg=f"{eid}:{pid}")

    def test_truck_and_van_wheel_hubs_outward_and_windshield_slopes_toward_cab(self):
        for stype in ("truck", "van"):
            for size, along_x in (((2.3, 2.7, 6.2), False), ((6.2, 2.7, 2.3), True)):
                refined = refine_structure(_entity(f"v_{stype}", "prop", stype, size), "high")
                parts = {p["id"]: p for p in refined["parts"]}
                front_dir = [1.0, 0.0, 0.0] if along_x else [0.0, 0.0, 1.0]
                ws = parts["cab_windshield"]
                high_dir = _rotate(_basis(ws["rotation"]), [0.0, 0.0, 1.0])
                dot = sum(a * b for a, b in zip(high_dir, front_dir))
                self.assertAlmostEqual(dot, -1.0, places=6, msg=f"{stype}:{along_x}")

                for side in ("left", "right"):
                    for end in ("rear", "front"):
                        wheel = parts[f"wheel_{side}_{end}"]
                        hub = parts[f"wheel_{side}_{end}_hub"]
                        hub_world_off = _rotate(_basis(wheel["rotation"]), hub["position"])
                        lat_idx = 2 if along_x else 0
                        outward_dot = hub_world_off[lat_idx] * math.copysign(1.0, wheel["position"][lat_idx])
                        self.assertGreater(outward_dot, 0.0, f"{stype}:{along_x}:{side}_{end}")

    def test_part_cap_and_bounds_enforced_for_car_person_and_extreme_sizes(self):
        car_base = vehicle_parts([1.84, 1.34, 4.21])
        car_extras = [
            {"id": f"extra_c_{i}", "parent_id": "body", "shape": "box", "position": [0, 0.1, 0], "rotation": [0, 0, 0], "size": [0.05, 0.05, 0.05]}
            for i in range(250 - len(car_base))
        ]
        car_250 = _entity("c250", "prop", "car", (1.84, 1.34, 4.21), car_base + car_extras)

        person_base = _furniture("person", [0.45, 1.70, 0.32], 30, 45)
        person_extras = [
            {"id": f"extra_p_{i}", "parent_id": "pelvis", "shape": "box", "position": [0, 0.05, 0], "rotation": [0, 0, 0], "size": [0.04, 0.04, 0.04]}
            for i in range(250 - len(person_base))
        ]
        person_250 = _entity("p250", "person", "humanoid", (0.45, 1.70, 0.32), person_base + person_extras)

        huge_car = _entity("huge_car", "prop", "car", (600.0, 600.0, 600.0), vehicle_parts([600.0, 600.0, 600.0]))
        huge_person = _entity("huge_person", "person", "humanoid", (600.0, 600.0, 600.0), _furniture("person", [600.0, 600.0, 600.0], 0, 0))
        tiny_car = _entity("tiny_car", "prop", "car", (0.001, 0.001, 0.001), vehicle_parts([0.001, 0.001, 0.001]))

        world = {
            "scenes": [{"id": "s1", "description": "Test", "enclosure": None}],
            "entities": [car_250, person_250, huge_car, huge_person, tiny_car],
            "connections": [],
        }
        refined = refine_structures(world, "high")
        valid_world(refined, connected=True, strict_pure=True)
        self.assertEqual(refine_structures(refined, "high"), refined)

        by_id = {e["id"]: e for e in refined["entities"]}
        self.assertLessEqual(len(by_id["c250"]["parts"]), MAX_PARTS_PER_ENTITY)
        self.assertTrue({p["id"] for p in car_base + car_extras} <= {p["id"] for p in by_id["c250"]["parts"]})

        self.assertLessEqual(len(by_id["p250"]["parts"]), MAX_PARTS_PER_ENTITY)
        p250_pids = {p["id"] for p in by_id["p250"]["parts"]}
        self.assertTrue({p["id"] for p in person_base + person_extras} <= p250_pids)
        for core in ("pelvis", "chest", "neck", "head", "face", "upper_arm_left", "forearm_left", "hand_left", "thigh_left", "shin_left", "foot_left"):
            self.assertIn(core, p250_pids)

        for eid in ("huge_car", "huge_person", "tiny_car"):
            for p in by_id[eid]["parts"]:
                for v in p["size"]:
                    self.assertGreaterEqual(v, 0.004)
                    self.assertLessEqual(v, 500.0)
                for v in p["position"]:
                    self.assertGreaterEqual(v, -500.0)
                    self.assertLessEqual(v, 500.0)

    def test_classify_structure_uses_token_boundaries_not_raw_substrings(self):
        sample_parts = [
            {"id": "body", "parent_id": None, "shape": "box", "position": [0, 0.2, 0], "rotation": [0, 0, 0], "size": [0.4, 0.4, 0.4]},
            {"id": "top", "parent_id": "body", "shape": "box", "position": [0, 0.25, 0], "rotation": [0, 0, 0], "size": [0.4, 0.05, 0.4]},
        ]
        for eid in ("cardboard_carton", "training_dummy", "towering_oak", "cardboardCarton", "trainingDummy", "toweringOak", "canvas_tent"):
            ent = _entity(eid, "prop", None, (0.4, 0.4, 0.4), sample_parts)
            self.assertEqual(classify_structure(ent), "custom_structure", eid)
            refined = refine_structure(ent, "high")
            self.assertEqual([p["id"] for p in refined["parts"]], ["body", "top"], eid)

        for eid, expected in (
            ("arch_bridge_01", "arch_bridge"),
            ("ArchBridge2", "arch_bridge"),
            ("stone-bridge-east", "stone_bridge"),
            ("car_1", "car"),
            ("sportsCar", "car"),
        ):
            self.assertEqual(classify_structure(_entity(eid, "prop")), expected, eid)

    def test_standalone_refine_structure_car_with_empty_parts(self):
        car = _entity("c1", "prop", "car", (1.8, 1.4, 4.2), parts=[])
        refined = refine_structure(car, "medium")
        self.assertEqual(refined["structure_type"], "car")
        self.assertGreater(len(refined["parts"]), 6)
        pids = {p["id"] for p in refined["parts"]}
        self.assertTrue({"body", "cabin", "left_front_wheel", "right_rear_wheel"} <= pids)
        valid_world({"scenes": [{"id": "s1", "description": "Road", "enclosure": None}], "entities": [refined], "connections": []}, connected=True, strict_pure=True)
        self.assertEqual(refine_structure(refined, "medium"), refined)

    def test_building_eaves_clear_nearby_upper_windows_and_scatter_not_terrain(self):
        house = _entity("main_house", "architecture", "building", (6.5, 5.6, 5.0))
        upper_win = {
            "id": "upper_left_window",
            "scene_id": "s1",
            "label": "Upper Window",
            "kind": "architecture",
            "position": [-1.5, 3.9, 0.0],
            "yaw": 0.0,
            "size": [1.35, 1.05, 0.16],
            "parts": _furniture("window", [1.35, 1.05, 0.16], 0, 0),
        }
        world = {
            "scenes": [{"id": "s1", "description": "Yard", "enclosure": None}],
            "entities": [house, upper_win],
            "connections": [],
        }
        refined = refine_structures(world, "medium")
        by_id = {e["id"]: e for e in refined["entities"]}
        parts = {p["id"]: p for p in by_id["main_house"]["parts"]}
        eaves_bottom = parts["sg_eaves"]["position"][1] - parts["sg_eaves"]["size"][1] / 2
        self.assertGreaterEqual(eaves_bottom, 4.95 + 0.10)
        self.assertGreaterEqual(parts["sg_roof"]["size"][1], 0.45)

        foliage = _entity(
            "autumn_foliage",
            "architecture",
            None,
            (4.4, 0.12, 4.2),
            parts=[{"id": "leaf_carpet", "parent_id": None, "shape": "box", "position": [0, 0.04, 0], "rotation": [0, 0, 0], "size": [4.0, 0.08, 4.0]}],
        )
        self.assertEqual(classify_structure(foliage), "custom_structure")
        terrain_with_authored = _entity(
            "snow_overlay",
            "architecture",
            "terrain",
            (4.0, 0.15, 4.0),
            parts=[{"id": "snow_drift", "parent_id": None, "shape": "box", "position": [0, 0.05, 0], "rotation": [0, 0, 0], "size": [3.0, 0.10, 3.0]}],
        )
        refined_overlay = refine_structure(terrain_with_authored, "high")
        self.assertFalse(any(p["id"].startswith("terrain_stone_") for p in refined_overlay["parts"]))


if __name__ == "__main__":
    unittest.main()
