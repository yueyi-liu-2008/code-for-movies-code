import copy
import unittest

from movie.bootstrap_agent import (
    _camera_plan,
    _decode,
    _fit_view,
    _inside_view,
    _inventory,
    _registered_ids,
    _shoulder_view,
    expand,
    part_shape,
)
from movie.pipeline import EMPTY_WORLD, InvalidModelData, valid_review, valid_world


class FirstWorldTest(unittest.TestCase):
    def setUp(self):
        self.ctx = {
            "identities": [{"id": "actor", "kind": "person", "prompt_name": "Lin", "color": "#cf4488"}],
            "plan": {"duration": 4, "shots": [{"scene_id": "shop"}, {"scene_id": "hall"}]},
            "evidence": {"sampled_frames": [0, 47, 48, 95], "frame_count": 96},
        }
        self.answer = {
            "scenes": [
                {"id": "shop", "interior": True, "frame": 0, "bounds": [0, 0, 0, 400, 300, 400]},
                {"id": "hall", "interior": True, "frame": 48, "bounds": [0, 0, 400, 400, 300, 400]},
            ],
            "entities": [
                ["door", 0, "door", 0, 0, 0, 200, 80, 210, 10, 0, 90],
                ["bench", 1, "table", 95, 0, 0, 400, 120, 90, 60, 0],
                ["box", 1, "case", 95, 10, 85, 400, 25, 12, 18, 0],
                ["actor", 1, "person", 95, 90, 0, 400, 46, 166, 34, 90, 35, 5],
            ],
            "on": [["box", "bench"]],
            "parts": [],
            "links": [["opening", "shop", "hall", "door", 48]],
            "refs": [
                ["actor", 95, "profile", 0.2, 0.1, 0.3, 0.6],
                ["box", 95, "closed", 0.5, 0.5, 0.3, 0.3],
            ],
            "cuts": [48],
            "issues": [],
            "state": "Lin sets the closed box onto the bench.",
            "views": [[0, "door", 0.5, 0, 20, -160, 44], [48, "box", 0.8, 10, 45, 30, 37]],
        }

    def test_geometry_evidence_camera_and_shared_aperture(self):
        review = expand(_inventory(self.answer, self.ctx), self.ctx)
        candidate = valid_review(
            review,
            self.ctx["evidence"]["sampled_frames"],
            EMPTY_WORLD,
            self.ctx["plan"],
            96,
            known_identities=set(),
            identities=self.ctx["identities"],
        )
        valid_world(candidate, connected=True)
        by_id = {obj["id"]: obj for obj in candidate["entities"]}
        self.assertNotIn("color", by_id["actor"])
        self.assertNotIn("prompt_name", by_id["actor"])
        self.assertTrue(any(p["parent_id"] == "upper_arm_left" for p in by_id["actor"]["parts"]))
        self.assertEqual(by_id["box"]["position"], [0.1, 0.9, 4])
        self.assertEqual(by_id["door"]["position"], [0, 0, 2])
        self.assertGreater(
            len(next(p for p in candidate["scenes"] if p["id"] == "shop")["enclosure"]["walls"][1]), 1
        )
        self.assertGreater(
            len(next(p for p in candidate["scenes"] if p["id"] == "hall")["enclosure"]["walls"][0]), 1
        )
        view = _camera_plan(self.answer, review, self.ctx["evidence"])
        self.assertEqual([s["start_frame"] for s in view["shots"]], [0, 48])
        self.assertEqual(view["frame_count"], 96)
        self.assertAlmostEqual(view["shots"][1]["camera"][0]["target"][1], 0.996)

    def test_native_space_delimited_inventory_and_observed_cuts(self):
        data = _decode(
            {
                "lines": [
                    "S shop 1 0 0 0 0 400 300 400",
                    "E actor 0 person 0 30 0 20 46 166 34 90 20 10",
                    "R actor 0 0.3 0.2 0.2 0.7 | dark navy shirt",
                    "V 0 actor .8 0 2 3 39 30 45 50",
                    "V 48 actor .85 2 2 1 38 43 57 41",
                    "Z | Turns to the camera.",
                ]
            }
        )
        self.assertEqual(data["cuts"], [48])
        self.assertEqual(data["refs"][0][2], "dark navy shirt")
        self.assertEqual(data["entities"][0][3:7], [0, 30, 0, 20])
        with self.assertRaises(InvalidModelData):
            _decode({"lines": ["S shop room 0 0 0 0 400 300 400"]})

    def test_resolves_registry_case_in_camera_and_refs(self):
        answer = copy.deepcopy(self.answer)
        answer["entities"][3][0] = "Actor"
        answer["refs"][0][0] = "ACTOR"
        answer["views"][1].extend([35, 45, 56, "ACTOR"])
        _registered_ids(answer, self.ctx)
        self.assertEqual(answer["entities"][3][0], "actor")
        self.assertEqual(answer["refs"][0][0], "actor")
        self.assertEqual(answer["views"][1][-1], "actor")

    def test_real_first_clip_door_does_not_invent_walkway(self):
        # These scene, person and passage rows are taken from two real archived first-world responses.
        cases = [
            (
                "S repair_shop 1 0 0 0 0 410 275 340",
                "S covered_walkway 0 0 110 0 -245 410 270 150",
                "E zhou_ning 0 person 55 52 0 22 164 44 34 -90 25 10",
                "L shop_door repair_shop covered_walkway 0",
                [0.44, 1.64, 0.34],
            ),
            (
                "S repair_shop 1 0 0 0 0 400 265 360",
                "S rain_walkway 0 0 0 0 -255 400 265 150",
                "E zhou_ning 0 person 0 68 0 46 42 165 27 -100",
                "L shop_exit repair_shop rain_walkway shop_door 0",
                [0.42, 1.65, 0.27],
            ),
        ]
        for inside, outside, person, link, size in cases:
            with self.subTest(link=link):
                ctx = {
                    "identities": [],
                    "plan": {"duration": 6, "shots": [{"scene_id": "repair_shop"}]},
                    "evidence": {"sampled_frames": [0, 55, 56, 157], "frame_count": 158},
                }
                rows = [
                    inside,
                    outside,
                    person,
                    "E shop_door 0 door 0 157 0 -168 86 211 8 0 0",
                    link,
                    "V 0 zhou_ning 0.75 0 1 3 45 20 65 55",
                    "R repair_shop 0 | frontal wide shop",
                    "Z | Door stays visible.",
                ]
                raw = _decode({"lines": rows})
                answer = _registered_ids(raw, ctx)
                review = expand(_inventory(answer, ctx), ctx)
                candidate = valid_review(
                    review, ctx["evidence"]["sampled_frames"], EMPTY_WORLD, ctx["plan"], 158
                )
                stored = {e["id"]: e for e in candidate["entities"]}
                self.assertEqual([s["id"] for s in candidate["scenes"]], ["repair_shop"])
                self.assertEqual(stored["zhou_ning"]["size"], size)
                self.assertIn("shop_door", stored)
                self.assertEqual(review["connection_updates"], [])
                self.assertEqual(
                    _camera_plan(answer, review, ctx["evidence"])["shots"][0]["scene_id"], "repair_shop"
                )

    def test_links_only_survive_for_declared_evidenced_rooms(self):
        # A four-value shorthand can also refer to a real passage between two observed rooms.
        raw = _decode(
            {"lines": ["L door shop hall 48", "V 0 door .7 0 2 3 45 30 50 50", "Z | Crosses threshold."]}
        )
        self.assertEqual(raw["links"][0], ["passage_door", "shop", "hall", "door", 48])
        answer = copy.deepcopy(self.answer)
        answer["scenes"][1]["id"] = "surprise"
        with self.assertRaises(InvalidModelData):
            _registered_ids(answer, self.ctx)

    def test_observed_shoulder_side_controls_insert_camera(self):
        subject = {"position": [0, 0.9, 0], "size": [0.25, 0.1, 0.2], "yaw": 0}
        person = {"position": [0, 0, 0.6], "size": [0.45, 1.65, 0.32]}
        right, _, _ = _shoulder_view(subject, person, [0, 1, 0], [0, 3, 2], [35, 50, 50], "R")
        left, _, _ = _shoulder_view(subject, person, [0, 1, 0], [0, 3, 2], [35, 50, 50], "L")
        self.assertLess(right[0], person["position"][0])
        self.assertGreater(left[0], person["position"][0])
        self.assertGreater(right[2], person["position"][2])

    def test_camera_dollies_inside_full_enclosure_and_retains_heading(self):
        eye, look, fov = _inside_view(
            {"position": [0, 0, 0.35], "size": [3.15, 2.45, 3.6]},
            [0.2, 1, 0.4],
            [0.5, 1.44, 3.3],
            [0.3, 1.28, 2.3],
            35,
        )
        self.assertLess(eye[2], 2.15)
        self.assertAlmostEqual(look[2] - eye[2], -1)
        self.assertGreater(fov, 35)

    def test_custom_part_can_author_its_own_editable_silhouette(self):
        profile = part_shape("rings:-50,28,30,0/-10,50,40,5/50,26,30,0")
        self.assertEqual(profile["profile"][1], [-0.1, 0.5, 0.4, 0.05])
        self.assertEqual(part_shape("cuboid"), "box")
        for invalid in ("rings:0,12,25,0", "rings:0,12,25,0/-10,12,25,0",
                        "rings:-50,45,49,9/50,50,50,0"):
            with self.assertRaises(InvalidModelData):
                part_shape(invalid)

    def test_custom_car_primitives_and_wheel_axes(self):
        ctx = {
            "plan": {"shots": [{"scene_id": "course"}]},
            "evidence": {"sampled_frames": [0], "frame_count": 1},
        }

        def assemble(part):
            rows = [
                "S course 0 0 0 0 0 2600 400 6500",
                "E rally_car 0 custom 0 0 0 0 182 140 410 0",
                "P rally_car body - cuboid 0 53 0 182 57 410",
                part,
                "V 0 rally_car .5 0 1 3 40 45 50 50",
                "Z | The car moves away.",
            ]
            data = _registered_ids(_decode({"lines": rows}), ctx)
            return expand(_inventory(data, ctx), ctx)["entity_updates"][0]["entity"]["parts"]

        parts = assemble("P rally_car left_front_wheel body cylinder -81 -21 123 23 64 64")
        self.assertEqual(parts[0]["id"], "body")
        self.assertIn("loft", parts[0]["shape"])
        self.assertEqual(parts[1]["parent_id"], "body")
        self.assertEqual(parts[1]["size"], [0.64, 0.23, 0.64])
        self.assertAlmostEqual(parts[1]["rotation"][2], 1.57079632679)
        explicit = assemble("P rally_car left_front_wheel body cylinder -81 -21 123 23 64 64 0 0 0")
        self.assertEqual(explicit[1]["size"], [0.23, 0.64, 0.64])
        self.assertEqual(part_shape("wedge"), "wedge")
        self.assertEqual(part_shape("gable_roof"), "gable")
        self.assertEqual(part_shape("hip_roof"), "hip")
        self.assertEqual(part_shape("stairs:z+,6"), {"stairs": {"axis": "z+", "steps": 6}})
        self.assertEqual(
            part_shape("arch_span:x,45,18,12"),
            {"arch_span": {"axis": "x", "rise": 0.45, "thickness": 0.18, "segments": 12}},
        )
        with self.assertRaisesRegex(InvalidModelData, r"rally_car.nose.*unsupported shape 'pyramid_unknown'"):
            assemble("P rally_car nose body pyramid_unknown 0 12 130 100 18 45")
        with self.assertRaisesRegex(InvalidModelData, r"undeclared owner 'car'"):
            assemble("P car nose body box 0 12 130 100 18 45")

    def test_camera_uses_visible_heads_across_wide_shot(self):
        obj = {"yaw": 0, "size": [0.5, 0.8, 0.5]}
        pos, look = _fit_view(
            obj,
            [0, 1, 0],
            [0, 0, 1],
            60,
            [33, 50, 50],
            [([-0.8, 1.8, 0], 0.275, 0.1), ([0.8, 1.8, 0], 0.725, 0.1)],
        )
        self.assertAlmostEqual(pos[0], 0)
        self.assertAlmostEqual(look[1], 1, places=6)
        self.assertAlmostEqual(pos[2], 1.73205, places=3)

    def test_unseen_citations_and_absent_cut_view_rejected(self):
        answer = copy.deepcopy(self.answer)
        answer["entities"][0][3] = 6
        with self.assertRaises(InvalidModelData):
            expand(_inventory(answer, self.ctx), self.ctx)
        answer = copy.deepcopy(self.answer)
        review = expand(_inventory(answer, self.ctx), self.ctx)
        answer["views"].pop()
        with self.assertRaises(InvalidModelData):
            _camera_plan(answer, review, self.ctx["evidence"])
