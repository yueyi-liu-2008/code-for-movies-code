import copy
import unittest

from movie.bootstrap_agent import _decode
from movie.bootstrap_recovery import observed_review
from movie.pipeline import EMPTY_WORLD, InvalidModelData


class FirstWorldRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.ctx = {
            "world": EMPTY_WORLD,
            "plan": {"shots": [{"scene_id": "repair_shop", "identity_ids": ["clock_case"]}]},
            "identities": [
                {"id": "clock_case", "kind": "prop", "prompt_name": "Clock Case", "color": "#dc4154"}
            ],
            "evidence": {"sampled_frames": [0, 47], "frame_count": 48},
        }
        self.rows = [
            "S repair_shop 1 f0 0 0 0 410 275 340",
            "E Clock-Case 0 case [f0] 0 80 0 30 18 25 0",
            "V Frame0 case .5 0 10 120 42 65 50 55",
            "R clock_case [47] .2 .3 .4 .3 | Closed lid rests under window.",
            "Z | Closed case remains on bench.",
        ]

    def test_grounded_rows_and_frame_formats_preserve_raw(self):
        rows = [*self.rows, "L unfinished", "I [f47] minor | Lamp flickers."]
        review, answer = observed_review({"lines": rows}, self.ctx)
        self.assertEqual(review["geometry_program"], rows)
        self.assertEqual(answer["views"][0][1], "clock_case")
        self.assertEqual(review["issues"][0]["frame"], 47)
        self.assertEqual(review["observed_camera_plan"]["shots"][0]["start_frame"], 0)
        self.assertTrue(review["geometry_recovery"])

    def test_all_timestamp_column_families_share_frame_decoder(self):
        cases = [
            "S course 0 f0 0 0 0 300 300 300",
            "E car 0 car [f0] 0 0 0 180 135 420 0",
            "V [0] car .8 0 0 3 40",
            "L door course yard [f0]",
            "R course Frame0 | Gravel",
            "I f0 minor | Fog",
            "Z | Stops",
        ]
        parsed = _decode({"lines": cases})
        self.assertEqual(
            [
                parsed["scenes"][0]["frame"],
                parsed["entities"][0][3],
                parsed["views"][0][0],
                parsed["links"][0][-1],
                parsed["refs"][0][1],
                parsed["issues"][0][0],
            ],
            [0] * 6,
        )

    def test_only_uncaptured_neighbor_can_be_excluded(self):
        rows = [
            self.rows[0],
            "S covered_walkway 0 0 105 0 -240 410 270 150",
            *self.rows[1:],
            "E shop_door 0 door 0 157 0 -168 86 211 8 0 0",
            "E other_column 1 shelf 0 12 0 20 35 210 30 0",
            "R covered_walkway f0 | Pillar through doorway.",
            "L shop_door repair_shop covered_walkway 0",
        ]
        r, _ = observed_review({"lines": rows}, self.ctx)
        self.assertIn("shop_door", [e["entity"]["id"] for e in r["entity_updates"]])
        self.assertNotIn("other_column", [e["entity"]["id"] for e in r["entity_updates"]])
        self.assertFalse(r["connection_updates"])
        with self.assertRaisesRegex(InvalidModelData, "Observed area"):
            observed_review({"lines": [*rows, "V 47 other_column .7 0 0 100 45"]}, self.ctx)

    def test_partial_needs_final_frame_and_decodable_camera(self):
        review, _ = observed_review({"lines": self.rows[:-1]}, self.ctx)
        self.assertIn("Final frame 47", review["observations"])
        with self.assertRaisesRegex(InvalidModelData, "observed ending"):
            observed_review({"lines": self.rows[:-2]}, self.ctx)
        with self.assertRaisesRegex(InvalidModelData, "camera at frame 0"):
            observed_review({"lines": [r for r in self.rows if not r.startswith("V ")]}, self.ctx)
        ctx = copy.deepcopy(self.ctx)
        ctx["evidence"]["detected_cut_candidates"] = [26]
        with self.assertRaisesRegex(InvalidModelData, "candidate cut"):
            observed_review({"lines": self.rows[:-1]}, ctx)

    def test_unsampled_time_is_never_moved_to_nearest_picture(self):
        rows = [r.replace("[f0]", "[f1]") for r in self.rows]
        with self.assertRaisesRegex(InvalidModelData, "displayed frame"):
            observed_review({"lines": rows}, self.ctx)

    def test_observed_floor_slab_support_and_foreground_qualifier(self):
        rows = [r.replace("42 65 50 55", "42 65 50 55 ramp:R") for r in self.rows]
        rows.extend(["E ramp 0 custom f0 0 -20 0 320 20 420 0",
                     "P ramp platform|- - box 0 10 0 320 20 420",
                     "T Clock-Case ramp"])
        review, _ = observed_review({"lines": rows}, self.ctx)
        objects = {update["entity"]["id"]: update["entity"] for update in review["entity_updates"]}
        self.assertEqual(objects["ramp"]["kind"], "architecture")
        self.assertEqual(objects["clock_case"]["position"][1], 0)
        self.assertEqual(objects["ramp"]["parts"][0]["id"], "platform")
        self.assertIn("shoulder", " ".join(review["geometry_recovery"]))

    def test_scene_floor_contact_preserves_film_evidence(self):
        for support in ("interior", "interior_shell"):
            rows = [self.rows[0].replace("repair_shop", "interior").replace("0 0 0 410", "0 30 0 410"),
                    self.rows[1].replace("0 80 0", "12 32 -5"), *self.rows[2:], f"T Clock-Case {support}"]
            review, _ = observed_review({"lines": rows}, self.ctx)
            case = next(r for r in review["entity_updates"] if r["entity"]["id"] == "clock_case")
            self.assertEqual(case["entity"]["position"], [.12, .30, -.05])
            self.assertIn("repair_shop_shell.floor", case["state_note"])
            self.assertEqual(review["geometry_program"], rows)
        rows = [*self.rows, "T Clock-Case repair_shop"]
        review, _ = observed_review({"lines": rows}, self.ctx)
        case = next(r for r in review["entity_updates"] if r["entity"]["id"] == "clock_case")
        self.assertEqual(case["entity"]["position"][1], .8)
        self.assertIn("0.80 m vertical separation", case["state_note"])
