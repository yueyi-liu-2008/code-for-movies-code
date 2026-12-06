import copy
import unittest

from movie import review_delta, visual_verdict
from movie.pipeline import InvalidModelData, valid_review


class ProposedPropReviewTests(unittest.TestCase):
    def setUp(self):
        part = {
            "id": "housing",
            "shape": "box",
            "parent_id": None,
            "position": [0, 0.04, 0],
            "size": [0.1, 0.08, 0.04],
            "rotation": [0, 0, 0],
        }
        obj = {
            "id": "case",
            "scene_id": "shop",
            "kind": "prop",
            "label": "case",
            "size": [0.1, 0.08, 0.04],
            "yaw": 0,
            "position": [0.3, 1, 0],
            "parts": [part, {**part, "id": "lid"}],
        }
        self.key = {
            **obj,
            "id": "key",
            "label": "Winding key",
            "parts": [{**part, "id": "bow"}, {**part, "id": "stem"}],
        }
        self.shot = {
            "scene_id": "shop",
            "start_frame": 0,
            "description": "Winding.",
            "tracks": [
                {
                    "entity_id": s,
                    "keys": [
                        {"frame": 0, "position": [0, 1, 0], "yaw": 0},
                        {"frame": 8, "position": [0.8, 1, 0], "yaw": 0.8},
                    ],
                }
                for s in ("case", "key")
            ],
        }
        self.ctx = {
            "world": {"entities": [obj], "scenes": [{"id": "shop"}]},
            "identities": [
                {"id": "case", "kind": "prop", "prompt_name": "Case", "identity_color": "#f20000"},
                {"id": "key", "kind": "prop", "prompt_name": "Winding key", "identity_color": "#ab9b1c"},
            ],
            "evidence": {"sampled_frames": [0, 4, 8]},
            "has_proxy": True,
            "plan": {"duration": 1, "shots": [self.shot], "setup": {"entities": [self.key]}},
        }
        self.answer = {
            "at": [8, 4],
            "fix": [],
            "extra": [],
            "fact": "Brass key touches case.",
            "diff": [],
            "cuts": [],
            "prop": {
                "status": "seen",
                "frame": 4,
                "feature": "Brass bow and stem",
                "box": [0.40, 0.20, 0.03, 0.04],
            },
        }

    def test_evidence_commits_full_proposed_mesh_at_last_visible_pose(self):
        self.assertTrue(review_delta.eligible(self.ctx))
        result = visual_verdict.expand(self.answer, self.ctx)
        candidate = valid_review(result, [0, 4, 8], self.ctx["world"], self.ctx["plan"], 24)
        key = next(e for e in candidate["entities"] if e["id"] == "key")
        self.assertEqual(key["parts"], self.key["parts"])
        self.assertEqual(key["position"], [0.4, 1, 0])
        self.assertEqual(result["entity_updates"][0]["entity"]["parts"], [])
        self.assertIn("Brass bow", result["entity_updates"][1]["state_note"])
        self.assertEqual(result["reference_candidates"][0]["bbox"], self.answer["prop"]["box"])

    def test_omits_unseen_and_requires_dense_for_identity_conflicts(self):
        self.answer["prop"] = {"status": "unseen", "frame": -1, "box": [], "feature": ""}
        result = visual_verdict.expand(self.answer, self.ctx)
        self.assertEqual([r["entity"]["id"] for r in result["entity_updates"]], ["case"])
        self.answer["prop"]["status"] = "ambiguous"
        self.assertIsNone(visual_verdict.expand(self.answer, self.ctx))
        self.key["kind"] = "person"
        self.assertFalse(review_delta.eligible(self.ctx))
        self.key["kind"] = "prop"
        self.ctx["plan"]["shots"][0]["tracks"].append({"entity_id": "unmatched", "keys": [{"frame": 0}]})
        self.assertFalse(review_delta.eligible(self.ctx))

    def test_confirmed_prop_must_identify_displayed_pixels(self):
        for bad_patch in ({"frame": 1}, {"box": []}, {"box": [0.99, 0.2, 0.1, 0.3]}, {"feature": ""}):
            answer = copy.deepcopy(self.answer)
            answer["prop"].update(bad_patch)
            with self.subTest(bad_patch=bad_patch), self.assertRaises(InvalidModelData):
                visual_verdict.expand(answer, self.ctx)
        self.ctx["plan"]["shots"][0]["tracks"].pop()
        self.assertTrue(review_delta.eligible(self.ctx))
        self.assertIsNone(review_delta.proposed_prop(self.ctx))
        self.assertNotIn("prop", visual_verdict.schema()["properties"])
        self.assertNotIn("unconfirmed", visual_verdict.prompt(self.ctx))
