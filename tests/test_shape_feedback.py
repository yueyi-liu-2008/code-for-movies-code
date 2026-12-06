import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from movie.shape_feedback import _apply, refine_uncertain_subject


class ShapeFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.attempt = Path(self.temp.name)
        frames = self.attempt / "evidence" / "output"
        frames.mkdir(parents=True)
        image = Image.new("RGB", (640, 400), "#345862")
        draw = ImageDraw.Draw(image)
        draw.polygon(
            [(270, 65), (360, 65), (365, 120), (400, 180), (385, 304), (244, 304), (230, 185), (265, 125)],
            fill="#cf964c",
        )
        image.save(frames / "0012.png")
        self.images = [frames.parent / "timeline-01.jpg"]
        obj = {
            "id": "vessel",
            "kind": "prop",
            "scene_id": "studio",
            "label": "Vessel",
            "size": [0.2, 0.32, 0.2],
            "position": [2, 1, -3],
            "yaw": 0.5,
            "parts": [
                {
                    "id": "body",
                    "shape": "cylinder",
                    "parent_id": None,
                    "position": [0, 0.12, 0],
                    "size": [0.2, 0.24, 0.2],
                    "rotation": [0, 0, 0],
                },
                {
                    "id": "neck",
                    "shape": "cylinder",
                    "parent_id": "body",
                    "position": [0, 0.15, 0],
                    "size": [0.09, 0.07, 0.09],
                    "rotation": [0, 0, 0],
                },
            ],
        }
        self.obj = obj
        self.review = {
            "entity_updates": [{"entity": obj, "state_note": "resting", "evidence_frame": 12}],
            "reference_candidates": [
                {
                    "kind": "identity",
                    "id": "vessel",
                    "frame": 12,
                    "view": "front",
                    "bbox": [0.34, 0.12, 0.33, 0.69],
                }
            ],
        }
        self.ctx = {
            "custom_shape_ids": ["vessel"],
            "evidence": {"fps": 24, "sampled_frames": [12]},
            "plan": {"shots": [{"identity_ids": ["vessel"]}]},
            "identities": [{"id": "vessel", "kind": "prop", "identity_color": "#c99445"}],
        }
        self.answer = {
            "contours": [
                {
                    "id": "body",
                    "rings": "rings:-50,38,36,0/-15,50,50,0/20,44,43,0/50,24,23,0",
                    "seen": "The broad shoulder tapers into a narrower neck.",
                }
            ],
            "details": [],
        }

    def call(self, agent):
        return refine_uncertain_subject(agent, self.review, self.ctx, self.images, self.attempt)

    def test_render_then_refine_and_resume(self):
        original = copy.deepcopy(self.review)
        agent = Mock()
        agent._request.return_value = self.answer
        result = self.call(agent)
        folder = self.attempt / "geometry-contour"
        record = json.loads((folder / "decision.json").read_text())
        self.assertEqual(record["status"], "applied", record)
        self.assertEqual(self.review, original)
        obj = result["entity_updates"][0]["entity"]
        self.assertIn("profile", obj["parts"][0]["shape"])
        self.assertEqual(obj["position"], self.obj["position"])
        self.assertEqual(obj["parts"][1], self.obj["parts"][1])
        self.assertIn("f12 (0.50s)", result["entity_updates"][0]["state_note"])
        for fname in ("before.jpg", "after.jpg"):
            with Image.open(folder / fname) as sheet:
                self.assertEqual(sheet.size, (510, 182))
        self.assertNotEqual((folder / "before.jpg").read_bytes(), (folder / "after.jpg").read_bytes())
        self.assertEqual(self.call(agent), result)
        self.assertEqual(agent._request.call_count, 1)
        stage, prompt, _, images, detail = agent._request.call_args.args
        self.assertEqual((stage, images, detail), ("geometry-contour", [folder / "before.jpg"], "low"))
        rules, payload = prompt.rsplit("\n", 1)
        evidence = self.review["reference_candidates"][0]
        self.assertNotIn(evidence["id"], rules)
        self.assertNotIn("front / right", rules)
        inputs = json.loads(payload)
        self.assertEqual(
            (inputs["subject_id"], inputs["source_frame"], inputs["view"]),
            (evidence["id"], evidence["frame"], evidence["view"]),
        )
        self.assertEqual(inputs["parts"], self.obj["parts"])

    def test_skip_template_and_unreadable_crop(self):
        agent = Mock()
        self.ctx["custom_shape_ids"] = []
        self.assertIs(self.call(agent), self.review)
        self.ctx["custom_shape_ids"] = ["vessel"]
        self.review["reference_candidates"][0]["bbox"] = [0, 0, 0.08, 0.06]
        self.assertIs(self.call(agent), self.review)
        agent._request.assert_not_called()

    def test_local_detail_preserves_root_and_support(self):
        patch = {
            "contours": [],
            "details": [
                {
                    "id": "tab",
                    "parent": "body",
                    "shape": "box",
                    "size": [12, 8, 10],
                    "center": [47, 20, 0],
                    "seen": "Raised tab at the shoulder.",
                }
            ],
        }
        changed = _apply(self.obj, patch)
        self.assertEqual(changed["position"], self.obj["position"])
        self.assertEqual(changed["parts"][-1]["parent_id"], "body")
        self.assertAlmostEqual(changed["parts"][-1]["position"][0], 0.094)
        patch["details"][0].update(center=[0, -56, 0], size=[12, 12, 10])
        with self.assertRaisesRegex(ValueError, "measured prop"):
            _apply(self.obj, patch)

    def test_invalid_details_or_network_keep_original(self):
        for bad in (
            {
                "contours": [],
                "details": [
                    {
                        "id": "handle",
                        "shape": "box",
                        "parent": "missing",
                        "size": [10, 10, 10],
                        "center": [0, 0, 0],
                        "seen": "handle",
                    }
                ],
            },
            {"contours": [{"id": "body", "rings": "rings:4,0,0,0/3,0,0,0", "seen": "taper"}], "details": []},
        ):
            with self.assertRaises(ValueError):
                _apply(self.obj, bad)
        agent = Mock()
        agent._request.side_effect = RuntimeError("offline")
        with patch("movie.shape_feedback._views", return_value=[Image.new("RGB", (32, 32))] * 2):
            self.assertIs(self.call(agent), self.review)
            self.assertIs(self.call(agent), self.review)
        agent._request.assert_called_once()
        record = json.loads((self.attempt / "geometry-contour" / "decision.json").read_text())
        self.assertEqual((record["status"], record["reason"]), ("kept", "offline"))


if __name__ == "__main__":
    unittest.main()
