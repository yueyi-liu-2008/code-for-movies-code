import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from movie.geometry import build_simulation
from movie.opening_seed import frame_zero_visible_entity_ids, render_seed_frame, seed_anchors, seeded_image_prompt


class SeedFrameTests(unittest.TestCase):
    def setUp(self):
        entity = {"id": "prism", "kind": "prop", "label": "Quartz prism", "color": "#39c894",
                  "position": [1, 0, 0], "yaw": 0, "parts": []}
        self.world = {"scenes": [{"id": "studio"}], "entities": [entity]}
        self.plan = {"duration": 6, "shots": [
            {"scene_id": "studio", "start_frame": 0, "identity_ids": ["prism"],
             "tracks": [{"entity_id": "prism", "keys": [{"frame": 0, "position": [2, 0, 0], "yaw": 0.4}]}],
             "camera": [{"frame": 0, "position": [0, 2, 4], "target": [0, 1, 0], "fov": 43}]}]}

    def test_seed_uses_production_scene_and_reuses_identical_render(self):
        def export(args, **kwargs):
            _, _, scene, still, pose, samples, mode = args
            data = json.loads(Path(scene).read_text())
            self.assertEqual(data, build_simulation(self.world, self.plan))
            self.assertEqual((samples, mode), ("1", "--frame-zero"))
            Image.new("RGB", (data["width"], data["height"])).save(still)
            Path(pose).write_text(json.dumps(data["shots"][0]["camera"][0]))
            return Mock(returncode=0)
        with TemporaryDirectory() as temp, patch("movie.opening_seed.resolve_node_binary", return_value="node"), \
                patch("movie.opening_seed.subprocess.run", side_effect=export) as render:
            a = render_seed_frame(self.world, self.plan, temp)
            self.assertEqual(a, render_seed_frame(self.world, self.plan, temp))
            self.assertEqual(render.call_count, 1)
            self.plan["shots"][0]["camera"][0]["fov"] = 60
            b = render_seed_frame(self.world, self.plan, temp)
            self.assertNotEqual(a, b)
            self.assertTrue(a.exists() and b.exists())
            self.assertEqual(json.loads((b.parent / "camera.json").read_text())["fov"], 60)

    def test_photo_roles_and_identity_colors_follow_attachment_order(self):
        refs = [{"kind": "scene", "target_id": "studio", "view": "across the table"},
                {"kind": "identity", "target_id": "prism", "view": "detail"}]
        prompt = seeded_image_prompt("Morning on a work table.", ["Worn clear edges."],
                                     refs, self.world, self.plan)
        self.assertIn("Image 1 is the complete frame", prompt)
        self.assertIn("Image 2 supplies the environment", prompt)
        self.assertIn("Image 3 supplies the identity", prompt)
        self.assertIn("Image 1, #39c894 marks Quartz prism", prompt)
        self.assertIn("Worn clear edges.", prompt)
        self.assertIn("Morning on a work table.", prompt)

    def test_frame_zero_visible_entity_ids_omits_offframe_subjects_and_carpet_landmarks(self):
        world = {
            "scenes": [{"id": "yard", "enclosure": None}],
            "entities": [
                {"id": "lead", "kind": "person", "scene_id": "yard", "label": "Lead", "color": "#e03460",
                 "position": [0, 0, 0], "size": [0.5, 1.7, 0.4], "yaw": 0, "parts": []},
                {"id": "late_guest", "kind": "person", "scene_id": "yard", "label": "Late Guest", "color": "#338bed",
                 "position": [6.0, 0, 2.5], "size": [0.5, 1.7, 0.4], "yaw": 0, "parts": []},
                {"id": "leaf_carpet", "kind": "architecture", "scene_id": "yard", "label": "Leaf Carpet",
                 "position": [0, 0, 0], "size": [4.0, 0.08, 4.0], "yaw": 0,
                 "parts": [{"id": "fallen_carpet", "parent_id": None, "shape": "box", "position": [0, 0.04, 0], "rotation": [0, 0, 0], "size": [4.0, 0.08, 4.0]}]},
                {"id": "stone_arch", "kind": "architecture", "scene_id": "yard", "label": "Stone Arch",
                 "position": [0, 0, -2.0], "size": [3.0, 2.8, 0.6], "yaw": 0,
                 "parts": [{"id": "arch", "parent_id": None, "shape": "arch", "position": [0, 1.4, 0], "rotation": [0, 0, 0], "size": [3.0, 2.8, 0.6]}]},
            ],
        }
        plan = {
            "duration": 4,
            "shots": [{
                "start_frame": 0,
                "scene_id": "yard",
                "identity_ids": ["lead", "late_guest"],
                "tracks": [
                    {"entity_id": "lead", "keys": [{"frame": 0, "position": [0, 0, 0], "yaw": 0}]},
                    {"entity_id": "late_guest", "keys": [{"frame": 0, "position": [6.0, 0, 2.5], "yaw": 0}, {"frame": 48, "position": [0.5, 0, 0.5], "yaw": 0}]},
                ],
                "camera": [{"frame": 0, "position": [0, 1.5, 4.0], "target": [0, 1.0, 0], "fov": 42}],
            }],
        }
        vis = frame_zero_visible_entity_ids(world, plan)
        self.assertIn("lead", vis)
        self.assertNotIn("late_guest", vis)
        prompt = seeded_image_prompt("Courtyard.", [], [], world, plan)
        self.assertIn("Lead", prompt)
        self.assertNotIn("Late Guest", prompt)
        self.assertIn("Never" if "Never" in prompt else "never invent", prompt)
        self.assertIn("gray-clay blocking frame", prompt)
        anchors = [a["id"] for a in seed_anchors(world, plan)]
        self.assertIn("stone_arch", anchors)
        self.assertNotIn("leaf_carpet", anchors)

    def test_seeded_image_prompt_downward_pitch_guard_and_temp_id_tag(self):
        self.plan["shots"][0]["tracks"] = [
            {"entity_id": "prism", "keys": [{"frame": 0, "position": [0.0, 0.85, -0.25], "yaw": 0.0}]}
        ]
        self.plan["shots"][0]["camera"] = [
            {"frame": 0, "position": [0.0, 1.35, -1.0], "target": [0.0, 0.85, -0.25], "fov": 44}
        ]
        prompt = seeded_image_prompt("Tabletop detail.", [], [], self.world, self.plan)
        self.assertIn("looks downward below the horizon", prompt)
        self.assertIn("solely as a temporary ID tag", prompt)
