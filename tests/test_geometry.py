import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from movie.geometry import PROXY_VERSION, build_simulation, render_proxy


class SimulationTests(unittest.TestCase):
    def test_legacy_box_ranges_are_discarded_and_modeled_parts_are_kept(self):
        world = {
            "scenes": [{"id": "shop"}, {"id": "walkway"}],
            "entities": [{
                "id": "person", "kind": "person", "scene_id": "shop", "color": "#fc2f71",
                "position": [0, 0, 0], "yaw": 0, "size": [0.5, 1.7, 0.4],
                "parts": [
                    {"id": "head", "parent_id": None, "shape": "sphere",
                     "size": [0.2, 0.24, 0.2], "rotation": [0, 0, 0], "position": [0, 1.55, 0]},
                    {"id": "torso", "parent_id": None, "shape": "box",
                     "size": [0.42, 0.5, 0.26], "rotation": [0, 0, 0], "position": [0, 1.18, 0]},
                ],
            }],
        }
        plan = {
            "duration": 4,
            "shots": [
                {"start_frame": 0, "scene_id": "shop", "camera": [{"frame": 0}], "tracks": []},
                {"start_frame": 78, "scene_id": "walkway", "camera": [{"frame": 78}], "tracks": [
                    {"entity_id": "person", "keys": [{"frame": 78}, {"frame": 89}], "box_ranges": [
                        {"start_frame": 79, "end_frame": 90, "reason": "fast", "details": "quick turn"},
                    ]},
                ]},
            ],
        }

        simulation = build_simulation(world, plan)
        self.assertEqual([shot["end_frame"] for shot in simulation["shots"]], [78, 96])
        self.assertEqual([shot["visible_scene_ids"] for shot in simulation["shots"]], [["shop"], ["walkway"]])
        self.assertEqual(simulation["shots"][1]["tracks"], [
            {"entity_id": "person", "keys": [{"frame": 78}, {"frame": 89}]},
        ])
        self.assertEqual(simulation["world"], world)
        simulation["world"]["entities"][0]["parts"].clear()
        self.assertEqual(world["entities"][0]["parts"][0]["id"], "head")
        self.assertIn("box_ranges", plan["shots"][1]["tracks"][0])
        self.assertNotIn("end_frame", plan["shots"][0])

    def test_passages_share_geometry_and_hold_the_last_staged_pose_across_cuts(self):
        world = {
            "scenes": [{"id": key} for key in ("shop", "walkway", "courtyard", "station")],
            "entities": [{"id": "walker", "kind": "person", "scene_id": "shop"}],
            "connections": [
                {"id": "front_door", "from_scene": "shop", "to_scene": "walkway", "kind": "passage"},
                {"id": "steps", "from_scene": "walkway", "to_scene": "courtyard", "kind": "passage"},
                {"id": "street", "from_scene": "courtyard", "to_scene": "station", "kind": "offscreen_route"},
            ],
        }
        move = {"entity_id": "walker", "keys": [
            {"frame": 0, "position": [0, 0, -1], "yaw": 0},
            {"frame": 16, "position": [0, 0, 0], "yaw": 1.5},
        ]}
        plan = {"duration": 4, "frame_count": 91, "shots": [
            {"start_frame": 0, "scene_id": "shop", "camera": [{"frame": 0}], "tracks": [move]},
            {"start_frame": 24, "scene_id": "walkway", "camera": [{"frame": 24}], "tracks": []},
            {"start_frame": 64, "scene_id": "station", "camera": [{"frame": 64}], "tracks": []},
        ]}

        simulation = build_simulation(world, plan)
        inside, outside, remote = simulation["shots"]
        self.assertEqual(inside["visible_scene_ids"], ["courtyard", "shop", "walkway"])
        self.assertEqual(outside["visible_scene_ids"], inside["visible_scene_ids"])
        self.assertEqual(remote["visible_scene_ids"], ["station"])
        self.assertEqual(outside["held_poses"]["walker"], {"scene_id": "shop", "position": [0, 0, 0], "yaw": 1.5})
        self.assertNotIn(remote["held_poses"]["walker"]["scene_id"], remote["visible_scene_ids"])
        self.assertEqual(simulation["frames"], 91)
        self.assertEqual(remote["end_frame"], 91)

    def test_previous_proxy_format_is_rendered_once_in_current_format(self):
        world = {
            "scenes": [{"id": "shop"}, {"id": "walkway"}],
            "entities": [
                {"id": "music_box", "scene_id": "shop", "kind": "prop", "color": "#23a58b",
                 "parts": [{"id": "lid"}, {"id": "body"}, {"id": "winding_key"}]},
                {"id": "stamp", "scene_id": "shop", "kind": "prop", "color": "#a552af"},
                {"id": "parcel", "scene_id": "shop", "kind": "prop", "color": "#d0753b"},
                {"id": "lamp", "scene_id": "shop", "kind": "prop", "color": "#d3c1a7"},
            ],
        }
        plan = {"duration": 4, "shots": [
            {"start_frame": 0, "scene_id": "shop", "camera": [{"frame": 0}], "tracks": [],
             "identity_ids": ["music_box", "stamp"]},
            {"start_frame": 48, "scene_id": "walkway", "camera": [{"frame": 48}], "tracks": [
                {"entity_id": "music_box", "keys": [{"frame": 48}]},
                {"entity_id": "parcel", "keys": [{"frame": 48}]},
            ]},
        ]}

        def render(simulation, data, video, camera):
            data.write_text(json.dumps(simulation), encoding="utf-8")
            video.write_bytes(b"current")
            camera.write_text("{}", encoding="utf-8")

        with TemporaryDirectory() as directory:
            attempt = Path(directory)
            (attempt / "simulation").mkdir()
            (attempt / "simulation" / "scene.json").write_text("{}", encoding="utf-8")
            (attempt / "camera_trajectory.json").write_text("{}", encoding="utf-8")
            (attempt / "proxy.mp4").write_bytes(b"old")
            manifest = attempt / "proxy_manifest.json"
            manifest.write_text('{"person_colors": {}, "boxes": []}', encoding="utf-8")

            with patch("movie.geometry._render", side_effect=render) as mocked_render, \
                 patch("movie.geometry.inspect_proxy", return_value=[{"passed": True}, {"passed": True}]):
                proxy = render_proxy(world, plan, attempt)
                self.assertEqual(proxy.read_bytes(), b"current")
                rendered = mocked_render.call_args.args[0]
                self.assertEqual(rendered["world"]["entities"][0]["parts"], world["entities"][0]["parts"])
                self.assertEqual(rendered["shots"][1]["tracks"], plan["shots"][1]["tracks"])
                recorded = json.loads(manifest.read_text(encoding="utf-8"))
                self.assertEqual(recorded["proxy_version"], PROXY_VERSION)
                self.assertEqual(recorded["prop_colors"], {
                    "music_box": "#23a58b", "stamp": "#a552af", "parcel": "#d0753b",
                })
                self.assertEqual(render_proxy(world, plan, attempt), proxy)
                mocked_render.assert_called_once()


if __name__ == "__main__":
    unittest.main()
