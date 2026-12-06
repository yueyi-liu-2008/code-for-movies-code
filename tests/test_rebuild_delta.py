import unittest
from pathlib import Path
from unittest.mock import patch

from movie.rebuild import _footage_timeline
from movie.rebuild_delta import _blocked, _blocking_boxes, _resting_position, _retime


class RebuildDeltaTests(unittest.TestCase):
    def test_retime_uses_decoded_cuts_and_duration(self):
        segment = {
            "duration": 4,
            "shots": [{"start_frame": 0, "scene_id": "a"}, {"start_frame": 48, "scene_id": "b"}],
        }
        with patch("movie.rebuild.inspect_video", return_value=(108, [53])):
            timeline, count, cuts = _footage_timeline(segment, Path("real.mp4"))
        guide = {
            **segment,
            "opening_frame": {"description": "", "reference_ids": []},
            "shots": [
                {**s, "tracks": [], "camera": [{"frame": s["start_frame"]}]} for s in segment["shots"]
            ],
        }
        plan, samples, proxy_frames = _retime(guide, timeline, count)
        self.assertEqual(cuts, [53])
        self.assertEqual(plan["shots"][1]["camera"][0]["frame"], 53)
        self.assertIn((0, 52), samples)
        self.assertIn((1, 53), samples)
        self.assertEqual(proxy_frames[-1], 95)
        self.assertEqual(samples[-1], (1, 107))

    def test_camera_cannot_see_landmark_through_solid_wall(self):
        wall = {
            "kind": "architecture",
            "position": [0, 0, 0],
            "yaw": 0,
            "parts": [
                {
                    "id": "wall",
                    "parent_id": None,
                    "position": [0, 1, 0],
                    "rotation": [0, 0, 0],
                    "shape": "box",
                    "size": [2, 2, 0.1],
                }
            ],
        }
        boxes = _blocking_boxes([wall])
        self.assertTrue(_blocked([0, 1, 1], [0, 1, -1], boxes))
        self.assertFalse(_blocked([1.3, 1, 1], [1.3, 1, -1], boxes))

    def test_observed_prop_is_supported_and_entirely_inside_surface(self):
        camera = {"position": [0, 2, 3], "target": [0, 0.5, 0], "fov": 50}
        obj = {"size": [0.4, 0.3, 0.2]}
        support = {"position": [0, 0, 0], "size": [1, 0.8, 1], "yaw": 0}
        pos = _resting_position(0.99, 0.8, camera, obj, support, [0, 0.8, 0])
        self.assertEqual(pos[1], 0.8)
        self.assertLessEqual(abs(pos[0]), 0.3)
        self.assertLessEqual(abs(pos[2]), 0.3)
