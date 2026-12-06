import math
import unittest
from unittest.mock import Mock

from movie.block_agent import _camera_cue, block
from movie.pipeline import InvalidModelData
from movie.rebuild_delta import _blocked, _blocking_boxes


def scene():
    actor = {
        "id": "reader",
        "kind": "person",
        "position": [0, 0, 0],
        "size": [0.5, 1.7, 0.4],
        "yaw": 0,
        "scene_id": "yard",
        "parts": [],
    }
    return {"scenes": [{"id": "yard", "enclosure": None}], "entities": [actor], "connections": []}


def exercise(rows, script="Reader stands.", duration=2, staging=None, previous=None):
    src = {"scene_id": "yard", "start_frame": 0, "description": script, "identity_ids": ["reader"]}
    c = {
        "segment": {"shots": [src], "duration": duration},
        "entry_transition": "continue" if previous else "cut",
    }
    if previous:
        c["previous_proxy_end_camera"] = previous
    a = Mock()
    a._request.return_value = {"shots": [{"c": rows, "m": []}], "opening": "Stand by the gate."}
    shots, _ = block(a, c, staging or scene(), [])
    return shots[0]["camera"]


class CameraMoves(unittest.TestCase):
    def test_dolly_arc_pedestal_are_real_camera_translation(self):
        dolly = exercise([[0, "dolly", "reader", "S", 3.0, 1.5, 30]])
        self.assertEqual([dolly[0]["frame"], dolly[-2]["frame"], dolly[-1]["frame"]], [0, 30, 47])
        self.assertEqual(dolly[-2]["position"], dolly[-1]["position"])
        self.assertEqual({k["fov"] for k in dolly}, {44})
        self.assertAlmostEqual(dolly[0]["position"][2], 3)
        self.assertAlmostEqual(dolly[-1]["position"][2], 1.5)
        self.assertTrue(all(a["position"][2] >= b["position"][2] for a, b in zip(dolly, dolly[1:])))
        out = exercise([[0, "dolly", "reader", "N", 1.5, 3]])
        self.assertGreater(
            math.dist(out[-1]["position"], out[-1]["target"]),
            math.dist(out[0]["position"], out[0]["target"]),
        )
        arc = exercise([[0, "arc", "reader", "S", 2.0, 90]])
        self.assertGreater(len(arc), 4)
        for k in arc:
            self.assertAlmostEqual(math.hypot(k["position"][0], k["position"][2]), 2)
        self.assertAlmostEqual(arc[-1]["position"][0], 2)
        ped = exercise([[0, "pedestal", "reader", "S", 2.0, -0.4]])
        self.assertEqual({(k["position"][0], k["position"][2]) for k in ped}, {(0, 2)})
        self.assertAlmostEqual(ped[-1]["position"][1] - ped[0]["position"][1], -0.4)

    def test_tripod_angles_hold_one_position_even_in_continuation(self):
        prior = {"position": [0.3, 1.4, 1.9], "target": [-0.1, 1.3, 0.05], "fov": 47}
        for op, angle in (("tilt", 18), ("pan", -35)):
            keys = exercise([[0, op, "reader", "S", 3, angle, 20]], previous=prior)
            self.assertEqual({tuple(k["position"]) for k in keys}, {tuple(prior["position"])})
            self.assertEqual({k["fov"] for k in keys}, {47})
            eye = prior["position"]
            a = [b - c for b, c in zip(keys[0]["target"], eye)]
            b = [u - v for u, v in zip(keys[-1]["target"], eye)]
            if op == "pan":
                self.assertAlmostEqual(a[1], b[1])
                turn = math.atan2(a[0], a[2]) - math.atan2(b[0], b[2])
                self.assertAlmostEqual(math.degrees(math.atan2(math.sin(turn), math.cos(turn))), angle)
            else:
                pitch = lambda v: math.degrees(math.atan2(v[1], math.hypot(v[0], v[2])))
                self.assertAlmostEqual(pitch(b) - pitch(a), angle)
            self.assertEqual(keys[-1]["target"], keys[-2]["target"])

    def test_script_cues_and_explicit_camera_priority(self):
        staged = scene()
        for txt, operation in (
            ("Slow dolly in on reader.", "dolly"),
            ("Camera pedestal down by 0.5 m.", "pedestal"),
            ("Arc around reader by 55 degrees.", "arc"),
            ("镜头向上摇18度。", "tilt"),
            ("镜头向左摇25度。", "pan"),
            ("摄影机前推。", "dolly"),
        ):
            shot = {"scene_id": "yard", "description": txt, "identity_ids": ["reader"]}
            cue = _camera_cue(shot, staged["entities"], [])
            self.assertEqual(cue[0], operation)
            self.assertGreater(len(exercise([], txt)), 2)
        authored = [[0, 2, 1.2, 3, 0, 1.3, 0, 37]]
        keys = exercise(authored, "Camera dolly in on reader.")
        self.assertEqual([(k["position"], k["fov"]) for k in keys], [([2, 1.2, 3], 37)])
        multi = {
            "scene_id": "yard",
            "description": "Dolly in on the reader, then pan right in a close-up on their hands.",
            "identity_ids": ["reader"],
        }
        self.assertEqual(_camera_cue(multi, staged["entities"], []), [])
        with self.assertRaises(InvalidModelData):
            exercise([[0, "arc", "reader", "S", 2, 600]])
        with self.assertRaises(InvalidModelData):
            exercise([[0, "pan", "reader", "S", 2, 20, 48]])

    def test_blocked_rail_chooses_one_coherent_clear_path(self):
        staged = scene()
        part = {
            "id": "slab",
            "parent_id": None,
            "shape": "box",
            "position": [0, 1, 0],
            "size": [0.5, 2, 0.18],
            "rotation": [0, 0, 0],
        }
        staged["entities"].append(
            {
                "id": "panel",
                "kind": "architecture",
                "scene_id": "yard",
                "position": [0, 0, 1.3],
                "size": [0.5, 2, 0.18],
                "yaw": 0,
                "parts": [part],
            }
        )
        keys = exercise([[0, "dolly", "reader", "S", 2.0, 0.8]], staging=staged)
        boxes = _blocking_boxes(staged["entities"])
        self.assertTrue(all(not _blocked(k["position"], k["target"], boxes) for k in keys))
        self.assertTrue(
            all(not _blocked(a["position"], b["position"], boxes) for a, b in zip(keys, keys[1:]))
        )
