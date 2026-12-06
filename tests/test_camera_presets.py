import unittest
from unittest.mock import Mock

from movie.block_agent import _camera_cue, _preset_rows, block


def prop(eid, kind, position, size, scene="shop"):
    return {
        "id": eid,
        "kind": kind,
        "position": position,
        "size": size,
        "yaw": 0,
        "parts": [],
        "scene_id": scene,
    }


class CameraPresetTests(unittest.TestCase):
    def setUp(self):
        self.actor = prop("performer", "person", [0, 0, 0], [0.5, 1.7, 0.4])
        self.obj = prop("instrument", "prop", [0, 1, 0.3], [0.22, 0.12, 0.13])
        self.entities = [self.actor, self.obj, prop("shell", "architecture", [0, 0, 0], [4, 3, 5])]
        self.shot = {
            "description": "Locked hand close-up on the instrument.",
            "identity_ids": ["performer", "instrument"],
            "start_frame": 0,
            "scene_id": "shop",
        }

    def test_hand_insert_stays_locked_and_faces_its_owner(self):
        self.assertEqual(_camera_cue(self.shot, self.entities, []), ["insert", "instrument", "performer"])
        a = Mock()
        a._request.return_value = {
            "opening": "Hands and instrument.",
            "shots": [
                {
                    "c": [],
                    "m": [
                        {"id": "instrument", "k": [[0, "xyz", 0, 1, 0.3, 0], [30, "xyz", 0.05, 1, 0.30, 0]]}
                    ],
                }
            ],
        }
        shots, opening = block(
            a,
            {"segment": {"duration": 3, "shots": [self.shot]}, "entry_transition": "cut"},
            {"entities": self.entities, "connections": []},
            [],
        )
        self.assertEqual(len(shots[0]["camera"]), 1)
        cam = shots[0]["camera"][0]
        self.assertGreater(cam["position"][2], cam["target"][2])
        self.assertEqual(a._request.call_count, 1)

    def test_station_promotes_pair_and_holds_new_support(self):
        cue = ["station", "door", "performer", "companion", "instrument"]
        keys = [{"frame": x, "position": [x, 0, 0], "yaw": 0} for x in (0, 18, 48)]
        motion = [
            {"entity_id": self.actor["id"], "keys": keys},
            {"entity_id": self.obj["id"], "keys": keys},
        ]
        rows = _preset_rows([], cue, motion, 0, 72, self.entities)
        self.assertEqual(
            rows,
            [
                [0, "from", "door", "performer", "M"],
                [36, "from", "door", "performer+companion", "M"],
                [48, "from", "door", "instrument", "M"],
            ],
        )

    def test_custom_instructions_and_offscreen_named_subject_remain_available(self):
        actor = prop("returning", "person", [9, 0, 9], [0.5, 1.8, 0.4], "other")
        shot = {**self.shot, "description": "Unusual rising crane on returning.", "identity_ids": []}
        a = Mock()
        raw = [[0, 2, 1, 1, 0, 1, 0, 45], [18, 1, 5, 1, 0, 0, 0, 55]]
        a._request.return_value = {"opening": "Crane shot.", "shots": [{"c": raw, "m": []}]}
        result, _ = block(
            a,
            {"segment": {"duration": 2, "shots": [shot]}, "entry_transition": "cut"},
            {"entities": [*self.entities, actor], "connections": []},
            [],
        )
        self.assertEqual(len(result[0]["camera"]), 2)
        self.assertIn("returning", a._request.call_args.args[1])
        self.assertEqual(_camera_cue(shot, [*self.entities, actor], []), [])
