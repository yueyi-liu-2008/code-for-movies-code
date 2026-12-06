import copy
import math
import unittest

from movie.camera_clearance import clear_shots


def camera(eye, target, frame=0):
    return {"frame": frame, "position": eye, "target": target, "fov": 50}


def set_and_people():
    floor = {
        "id": "floor",
        "shape": "box",
        "parent_id": None,
        "rotation": [0, 0, 0],
        "position": [0, -0.05, 0],
        "size": [5, 0.1, 4],
    }
    shell = {
        "id": "shell",
        "kind": "architecture",
        "scene_id": "shop",
        "yaw": 0,
        "position": [0, 0, 0],
        "size": [5, 3, 4],
        "parts": [floor],
    }
    people = [
        {
            "id": name,
            "kind": "person",
            "scene_id": "shop",
            "yaw": 0,
            "parts": [],
            "position": xyz,
            "size": [0.52, 1.7, 0.5],
        }
        for name, xyz in [("near-camera", [0, 0, 0.18]), ("speaker", [0, 0, 1.7])]
    ]
    return {
        "scenes": [
            {"id": "shop", "enclosure": {"floor": "shell.floor"}},
            {"id": "yard", "enclosure": None},
        ],
        "entities": [shell, *people],
    }


def view(region, eye, target, frame=0):
    return {"scene_id": region, "camera": [camera(eye, target, frame)], "tracks": []}


class CameraClearanceTests(unittest.TestCase):
    def test_exterior_tracking_lens_stays_outside_connected_glazed_room(self):
        scene = set_and_people()
        # The room has floor bounds but a clear line of sight through its glazing.
        shot = view("yard", [0, 1.5, 0], [0, 1.4, -3.4])
        shot["camera"].append(camera([0.5, 1.5, 0], [0.5, 1.4, -3.4], 48))
        original = copy.deepcopy(shot["camera"])
        clear_shots([shot], scene)
        for authored, new in zip(original, shot["camera"]):
            self.assertEqual(authored["target"], new["target"])
            self.assertEqual(authored["frame"], new["frame"])
            x, _, z = new["position"]
            self.assertTrue(abs(x) > 2.5 or abs(z) > 2.0)
        self.assertAlmostEqual(shot["camera"][1]["position"][0] - shot["camera"][0]["position"][0], 0.5)

    def test_untracked_foreground_head_does_not_fill_interaction(self):
        scene = set_and_people()
        shot = view("shop", [0, 1.55, 0], [0, 1.43, 1.7])
        authored = copy.deepcopy(shot["camera"][0])
        clear_shots([shot], scene)
        new = shot["camera"][0]
        self.assertEqual(new["target"], authored["target"])
        head = [0, 1.7 * 0.88, 0.18]
        self.assertLess(math.dist(authored["position"], head), 0.25)
        self.assertGreater(math.dist(new["position"], head), 1.1)

    def test_continued_first_shot_keeps_camera_while_later_cut_is_cleared(self):
        scene = set_and_people()
        first = view("shop", [0, 1.55, 0], [0, 1.43, 1.7])
        first["camera"].append(camera([0.1, 1.55, 0], [0, 1.43, 1.7], 18))
        first["description"] = "Continuous close-up."
        second = view("yard", [0, 1.5, 0], [0, 1.4, -3.4], 30)
        saved_first, saved_second = copy.deepcopy(first), copy.deepcopy(second)
        clear_shots([first, second], scene, continued=True)
        self.assertEqual(first, saved_first)
        self.assertNotEqual(second["camera"][0]["position"], saved_second["camera"][0]["position"])
        self.assertEqual(second["camera"][0]["frame"], 30)

    def test_locked_two_shot_keeps_both_performers_in_front_of_the_final_lens(self):
        scene = set_and_people()
        shot = view("shop", [0.08, 1.55, 0.22], [0, 1, 1.6])
        shot["description"] = "Locked medium-wide two-shot at the table."
        for e in scene["entities"][1:]:
            shot["tracks"].append(
                {"entity_id": e["id"], "keys": [{"frame": 0, "position": e["position"], "yaw": 0}]}
            )
        clear_shots([shot], scene)
        key = shot["camera"][-1]
        eye = key["position"]
        forward = [b - a for a, b in zip(eye, key["target"])]
        forward = [v / math.hypot(*forward) for v in forward]
        for e in scene["entities"][1:]:
            head = [e["position"][0], 1.65, e["position"][2]]
            delta = [b - a for a, b in zip(eye, head)]
            depth = sum(a * b for a, b in zip(delta, forward))
            self.assertGreater(depth, 0.6)
            self.assertGreater(math.dist(eye, head), 0.8)
