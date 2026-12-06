import json
import math
import unittest
from unittest.mock import Mock

from movie.block_agent import _sample, block, frame_zero_layout
from movie.camera_clearance import clear_shots
from movie.pipeline import InvalidModelData
from movie.vehicle_camera import cue


LOW = "Track backward from the car's own front-right, half a meter above the gravel."
PASS = "Start directly behind, overtake on its own right and reach dead center ahead by local second 6. Match speed."


def make_car(right_label_sign=1, forward=(0, 1)):
    fx, fz = forward

    def part(name, x, z):
        return {
            "id": name,
            "parent_id": "",
            "position": [fz * x + fx * z, 0.6, fz * z - fx * x],
            "rotation": [0, 0, 0],
        }

    return {
        "id": "test_car",
        "label": "Test car",
        "kind": "prop",
        "scene_id": "track",
        "yaw": 0,
        "position": [0, 0, 0],
        "size": [4.1, 1.4, 1.8] if fx else [1.8, 1.4, 4.1],
        "parts": [
            part("left_headlight", -0.7 * right_label_sign, 2),
            part("right_headlight", 0.7 * right_label_sign, 2),
            part("rear_wing", 0, -2),
        ],
    }


def solve(description, car, end, duration, stop=None, captured=None):
    shot = {
        "start_frame": 0,
        "identity_ids": [car["id"]],
        "scene_id": "track",
        "description": description,
    }
    staging = {"entities": [car], "connections": [], "scenes": [{"id": "track"}]}
    agent = Mock()
    keys = [[0, "xyz", *car["position"], 0], [duration * 24 - 1, "xyz", *end, 0]]
    if stop:
        keys.insert(1, [stop, "xyz", *end, 0])
    agent._request.return_value = {
        "opening": "Soft light in the opening frame.",
        "shots": [{"c": [[0, 0, 0.5, 0, 0, 1, 0, 1.25]], "m": [{"id": car["id"], "k": keys}]}],
    }
    shots, opening = block(
        agent,
        {"segment": {"duration": duration, "shots": [shot]}, "entry_transition": "cut"},
        staging,
        [],
    )
    if captured is not None:
        captured.append(agent._request.call_args.args[1])
    clear_shots(shots, staging)
    return shots[0], opening


class VehicleCameraTests(unittest.TestCase):
    def test_current_subject_drives_generic_prompt_and_only_first_pose_reaches_still(self):
        subject = {**make_car(), "id": "survey_unit", "label": "Survey unit", "parts": []}
        script = (
            "Start directly behind the survey unit. Overtake on its own left and reach dead "
            "center ahead by local second 4. Match speed."
        )
        captured = []
        shot, opening = solve(script, subject, [20, 0, 0], 5, captured=captured)
        request = captured[0]
        system, payload = request.rsplit("\n", 1)
        control = json.loads(payload)["shots"][0][-1]
        self.assertEqual(control["space"], "travel")
        self.assertEqual(control["subject"], "survey_unit")
        self.assertEqual(control["bearing_deg"], [-180, 0])
        self.assertEqual(control["arrive_s"], 4)
        self.assertEqual(shot["tracks"][0]["keys"][-1]["yaw"], 0)
        self.assertEqual(
            opening, "Soft light in the opening frame."
        )  # The model response is returned verbatim.
        self.assertIn("frame 0", system)
        self.assertNotRegex(
            request.lower(), r"windshield|rear wing|wheel|road|pass_right|front_right_low"
        )
        layout = json.loads(frame_zero_layout(shot).removeprefix("Frame 0 spatial layout "))
        self.assertEqual(
            layout["subject_origins"],
            [{"id": "survey_unit", "origin_m": [0, 0, 0], "view_relative_to_travel": "rear"}],
        )
        self.assertNotEqual(layout["eye_m"], shot["camera"][-1]["position"])
        self.assertNotIn("ahead", str(layout))

    def test_front_right_half_meter_and_degrees_override_model_fov(self):
        shot, opening = solve(LOW, make_car(), [0, 0, 24], 5)
        self.assertEqual(opening, "Soft light in the opening frame.")
        self.assertIn('"view_relative_to_travel":"front-right"', frame_zero_layout(shot))
        for camera in shot["camera"]:
            pos, _ = _sample(shot["tracks"][0]["keys"], camera["frame"])
            x, y, z = [a - b for a, b in zip(camera["position"], pos)]
            self.assertLess(x, -1)
            self.assertAlmostEqual(y, 0.5)
            self.assertGreater(z, 2)
            self.assertEqual(camera["fov"], 54)

    def test_pass_holds_for_last_second_while_vehicle_moves(self):
        shot, opening = solve(PASS, make_car(right_label_sign=-1), [25, 0, 0], 7, stop=144)
        self.assertEqual(opening, "Soft light in the opening frame.")
        layout = frame_zero_layout(shot)
        self.assertIn('"view_relative_to_travel":"rear"', layout)
        self.assertNotIn("rear wing", layout)
        motion = shot["tracks"][0]["keys"]
        rel = {}
        for cam in shot["camera"]:
            pos, yaw = _sample(motion, cam["frame"])
            self.assertAlmostEqual(yaw, math.pi / 2)
            self.assertEqual(cam["fov"], 48)
            rel[cam["frame"]] = [a - b for a, b in zip(cam["position"], pos)]
        self.assertLess(rel[0][0], -7)
        self.assertGreater(rel[33][0], rel[0][0] + 2)
        self.assertGreater(rel[90][2], 3.5)
        self.assertGreater(rel[144][0], 3.5)
        self.assertAlmostEqual(rel[144][2], 0)
        for a, b in zip(rel[144], rel[167]):
            self.assertAlmostEqual(a, b)
        self.assertGreater(math.dist(_sample(motion, 144)[0], _sample(motion, 167)[0]), 2)

    def test_pass_right_projects_nose_right_regardless_of_model_axes_or_labels(self):
        for forward in ((0, 1), (0, -1), (1, 0)):
            for right_label_sign in (-1, 1):
                with self.subTest(forward=forward, right_label_sign=right_label_sign):
                    shot, _ = solve(PASS, make_car(right_label_sign, forward), [0, 0, -25], 7)
                    camera = next(key for key in shot["camera"] if key["frame"] == 90)
                    eye, target = camera["position"], camera["target"]
                    pos, yaw = _sample(shot["tracks"][0]["keys"], 90)
                    self.assertGreater(eye[0] - pos[0], 3.5)
                    fx, fz = forward
                    nose_x = fx * math.cos(yaw) + fz * math.sin(yaw)
                    nose_z = fz * math.cos(yaw) - fx * math.sin(yaw)
                    # Top-down projection onto the horizontal right axis of the camera.
                    projected_nose = nose_x * (eye[2] - target[2]) + nose_z * (target[0] - eye[0])
                    self.assertGreater(projected_nose, 0)

    def test_does_not_infer_car_movement_or_override_unrelated_camera(self):
        with self.assertRaises(InvalidModelData):
            solve(PASS, make_car(), [0, 0, 0], 7)
        shot = {"description": "Track the running dog from behind.", "scene_id": "track"}
        self.assertEqual(cue(shot, [make_car()]), [])
        shot["description"] = LOW
        self.assertEqual(cue(shot, [make_car(), {**make_car(), "id": "second_car"}]), [])
