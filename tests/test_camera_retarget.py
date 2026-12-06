import math
import unittest

from movie.camera_retarget import retarget_first_shot
from movie.pipeline import InvalidModelData


def key(frame, position, target, fov=45):
    return {"frame": frame, "position": position, "target": target, "fov": fov}


class CameraRetargetTests(unittest.TestCase):
    def test_moving_subject_orbit_retains_world_motion_and_second_shot(self):
        track = {"entity_id": "subject", "keys": [
            {"frame": 0, "position": [0, 0, 0], "yaw": 0},
            {"frame": 24, "position": [10, 0, 0], "yaw": 0}]}
        source = {"shots": [{"scene_id": "a", "tracks": [track], "camera": [
            key(0, [0, 1, 4], [0, 1, 0]), key(24, [14, 1, 0], [10, 1, 0], 35)]},
            {"scene_id": "b", "start_frame": 25, "camera": [key(25, [2, 3, 4], [0, 0, 0])]}]}
        fit = key(0, [2, 2, 0], [0, 1, 0], 60)
        plan = retarget_first_shot(source, fit)
        self.assertEqual(plan["shots"][0]["camera"][0], fit)
        self.assertEqual(plan["shots"][1], source["shots"][1])
        self.assertEqual(plan["shots"][0]["tracks"], [track])
        self.assertEqual(source["shots"][0]["camera"][0]["position"], [0, 1, 4])
        terminal = plan["shots"][0]["camera"][-1]
        for expected, value in zip([10, 2, -2], terminal["position"]):
            self.assertAlmostEqual(expected, value)
        for expected, value in zip([10, 1, 0], terminal["target"]):
            self.assertAlmostEqual(expected, value)
        self.assertAlmostEqual(math.tan(math.radians(terminal["fov"] / 2)),
                               math.tan(math.radians(17.5)) * math.tan(math.radians(30)) / math.tan(math.radians(22.5)))

    def test_tripod_pan_retains_angular_travel_and_measured_off_center_aim(self):
        source = {"shots": [{"scene_id": "a", "tracks": [], "camera": [
            key(0, [0, 1, 4], [0, 1, 0]), key(10, [0, 1, 4], [-4, 1, 4])]}]}
        fit = key(0, [3, 2, 1], [5, 2, 3])
        target = retarget_first_shot(source, fit)["shots"][0]["camera"]
        self.assertEqual(target[0], fit)
        self.assertEqual(target[1]["position"], fit["position"])
        self.assertAlmostEqual(target[1]["target"][0], 5)
        self.assertAlmostEqual(target[1]["target"][2], -1)

    def test_wall_crossing_is_rejected_between_valid_endpoints(self):
        source = {"shots": [{"scene_id":"room", "camera":[
            key(0, [-3, 1, 3], [0, 1, 0]), key(12, [3, 1, 3], [0, 1, 0])]}]}
        wall = {"kind": "architecture","id":"wall","scene_id":"room","yaw":0,
                "position":[0, 0, 6],"parts":[{"id":"panel","parent_id":None,"position":[0, 1, 0],
                "rotation":[0, 0, 0],"shape":"box","size":[.1, 4, .5]}]}
        world = {"scenes":[{"id":"room"}], "entities":[wall]}
        fit = key(0, [-6, 1, 6], [0, 1, 0])
        with self.assertRaisesRegex(InvalidModelData,"intersects modeled architecture"):
            retarget_first_shot(source, fit, staging=world)


if __name__ == "__main__":
    unittest.main()
