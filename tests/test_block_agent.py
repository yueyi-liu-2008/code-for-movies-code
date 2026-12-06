import math
import unittest
from unittest.mock import Mock

from movie.block_agent import block
from movie.pipeline import InvalidModelData


def entity(name, kind, xyz, size, scene="room"):
    return {
        "id": name,
        "kind": kind,
        "scene_id": scene,
        "position": xyz,
        "size": size,
        "yaw": 0,
        "parts": [],
    }


def shot(start=0, ids=(), scene="room"):
    return {"start_frame": start, "scene_id": scene, "description": "A shot", "identity_ids": list(ids)}


def call(shots, drafts, entities=(), **context):
    inputs = {
        "segment": {"prompt": "Two friends arrive", "duration": 4, "shots": shots},
        "entry_transition": "cut",
        **context,
    }
    agent = Mock()
    agent._request.return_value = {"shots": drafts, "opening": "Faces seen from the door."}
    result, opening = block(
        agent, inputs, {"entities": list(entities), "connections": []}, ["poster", "prior frame"]
    )
    return result, opening, agent._request


FIXED = [0, -1, 1.5, 3, 0, 1.5, 0, 44]


class BlockingTests(unittest.TestCase):
    def test_follow_and_hold_carried_prop_then_place_on_support(self):
        cast = [
            entity("performer", "person", [0, 0, 0], [0.6, 1.8, 0.4]),
            entity("box", "prop", [0, 0, 0], [0.2, 0.2, 0.2]),
            entity("table", "architecture", [1, 0, -1], [1, 1.2, 1]),
            entity("witness", "person", [2, 0, 0], [0.6, 1.8, 0.4]),
        ]
        sources = [shot(0, ["performer", "box", "witness"]), shot(48, ["box", "performer"])]
        first = {
            "c": [[0, "0+3", "S", "M"]],
            "m": [
                {
                    "id": 1,
                    "a": "Carry then place on table",
                    "k": [[0, "carry", 0, 0.2, 1, 0.1], [30, "on", 2]],
                },
                {
                    "id": 0,
                    "a": "Cross the room",
                    "k": [[0, "xyz", 0, 0, 0, 0], [20, "xyz", 1, 0, 0, math.pi / 2]],
                },
            ],
        }
        second = {"c": [FIXED], "m": []}
        shots, opening, _ = call(sources, [first, second], cast)
        self.assertTrue(opening)
        tracks = {s["entity_id"]: s["keys"] for s in shots[0]["tracks"]}
        self.assertEqual([k["frame"] for k in tracks["box"]], [0, 20, 23, 30])
        self.assertEqual(tracks["box"][0]["position"], [0.2, 1, 0.1])
        for actual, expected in zip(tracks["box"][1]["position"], [1.1, 1, -0.2]):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(tracks["box"][-1]["position"], [1, 1.2, -1])
        self.assertEqual(tracks["witness"][0]["position"], [2, 0, 0])
        self.assertEqual(shots[0]["camera"][0]["target"][0], 1)
        self.assertGreater(shots[0]["camera"][0]["position"][2], shots[0]["camera"][0]["target"][2])
        self.assertEqual(shots[0]["camera"][-1]["target"][0], 1.5)
        self.assertEqual(shots[1]["camera"][0]["frame"], 48)
        self.assertEqual(shots[1]["tracks"][0]["keys"], [{**tracks["box"][-1], "frame": 48}])

    def test_empty_stationary_location_and_continuous_opening(self):
        previous = {"frame": 65, "position": [3, 2, 1], "target": [0, 0, 0], "fov": 51}
        shots, _, request = call(
            [shot()],
            [{"c": [FIXED], "m": []}],
            [],
            entry_transition="continue",
            previous_proxy_end_camera=previous,
            previous_end_frame_attachment=2,
        )
        self.assertEqual(shots[0]["tracks"], [])
        self.assertEqual(shots[0]["camera"][0], {**previous, "frame": 0})
        self.assertEqual(request.call_args.args[3], ["prior frame"])

    def test_anchored_pan_keeps_eye_interior_as_its_focus_moves(self):
        cast = [
            entity("room", "architecture", [0, 0, 0], [5, 3, 5]),
            entity("threshold", "architecture", [0, 0, -2], [1, 2, 0.2]),
            entity("actor", "person", [0, 0, -1.8], [0.6, 1.8, 0.4]),
        ]
        motion = [{"id": 2, "a": "", "k": [[0, "xyz", 0, 0, -1.8, 0], [80, "xyz", 1, 0, 1, 1]]}]
        shots, _, _ = call([shot(0, ["actor"])], [{"c": [[0, "from", 1, 2, "M"]], "m": motion}], cast)
        camera = shots[0]["camera"]
        self.assertEqual([camera[0]["frame"], camera[-1]["frame"]], [0, 80])
        self.assertTrue(all(k["position"] == camera[0]["position"] for k in camera))
        self.assertGreater(camera[0]["position"][2], -2)
        self.assertNotEqual(camera[0]["target"], camera[1]["target"])

    def test_schema_limits_tracks_to_stable_people_and_props(self):
        cast = [
            entity("wall", "architecture", [0, 0, -3], [4, 3, 0.1]),
            entity("person", "person", [0, 0, 0], [0.5, 1.7, 0.4]),
        ]
        shots, _, req = call(
            [shot()],
            [{"c": [[0, "person", "back", "wall", "M"]], "m": [{"id": "person", "a": "", "k": []}]}],
            cast,
        )
        schema = req.call_args.args[2]["properties"]["shots"]["items"]["properties"]["m"]
        self.assertEqual(schema["items"]["properties"]["id"], {"type": "string", "enum": ["person"]})
        self.assertGreater(shots[0]["camera"][0]["position"][2], 0)
        with self.assertRaisesRegex(InvalidModelData, "Fixed architecture"):
            call([shot()], [{"c": [FIXED], "m": [{"id": "wall", "a": "", "k": []}]}], cast)

    def test_malformed_motion_and_camera(self):
        cast = [
            entity("a", "person", [0, 0, 0], [0.6, 1.8, 0.4]),
            entity("b", "prop", [0, 0, 0], [0.2, 0.2, 0.2]),
        ]
        for camera, motion in [
            ([[]], []),
            ([[6, 0, "N", "M"]], []),
            ([FIXED], [{"id": 1, "a": "", "k": [[96, "on", 0]]}]),
            (
                [FIXED],
                [{"id": 1, "a": "", "k": [[0, "carry", 0]]}, {"id": 0, "a": "", "k": [[0, "carry", 1]]}],
            ),
            ([[0, 5, "N", "M"]], []),
        ]:
            with self.subTest(camera=camera, motion=motion), self.assertRaises(InvalidModelData):
                call([shot()], [{"c": camera, "m": motion}], cast)

    def test_require_placement_when_entering_a_different_region(self):
        cast = [entity("actor", "person", [0, 0, 0], [0.6, 1.8, 0.4])]
        source = [shot(0, ["actor"], "yard")]
        with self.assertRaisesRegex(InvalidModelData, "explicitly at the cut"):
            call(source, [{"c": [FIXED], "m": []}], cast)
        shots, _, _ = call(
            source,
            [{"c": [[0, 0, "N", "M"]], "m": [{"id": 0, "a": "emerge", "k": [[0, "xyz", 0, 0, 3, 0]]}]}],
            cast,
        )
        self.assertEqual(shots[0]["tracks"][0]["keys"][0]["position"], [0, 0, 3])

    def test_camera_stays_on_visible_side_of_wall(self):
        actor = entity("actor", "person", [0, 0, 0], [0.6, 1.8, 0.4])
        wall = entity("wall", "architecture", [0, 0, 1], [4, 3, 0.1])
        wall["parts"] = [
            {
                "id": "panel",
                "parent_id": None,
                "rotation": [0, 0, 0],
                "shape": "box",
                "position": [0, 1.5, 0],
                "size": [4, 3, 0.1],
            }
        ]
        shots, _, _ = call([shot(0, ["actor"])], [{"c": [[0, 0, "S", 3]], "m": []}], [actor, wall])
        self.assertGreater(shots[0]["camera"][0]["position"][2], 0)
        self.assertLess(shots[0]["camera"][0]["position"][2], 0.95)

    def test_block_requests_high_detail_with_boundary_and_locks_reference_camera(self):
        actor = entity("actor", "person", [0, 0, 0], [0.5, 1.7, 0.4])
        ref_cam = {"position": [0.0, 1.2, 3.6], "target": [0.0, 1.0, 0.0], "fov": 36.0}
        src = [
            {
                "start_frame": 0,
                "scene_id": "room",
                "description": "Exact same camera position, angle, and framing as Segment 1.",
                "identity_ids": ["actor"],
            }
        ]
        shots, _, req = call(
            src,
            [{"c": [[0, "actor", "S", "W"]], "m": []}],
            [actor],
            previous_end_frame_attachment=2,
            reference_cameras={"segment_01": ref_cam},
        )
        self.assertEqual(req.call_args.args[4], "high")
        self.assertEqual(shots[0]["camera"][0]["position"], ref_cam["position"])
        self.assertEqual(shots[0]["camera"][0]["fov"], 36.0)

        _, _, req_no_boundary = call(src, [{"c": [FIXED], "m": []}], [actor])
        self.assertEqual(req_no_boundary.call_args.args[4], "low")

    def test_camera_cue_skips_insert_for_chest_up_person_and_rejects_head_crop(self):
        from movie.block_agent import _camera_cue

        actor = entity("actor", "person", [0.0, 0.0, 0.0], [0.5, 1.7, 0.35])
        bread = entity("loaf", "prop", [0.0, 0.9, -0.35], [0.25, 0.15, 0.2])
        counter = entity("counter", "architecture", [0.0, 0.0, -0.4], [1.6, 0.9, 0.7])
        chest_shot = {
            "start_frame": 0,
            "scene_id": "room",
            "description": "Close-up across the counter framing Actor from the chest up with the oven in the background behind Actor.",
            "identity_ids": ["actor", "loaf"],
        }
        self.assertEqual(_camera_cue(chest_shot, [actor, bread, counter], []), [])

        steep_cam = [0, 0.0, 1.25, -1.0, 0.0, 0.90, -0.35, 42]
        with self.assertRaisesRegex(InvalidModelData, "head/face above the top edge"):
            call([chest_shot], [{"c": [steep_cam], "m": []}], [actor, bread, counter])


if __name__ == "__main__":
    unittest.main()
