import copy
import json
import shutil
import subprocess
import unittest
from pathlib import Path

from movie.bootstrap_agent import _furniture
from movie.geometry import build_simulation
from movie.node_runtime import resolve_node_binary


ROOT = Path(__file__).resolve().parents[1]


def sample():
    world = {"scenes": [{"id": "room"}, {"id": "park"}], "entities": []}
    for name, x in (("ada", -.44), ("ben", .44)):
        size = [.45, 1.7, .32]
        world["entities"].append({
            "id": name, "scene_id": "room", "kind": "person", "color": "#348be1",
            "size": size, "position": [x, 0, 0], "yaw": 0,
            "parts": _furniture("person", size, 0, 0),
        })
    size = [.15, .08, .14]
    world["entities"].append({
        "id": "flask", "scene_id": "room", "kind": "prop", "color": "#239a58", "size": size,
        "position": [0, 1.06, .06], "yaw": 0, "parts": _furniture("solid", size, 0, 0),
    })
    def shot(start, description, keys):
        return {"start_frame": start, "scene_id": "room", "identity_ids": ["ada", "ben", "flask"],
                "camera": [{"frame": start}], "description": description,
                "tracks": [{"entity_id": "flask", "keys": [
                    {"frame": frame, "position": [x, 1.06, .06], "yaw": 0} for frame, x in keys]}]}
    return world, {"duration": 3, "shots": [
        shot(0, "Ada hands the flask to Ben.", [(0, -.34), (20, 0), (39, .34)]),
        shot(40, "Ben holds it close.", [(40, .34), (71, .34)]),
    ]}


class HandoffTests(unittest.TestCase):
    def test_track_transfer_and_continued_grip_preserve_editable_world_and_plan(self):
        world, plan = sample()
        original = copy.deepcopy((world, plan))
        handoff, hold = build_simulation(world, plan)["shots"]
        contact = handoff["hand_contacts"][0]
        self.assertEqual((contact["giver"], contact["receiver"], contact["prop"]), ("ada", "ben", "flask"))
        self.assertEqual(contact["contact_frame"], 20)
        self.assertEqual(contact["taking_hands"], ["left"])
        self.assertEqual(hold["hand_contacts"], [{"receiver": "ben", "prop": "flask", "taking_hands": ["left"]}])
        self.assertEqual(original, (world, plan))

    def test_no_implicit_negated_ambiguous_or_unreachable_transfer(self):
        for description in ("Two people stand by.", "The camera passes from Ada to Ben.",
                            "Ben hands the flask to Ada.",
                            "Ada offers it and Ben refuses to take it."):
            with self.subTest(description=description):
                world, plan = sample()
                plan["shots"][0]["description"] = description
                self.assertNotIn("hand_contacts", build_simulation(world, plan)["shots"][0])
        world, plan = sample()
        duplicate = dict(world["entities"][0], id="third")
        world["entities"].append(duplicate)
        plan["shots"][0]["identity_ids"].append("third")
        self.assertNotIn("hand_contacts", build_simulation(world, plan)["shots"][0])
        world, plan = sample()
        world["entities"][1]["position"][0] = 5
        self.assertNotIn("hand_contacts", build_simulation(world, plan)["shots"][0])

    def test_new_location_does_not_inherit_hand_assignment_from_prior_cut(self):
        world, plan = sample()
        plan["shots"][1]["scene_id"] = "park"
        self.assertNotIn("hand_contacts", build_simulation(world, plan)["shots"][1])

    @unittest.skipUnless(resolve_node_binary() and (ROOT / "movie/web/vendor/three.module.js").is_file(), "Three.js required")
    def test_rendered_hands_touch_and_reset_on_out_of_order_seek(self):
        node = resolve_node_binary()
        completed = subprocess.run([node, "--no-warnings", str(ROOT / "tests/handoff_poses.mjs")],
                                   input=json.dumps(build_simulation(*sample())), capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
