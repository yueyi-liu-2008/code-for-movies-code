import copy
import json
import unittest
from unittest.mock import Mock, patch

from movie.bootstrap_agent import _add, _furniture, _shell, part_shape
from movie.extend_agent import _asset, _compile, _open_ray
from movie.pipeline import InvalidModelData, overlay


def region(name, kind):
    return {
        "id": name,
        "kind": kind,
        "x_cm": 0,
        "floor_y_cm": 0,
        "z_cm": 0,
        "width_cm": 600,
        "height_cm": 280,
        "depth_cm": 300,
    }


class ExtensionTests(unittest.TestCase):
    def test_contour_profiles_can_use_base_relative_percent_heights(self):
        profile = part_shape("rings:0,10,12,40/40,50,22,24/100,26,50,0")["profile"]
        self.assertEqual([round(row[0], 2) for row in profile], [-.5, -.1, .5])
        self.assertAlmostEqual(max(abs(dz) + rz for _, _, rz, dz in profile), .5)
        with self.assertRaises(InvalidModelData):
            part_shape("rings:0,24,24,0/100,24,50,75")

    def test_exterior_edges_are_shared_sets_without_a_traversable_portal(self):
        from movie.geometry import _passage_components
        from movie.extend_agent import _shared_exteriors
        world = {"scenes": [], "entities": [], "connections": []}
        for sid, x, y, enclosed in (("a",0,0,False), ("b",4,.45,False),
                                    ("other",20,0,False), ("room",4,0,True)):
            shell, enc = _shell(sid, [x, y, 0, 4, 3, 4], [], enclosed)
            world["scenes"].append({"id": sid, "enclosure": enc})
            world["entities"].append(shell)
        [link] = _shared_exteriors(world)
        self.assertEqual(link["kind"], "shared_exterior")
        self.assertIsNone(link["anchor_entity_id"])
        self.assertEqual(link["position"], [2, .45, 0])
        names = [s["id"] for s in world["scenes"]]
        self.assertEqual(_passage_components(names, [link])["a"], ["a", "b"])
        world["connections"] = [dict(link, kind="offscreen_route", position=None)]
        self.assertEqual(_shared_exteriors(world), [])

    def test_only_a_visible_cross_scene_subject_joins_nearby_open_edges(self):
        from movie.extend_agent import _shared_exteriors
        world = {"scenes": [], "entities": [], "connections": []}
        for sid, x in (("left", 0), ("right", 4.45)):
            shell, _ = _shell(sid, [x, 0, 0, 4, 3, 4], [], False)
            world["scenes"].append({"id": sid, "enclosure": None})
            world["entities"].append(shell)
        world["entities"].append({"id": "walker", "kind": "person", "scene_id": "left"})
        shots = [{"scene_id": "right", "identity_ids": ["walker"]}]
        self.assertFalse(_shared_exteriors(world))
        [link] = _shared_exteriors(world, shots)
        self.assertIn("0.45 m gap", link["description"])
        self.assertIsNone(link["anchor_entity_id"])
        barrier = world["entities"][0]
        _add(barrier["parts"], "wall", "box", [2, 1.3, 0], [.15, 2.6, 4])
        self.assertFalse(_shared_exteriors(world, shots))
        barrier["parts"].pop()
        world["entities"][1]["position"][0] = 6
        self.assertFalse(_shared_exteriors(world, shots))

    def test_missing_set_request_carries_setting_and_observations_without_repeating_shot(self):
        from movie.extend_agent import extend
        agent = Mock()
        item = _asset("item", "outside", "prop", [1, 2, 1], [3, 0, 2], 0, [])
        context = {"segment": {"prompt": "A side entrance connects the floors. Turn around.",
                               "shots": [{"scene_id": "outside", "description": "Turn around.",
                                          "identity_ids": ["item"]}]},
                   "world": {"entities": [item], "scenes": []},
                   "reference_candidates": [{"target_id": "outside", "frame": 23, "view": "Narrow platform."}]}
        with patch("movie.extend_agent._compile"):
            extend(agent, context, [])
        payload = json.loads(agent._request.call_args.args[1].splitlines()[-1])
        self.assertEqual(payload["scripted_setting"], "A side entrance connects the floors.")
        self.assertEqual(payload["observed_views"], [["outside", 23, "Narrow platform."]])
        self.assertEqual(payload["existing_subjects_xyzWHD"], [["item", "outside", 300, 0, 200, 100, 200, 100]])

    def test_extend_emits_existing_landmarks_xyzwhd_without_altering_subjects(self):
        from movie.extend_agent import extend
        agent = Mock()
        item = _asset("item", "outside", "prop", [1, 2, 1], [3, 0, 2], 0, [])
        tree = _asset("street_tree", "outside", "architecture", [2, 5, 2], [-1, 0, 1], 0, [])
        shell = _asset("outside_shell", "outside", "architecture", [10, 0.2, 10], [0, 0, 0], 0, [])
        context = {
            "segment": {"prompt": "Wide yard.", "shots": [{"scene_id": "outside", "description": "Wide yard.", "identity_ids": ["item"]}]},
            "world": {"entities": [item, tree, shell], "scenes": []},
        }
        with patch("movie.extend_agent._compile"):
            extend(agent, context, [])
        payload = json.loads(agent._request.call_args.args[1].splitlines()[-1])
        self.assertEqual(payload["existing_subjects_xyzWHD"], [["item", "outside", 300, 0, 200, 100, 200, 100]])
        self.assertEqual(payload["existing_landmarks_xyzWHD"], [["street_tree", "outside", -100, 0, 100, 200, 500, 200]])

    def setUp(self):
        self.answer = {
            "regions": [region("inside", "room"), region("outside", "arcade")],
            "links": [["inside", "outside", "outside_door", "z-", 0.5]],
            "openings": [],
            "description": "Covered public arcade.",
            "assets": [],
            "parts": [],
        }
        self.segment = {"shots": [{"scene_id": "inside"}, {"scene_id": "outside"}]}

    def test_completes_existing_geometry_with_one_traversable_door(self):
        shell, _ = _shell("inside", [0, 0, 0, 5, 2.8, 4], [], False)
        _add(shell["parts"], "old_masonry", "box", [-1.5, 1.4, -2], [2, 2.8, 0.12])
        door = _asset(
            "original_door",
            "inside",
            "architecture",
            [0.92, 2.18, 0.14],
            [0, 0, -2],
            0,
            _furniture("door", [0.92, 2.18, 0.14], 0, 0),
        )
        world = {"scenes": [{"id": "inside", "description": "interior"}], "entities": [shell, door]}
        draft = copy.deepcopy(self.answer)
        draft["regions"][0].update(width_cm=0, height_cm=0, depth_cm=0)
        setup = _compile(draft, {"world": world, "identities": [], "segment": self.segment})
        complete = overlay(world, setup)
        link = complete["connections"][0]
        self.assertEqual(link["anchor_entity_id"], door["id"])
        self.assertTrue(_open_ray(complete, link))
        self.assertEqual(
            next(e for e in complete["entities"] if e["id"] == door["id"])["position"], door["position"]
        )
        ents = {e["id"]: e for e in complete["entities"]}
        self.assertNotIn("outside_door", ents)
        inside = next(s for s in complete["scenes"] if s["id"] == "inside")
        self.assertEqual(inside["enclosure"]["floor"], [{"entity_id": shell["id"], "part_id": "floor"}])
        self.assertTrue(
            any(p["part_id"] == "old_masonry" for side in inside["enclosure"]["walls"] for p in side)
        )
        self.assertGreaterEqual(
            sum(p["id"].startswith("outer_pillar") for p in ents["outside_extension_shell"]["parts"]), 3
        )

    def test_new_passage_opens_actual_established_enclosure(self):
        shell, enc = _shell("inside", [0, 0, 0, 5, 2.8, 4], [], True)
        world = {
            "scenes": [{"id": "inside", "description": "room", "enclosure": enc}],
            "entities": [shell],
            "connections": [],
        }
        setup = _compile(self.answer, {"world": world, "identities": [], "segment": self.segment})
        complete = overlay(world, setup)
        self.assertTrue(_open_ray(complete, complete["connections"][0]))
        updated = next(s for s in complete["scenes"] if s["id"] == "inside")
        self.assertGreater(len(updated["enclosure"]["walls"][0]), 1)
        self.assertEqual(len(enc["walls"][0]), 1)

    def test_missing_landmark_in_existing_room_and_registered_seed(self):
        shell, enc = _shell("inside", [0, 0, 0, 5, 2.8, 4], [], True)
        registry = [{"id": "visitor", "kind": "person", "color": "#f17421", "prompt_name": "Visitor"}]
        seed = _asset(
            "visitor", "inside", "person", [0.50, 1.68, 0.40], [0.7, 0, 0.4], 0.25, [], registry[0]
        )
        world = {
            "scenes": [{"id": "inside", "description": "room", "enclosure": enc}],
            "entities": [shell, seed],
            "connections": [],
        }
        context = {
            "world": world,
            "identities": registry,
            "segment": {"shots": [{"scene_id": "inside"}]},
            "missing_landmarks": [{"id": "rack", "scene_id": "inside", "description": "rack for keys"}],
        }
        draft = {
            "regions": [],
            "links": [],
            "openings": [],
            "description": "Estimated shelf.",
            "assets": [["visitor", "inside", "person", 0, 0, 0, 60, 190, 50, 0, 12, 25]],
            "parts": [],
        }
        with self.assertRaisesRegex(InvalidModelData, "required landmark rack"):
            _compile(draft, context)
        draft["assets"].append(["rack", "inside", "shelf", 0, 0, -175, 95, 150, 35, 0, 4, 0])
        setup = _compile(draft, context)
        e = {e["id"]: e for e in setup["entities"]}
        self.assertEqual(e["visitor"]["position"], seed["position"])
        self.assertNotIn("color", e["visitor"])
        self.assertNotIn("prompt_name", e["visitor"])
        self.assertEqual(e["visitor"]["yaw"], seed["yaw"])
        self.assertGreater(len(e["visitor"]["parts"]), 8)
        self.assertEqual(e["rack"]["scene_id"], "inside")
