import copy
import math
import unittest

from movie.environment_detail import refine_environments


def example(enclosure=None):
    floor = {
        "id": "floor",
        "parent_id": None,
        "shape": "box",
        "position": [0, -0.06, 0],
        "rotation": [0, 0, 0],
        "size": [24, 0.12, 60],
    }
    shell = {
        "id": "ground",
        "kind": "architecture",
        "scene_id": "a",
        "label": "Ground",
        "yaw": 0,
        "position": [0, 0, 0],
        "size": [24, 4, 60],
        "parts": [floor],
    }
    car = {
        "id": "car",
        "label": "Car",
        "kind": "prop",
        "scene_id": "a",
        "position": [0, 0, 0],
        "size": [1.8, 1.3, 4],
        "yaw": 0,
        "parts": [],
    }
    flag = {
        **car,
        "id": "marker",
        "label": "Marker Flag",
        "size": [0.27, 0.73, 0.03],
        "position": [2.5, 0, 0],
    }
    return {
        "scenes": [{"id": "a", "description": "Estimated ground.", "enclosure": enclosure}],
        "entities": [shell, car, flag],
    }


def reference(text, sid="a"):
    return {"id": "ref01", "target_id": sid, "kind": "scene", "view": text, "frame": 24}


class OutdoorDetailTests(unittest.TestCase):
    def test_ground_follows_motion_and_leaves_actors_and_existing_marker_untouched(self):
        world = example()
        frozen = copy.deepcopy(world)
        tracks = [
            {
                "scene_id": "a",
                "tracks": [
                    {
                        "entity_id": "car",
                        "keys": [
                            {"frame": 0, "position": [-2, 0, -20]},
                            {"frame": 72, "position": [0, 0, 0]},
                            {"frame": 144, "position": [2, 0, 20]},
                        ],
                    }
                ],
            }
        ]
        refs = [
            reference("Gravel course with parallel wheel ruts, rocky bank, dry grass and marker flags.")
        ]
        enriched = refine_environments(world, refs, tracks)
        self.assertEqual(world, frozen)
        self.assertEqual(enriched["entities"][1:], world["entities"][1:])
        shell = enriched["entities"][0]
        parts = {p["id"]: p for p in shell["parts"]}
        self.assertEqual(parts["floor"], world["entities"][0]["parts"][0])
        roads = [p for name, p in parts.items() if name.startswith("terrain_road_")]
        self.assertGreaterEqual(len(roads), 8)
        for p in roads:
            x, _, z = p["position"]
            if -18 < z < 18:
                self.assertAlmostEqual(x, z / 10, places=3)
            self.assertEqual(p["parent_id"], "floor")
        ends = []
        for p in roads:
            dx, dz = math.sin(p["rotation"][1]), math.cos(p["rotation"][1])
            x, _, z = p["position"]
            r = (p["size"][2] - 0.14) / 2
            ends.append(((x - r * dx, z - r * dz), (x + r * dx, z + r * dz)))
        for i in range(1, len(ends)):
            self.assertLess(math.dist(ends[i - 1][1], ends[i][0]), 0.001)
        for p in parts.values():
            self.assertFalse("wall" in p["id"])
            if p["id"].startswith("terrain_flag_"):
                x, _, z = p["position"]
                self.assertGreater(math.hypot(x - 2.5, z), 2.5)
        self.assertIs(refine_environments(enriched, refs, tracks), enriched)

    def test_evidence_scoping_indoor_and_persistent_road_reuse(self):
        world = example()
        self.assertIs(
            refine_environments(world, [reference("Gravel road in a rocky valley.", "other")]), world
        )
        indoor = example({"floor": "ground.floor"})
        self.assertIs(
            refine_environments(indoor, [reference("Gravel road visible through a window.")]), indoor
        )
        first = refine_environments(world, [reference("An unpaved dirt road.")])
        names = {p["id"] for p in first["entities"][0]["parts"]}
        self.assertFalse(
            any(
                k.startswith(("terrain_stone_", "terrain_flag_", "terrain_grass_", "terrain_rut_"))
                for k in names
            )
        )
        edited = next(p for p in first["entities"][0]["parts"] if p["id"] == "terrain_road_02")
        edited["position"][0] += 0.1
        stable = copy.deepcopy(edited)
        # A subject moves between reviews; later detail attaches to the saved roadway.
        first["entities"][1] = dict(first["entities"][1], position=[6, 0, 10])
        later = refine_environments(first, [reference("Wheel ruts and rocks line the gravel road.")])
        parts = {p["id"]: p for p in later["entities"][0]["parts"]}
        self.assertEqual(parts["terrain_road_02"], stable)
        self.assertIn("terrain_stone_01_0", parts)
        self.assertAlmostEqual(
            (parts["terrain_rut_02_r"]["position"][0] + parts["terrain_rut_02_l"]["position"][0]) / 2,
            edited["position"][0],
            places=3,
        )
