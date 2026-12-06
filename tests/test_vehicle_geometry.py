import copy
import math
import unittest

from movie.subject_geometry import refine_subject
from movie.vehicle_geometry import _part, _profile_at, vehicle_parts


def vehicle(size=(1.84, 1.34, 4.21), extras=()):
    return dict(
        id="coupe",
        kind="prop",
        label="Rally coupe",
        color="#d04060",
        position=[14, 0, -10],
        yaw=1.1,
        size=list(size),
        parts=vehicle_parts(size) + list(extras),
    )


def index(entity):
    return {part["id"]: part for part in entity["parts"]}


class VehicleGeometryTests(unittest.TestCase):
    def test_measured_front_lamps_are_exposed_and_wing_connects_to_deck(self):
        extras = [
            _part(f"lamp_{i}", "cylinder", (x, 0.58, 2.02), (0.15, 0.04, 0.15), rotation=(math.pi / 2, 0, 0))
            for i, x in enumerate((-0.71, -0.54, 0.54, 0.71))
        ]
        extras += [_part("wing", "box", (0, 1.16, -1.85), (1.7, 0.06, 0.31))]
        for side in (-1, 1):
            extras.append(_part(f"wing_stay_{side}", "box", (0.7 * side, 1.02, -1.83), (0.06, 0.26, 0.2)))
        source = vehicle(extras=extras)
        observed = (
            "Four lit round lamps in black pockets; slim grille, broad dark tail panel with paired red lamps."
        )
        detailed = refine_subject(source, observed)
        parts = index(detailed)
        self.assertEqual(refine_subject(detailed, observed), detailed)
        self.assertEqual(source["position"], detailed["position"])
        self.assertEqual(source["yaw"], detailed["yaw"])
        body = parts["body"]
        self.assertIsInstance(body["shape"], dict)
        lamps = [p for k, p in parts.items() if "front_lens" in k]
        self.assertEqual(sorted(p["position"][0] for p in lamps), [-0.71, -0.54, 0.54, 0.71])
        self.assertTrue(all(p["position"][2] > body["size"][2] / 2 for p in lamps))
        self.assertEqual(sum("tail_lens" in k for k in parts), 2)
        self.assertTrue(
            parts["coach_tail_panel"]["position"][2] < 0 < parts["coach_front_grille"]["position"][2]
        )
        for i in range(2):
            support = parts[f"coach_mount_wing_{i}"]
            center = body["position"][1] + support["position"][1]
            span = math.cos(support["rotation"][2]) * support["size"][1] / 2
            deck = body["position"][1] + body["size"][1] * _profile_at(
                support["position"][2] / body["size"][2], body["shape"]["loft"], 3
            )
            self.assertLess(center - span, deck)
            self.assertGreater(center + span, parts["wing"]["position"][1] - 0.01)
        for part in extras[:4]:
            self.assertEqual(parts[part["id"]], part)
        # Editable mesh geometry and the tire follow the same calibrated wheel anchor.
        wheel = parts["left_front_wheel"]
        self.assertAlmostEqual(math.sin(wheel["rotation"][2]), 1.0)
        self.assertEqual(parts["left_front_wheel_hub"]["parent_id"], wheel["id"])

    def test_length_axis_and_non_race_vehicle_have_no_optional_race_equipment(self):
        source = vehicle((4.8, 1.56, 1.87))
        detailed = refine_subject(source, "Two rectangular headlights and taillights.")
        parts = index(detailed)
        self.assertEqual(parts["body"]["shape"]["axis"], "x+")
        self.assertGreater(parts["coach_front_lens_left_0"]["position"][0], 2.4)
        self.assertLess(parts["coach_tail_lens_left_0"]["position"][0], -2.4)
        self.assertFalse(any("wing" in k or "spoke_" in k or "scoop" in k for k in parts))
        self.assertEqual(refine_subject(detailed, "Two rectangular headlights and taillights."), detailed)

    def test_explicit_authored_wheel_keeps_local_axes_and_existing_steering(self):
        source = vehicle()
        wheel = index(source)["left_front_wheel"]
        wheel.update(authored_axis=True, rotation=[0, 0, 0], size=[0.23, 0.64, 0.64])
        self.assertEqual(index(refine_subject(source))[wheel["id"]], wheel)
        wheel.update(size=[0.64, 0.23, 0.64], rotation=[0.03, 0.22, math.pi / 2])
        detailed = index(refine_subject(source))
        self.assertEqual(detailed[wheel["id"]], wheel)
        self.assertEqual(detailed[wheel["id"] + "_hub"]["parent_id"], wheel["id"])

    def test_empty_or_unrelated_hero_prop_is_unchanged(self):
        other = dict(
            id="wardrobe", label="Wardrobe", kind="prop", parts=[_part("body", "box", (0, 1, 0), (2, 2, 0.65))]
        )
        self.assertEqual(refine_subject(copy.deepcopy(other)), other)
