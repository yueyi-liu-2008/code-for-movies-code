import copy
import json
import math
from pathlib import Path
import unittest

from movie.agent import _validate
from movie.bootstrap_agent import _furniture
from movie.subject_geometry import (
    _basis,
    _rotate,
    reanchor_hinge,
    refine_subject,
    refine_subjects,
    set_hinge_angle,
)


def measured_case():
    # The historical case has a measured upright lid rather than a closed lid pre-rotated around X.
    return {
        "id": "box",
        "kind": "prop",
        "label": "case",
        "scene_id": "shop",
        "prompt_name": "box",
        "color": "#30b771",
        "size": [0.23, 0.19, 0.16],
        "position": [-0.37, 0.87, 0.09],
        "yaw": -0.1745,
        "parts": [
            {
                "id": "body",
                "parent_id": None,
                "shape": "box",
                "position": [0, 0.03, 0],
                "size": [0.23, 0.06, 0.16],
                "rotation": [0, 0, 0],
            },
            {
                "id": "lid",
                "parent_id": "body",
                "shape": "box",
                "position": [0, 0.12, -0.07],
                "size": [0.23, 0.14, 0.02],
                "rotation": [0, 0, 0],
            },
        ],
    }


def part_map(entity):
    return {p["id"]: p for p in entity["parts"]}


class SubjectGeometryTests(unittest.TestCase):
    def test_measured_custom_box_preserves_geometry_and_rotates_around_fixed_pin(self):
        original = measured_case()
        appearance = "hinged brass case, reinforced corners and side-mounted winding key"
        result = refine_subject(original, appearance)
        self.assertEqual(result, refine_subject(result, appearance))
        self.assertEqual(result["parts"][:2], original["parts"])
        for field in ("size", "position", "yaw", "color"):
            self.assertEqual(result[field], original[field])
        parts = part_map(result)
        for k in (
            "rim_left",
            "inner_ledge_front",
            "inner_well_floor",
            "hinge_bracket_left",
            "hinge_axle",
            "key_bow",
        ):
            self.assertIn(k, parts)
        bracket = parts["hinge_bracket_left"]
        self.assertGreater(bracket["size"][1], 0.02)
        self.assertEqual(bracket["parent_id"], "body")
        joint = result["articulations"][0]
        self.assertAlmostEqual(joint["angle_degrees"], 90.0)
        for angle in (0, 35, 75, 90):
            posed = set_hinge_angle(result, angle)
            lid = part_map(posed)["lid"]
            # Lower vertical-lid edge stays on the same pin after the pose change.
            edge = _rotate(_basis(lid["rotation"]), [0, -0.07, 0])
            for value, offset, fixed in zip(lid["position"], edge, joint["pivot"]):
                self.assertAlmostEqual(value + offset, fixed)
            self.assertEqual(part_map(posed)["hinge_axle"], parts["hinge_axle"])
        self.assertEqual(len(original["parts"]), 2)
        self.assertAlmostEqual(reanchor_hinge(set_hinge_angle(result, 35), joint)["angle_degrees"], 35.0)
        self.assertEqual(refine_subject(original)["parts"], original["parts"])

    def test_measured_people_preserve_joints_and_evidence_controls_costume(self):
        figure = {
            "id": "actor",
            "kind": "person",
            "color": "#3344bb",
            "scene_id": "shop",
            "size": [0.43, 1.65, 0.3],
            "yaw": 1.1,
            "position": [1, 0, 2],
            "parts": _furniture("person", [0.43, 1.65, 0.3], 30, 65),
        }
        neutral = refine_subject(figure)
        self.assertNotIn("hair_crown", part_map(neutral))
        w = refine_subjects(
            {"entities": [figure]},
            [{"id": "actor", "appearance": "A short black bob and navy shirt."}],
            [{"target_id": "actor", "view": "head in profile"}],
        )
        detailed = part_map(w["entities"][0])
        self.assertEqual(detailed["head"]["shape"], "head_form")
        self.assertEqual(detailed["hair_crown"]["shape"], "crown_form")
        self.assertIn("hair_side_left", detailed)
        self.assertNotIn("apron_bib", detailed)
        self.assertIn("collar_left", detailed)
        self.assertEqual(
            detailed["upper_arm_right"]["rotation"], part_map(figure)["upper_arm_right"]["rotation"]
        )
        self.assertEqual(detailed["hand_right"]["parent_id"], "forearm_right")
        self.assertEqual(detailed["forearm_right"]["shape"], "forearm_form")
        older = refine_subject(figure, "Brushed-back white hair, work jacket and burgundy apron.")
        self.assertIn("swept_hair", part_map(older))
        self.assertEqual(part_map(older)["apron_skirt"]["shape"], "apron_skirt_form")
        self.assertNotIn("hair_side_left", part_map(older))

    def test_costume_silhouette_keeps_the_authored_fit_and_bag_pose(self):
        figure = {"kind": "person", "size": [.45, 1.7, .31], "color": "#3355bb"}
        figure["parts"] = _furniture("person", figure["size"], 45, 60)
        bag = {"id": "satchel", "shape": "box", "parent_id": "pelvis", "position": [.2, .1, .09],
               "rotation": [.2, .1, 0], "size": [.25, .22, .075]}
        figure["parts"].append(bag)
        appearance = "Long hair tied low. A long overcoat and a canvas satchel."
        result = refine_subject(figure, appearance)
        parts = part_map(result)
        self.assertEqual(parts["satchel"], {**bag, "shape": "fabric_bag_form"})
        self.assertEqual(parts["coat_hem"]["shape"], "coat_hem_form")
        self.assertEqual(parts["hair_ponytail"]["parent_id"], "head")
        self.assertEqual(parts["sleeve_cuff_right"]["shape"], "fabric_cuff_form")
        self.assertEqual(parts["palm_left"]["shape"], "palm_form")
        self.assertEqual(refine_subject(result, appearance), result)
        short = part_map(refine_subject(figure, "A short wool jacket and buzz cut."))
        self.assertLess(short["jacket_hem"]["size"][1], parts["coat_hem"]["size"][1])
        self.assertNotIn("hair_ponytail", short)
        self.assertNotIn("coat_hem", part_map(refine_subject(figure)))

    def test_glove_reads_measured_axis_and_preserves_edited_or_mitten_geometry(self):
        base = measured_case()["parts"][0]
        pad = {**base, "id": "fingers", "size": [.1, .016, .09],
               "position": [0, 0, 0], "rotation": [0, math.pi / 2, 0]}
        cuff = {**base, "id": "cuff", "position": [.08, 0, 0]}
        thumb = {**base, "id": "thumb", "position": [.02, 0, -.04]}
        prop = {"kind": "prop", "size": [.18, .03, .1], "parts": [pad, cuff, thumb]}
        result = refine_subject(prop, "soft fingered glove")
        parts = part_map(result)
        self.assertEqual(parts["fingers"], {**pad, "shape": "finger_group_zn"})
        self.assertEqual(parts["cuff"], {**cuff, "shape": "fabric_cuff_form"})
        self.assertEqual(parts["thumb"], thumb)
        self.assertEqual(refine_subject(result, "glove"), result)
        self.assertEqual(refine_subject(prop, "a wool mitten"), prop)
        edited = copy.deepcopy(prop)
        edited["parts"][0]["shape"] = {"profile": [[i * .1, .3, .4, 0] for i in range(6)]}
        self.assertEqual(refine_subject(edited, "glove"), edited)

    def test_profile_part_schema_including_manually_edited_rings(self):
        definitions = json.loads((Path(__file__).parents[1] / "movie/schemas/common.json").read_text())["$defs"]
        p = measured_case()["parts"][0]
        for shape in (
            "box",
            "dome",
            "head_form",
            "shirt_form",
            "coat_hem_form",
            "fabric_bag_form",
            "fabric_cuff_form",
            "tied_hair_form",
            "finger_group_zn",
            {"profile": [[-0.5, 0.3, 0.4, 0.01], [0.5, 0.2, 0.23, 0]]},
        ):
            _validate({**p, "shape": shape}, definitions["part"], definitions)

    def test_nonhinged_prop_and_unrelated_subject_are_preserved(self):
        prop = measured_case()
        prop["parts"].pop()
        self.assertEqual(refine_subject(prop, "A hinged green case"), prop)
        hand = copy.deepcopy(prop)
        hand.update(id="sculpture", kind="person")
        self.assertEqual(refine_subject(hand, "A dark jacket"), hand)
