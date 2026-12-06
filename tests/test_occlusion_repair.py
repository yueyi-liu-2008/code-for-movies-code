import copy
import unittest

from movie.occlusion_repair import repair_geometry


def fixture():
    def box(name, pos, size):
        return dict(id=name, shape="box", position=pos, size=size, rotation=[0, 0, 0], parent_id=None)

    def obj(name, scene, kind, pos, size, parts):
        return dict(id=name, scene_id=scene, kind=kind, position=pos, size=size, parts=parts, yaw=0)

    group = obj("transport", "outer", "prop", [1, 1, 2], [6, 5, 15], [
        box("support", [0, 1, 0], [6, 2, 15]),
        box("side", [-2.6, 3.2, 0], [.8, 2.4, 15])])
    visitor = obj("visitor", "outer", "person", [-.4, .2, 0], [.5, 1.7, .3], [])
    rider = obj("rider", "open_area", "person", [.7, .2, 0], [.5, 1.7, .3], [])
    floor = obj("platform", "open_area", "architecture", [3, .2, 0], [6, .2, 15],
                [box("surface", [0, -.1, 0], [6, .2, 15])])
    stage = dict(entities=[group, visitor, rider, floor], scenes=[dict(id="outer"),dict(id="open_area")],
                 connections=[dict(kind="shared_exterior", from_scene="outer", to_scene="open_area")])
    carrier_track = dict(entity_id="transport", keys=[dict(frame=0, position=[3.2, -.4, 0], yaw=0)])
    return stage, dict(setup=dict(entities=[]),shots=[dict(scene_id="open_area", start_frame=0,
                       identity_ids=["visitor","rider"], tracks=[carrier_track])])


class GeometryRepairTests(unittest.TestCase):
    def test_corrects_only_measured_blocking_pose_and_preserves_material_wall_boundaries(self):
        stage, plan = fixture()
        before = copy.deepcopy((stage, plan))
        work, result, notes = repair_geometry(stage, plan)
        self.assertEqual(before, (stage, plan))
        self.assertAlmostEqual(notes[0]["lowered_root_m"], 1.4)
        self.assertEqual(work["entities"][0]["position"],stage["entities"][0]["position"])
        root = result["shots"][0]["tracks"][0]["keys"][0]["position"]
        self.assertAlmostEqual(root[1]+2, .2)
        self.assertEqual(work["entities"][1:],stage["entities"][1:])
        repaired = work["entities"][0]
        self.assertEqual(repaired["parts"][0],stage["entities"][0]["parts"][0])
        self.assertEqual(repaired,result["setup"]["entities"][0])
        bounds = [(p["position"][2]-p["size"][2]/2,p["position"][2]+p["size"][2]/2)
                  for p in repaired["parts"] if p["id"].startswith("side")]
        self.assertAlmostEqual(min(a for a,b in bounds),-7.5)
        self.assertAlmostEqual(max(b for a,b in bounds),7.5)
        self.assertEqual(repair_geometry(work, result), (work, result, []))

    def test_skip_without_independent_floor_overlap_measured_link_or_a_static_pose(self):
        for change in ("height", "gap", "motion", "actor"):
            with self.subTest(case=change):
                stage, plan = fixture()
                if change == "height":
                    stage["entities"][2]["position"][1] += .3
                elif change == "gap":
                    stage["connections"] = []
                elif change == "motion":
                    plan["shots"][0]["tracks"][0]["keys"].append(
                        dict(frame=60, position=[12, -.4, 0], yaw=0))
                else:
                    plan["shots"][0]["identity_ids"].remove("rider")
                self.assertEqual(repair_geometry(stage, plan), (stage, plan, []))
