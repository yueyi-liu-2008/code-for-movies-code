import shutil
import tempfile
import unittest
from pathlib import Path

from movie.geometry import build_simulation, _render
from movie.interaction_visibility import inspect_interactions
from movie.node_runtime import resolve_node_binary
from tests.test_handoff import sample


class InteractionVisibilityTests(unittest.TestCase):
    def test_implicit_reachable_transfer_binds_working_hand(self):
        world, plan = sample()
        plan["shots"][0]["description"] = (
            "Ada holds the wrapped parcel out across the barrier. Ben grips the edge "
            "with his bare right hand before she lets go."
        )
        event = build_simulation(world, plan)["shots"][0]["hand_contacts"][0]
        self.assertEqual((event["giver"], event["receiver"], event["taking_hands"]), ("ada", "ben", ["right"]))

    def test_unresolved_transfer_fails_without_decoding_or_guessing_subjects(self):
        world, plan = sample()
        sim = build_simulation(world, plan)
        sim["shots"][0].pop("hand_contacts")
        self.assertFalse(inspect_interactions(None, sim)["passed"])
        sim["shots"][0]["description"] = "A camera passes from Ada to Ben."
        result = inspect_interactions(None, sim)
        self.assertTrue(result["passed"])
        self.assertFalse(result["checked"])

    @unittest.skipUnless(resolve_node_binary() and shutil.which("ffmpeg"), "Local Three.js and FFmpeg required")
    def test_encoded_motion_has_visible_hands_and_prop_and_rejects_an_occluder(self):
        world, plan = sample()
        world["entities"][0]["color"] = "#e03460"
        world["entities"][-1]["parts"] = [{"id": "body", "parent_id": None, "shape": "box",
                                          "size": [.15,.08,.14], "position": [0,.04,0], "rotation": [0,0,0]}]
        for shot in plan["shots"]:
            shot["camera"] = [dict(frame=shot["start_frame"], position=[0,1.24,2.55], target=[0,1.05,0], fov=38)]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            sim = build_simulation(world, plan)
            _render(sim, p/"scene.json", p/"guide.mp4", p/"camera.json")
            clear = inspect_interactions(p/"guide.mp4", sim)
            self.assertTrue(clear["passed"], clear["issues"])
            from movie.media import ffmpeg
            ffmpeg("-v", "error", "-i", p/"guide.mp4", "-vf", "drawbox=c=orange:t=fill",
                   "-c:v", "libx264", p/"hidden.mp4")
            hidden = inspect_interactions(p/"hidden.mp4", sim)
            self.assertFalse(hidden["passed"])
            self.assertTrue(any("prop is obscured" in issue for issue in hidden["issues"]))
            ffmpeg("-v", "error", "-i", p/"guide.mp4", "-vf",
                   "drawbox=c=orange:t=fill:enable='between(n,7,14)'", "-c:v", "libx264", p/"interrupted.mp4")
            gap = inspect_interactions(p/"interrupted.mp4", sim)["events"][0]
            self.assertEqual(gap["visibility_interval"]["obscured_frame_ranges"], [[7, 14]])
            self.assertEqual(gap["issues"], ["Sustained loss of a participant or the prop within the encoded handoff."])
