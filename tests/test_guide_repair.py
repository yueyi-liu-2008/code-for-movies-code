import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from movie.guide_repair import render_verified
from movie.pipeline import read, write
from movie.proxy_quality import ProxyQualityError


class GuideRepairTests(unittest.TestCase):
    def test_decoded_failure_gets_a_new_render_and_only_the_passing_variant_is_selected(self):
        camera = {"frame": 0, "position": [0, 1, 3], "target": [0, 1, 0], "fov": 38}
        plan = {"shots": [{"camera": [camera]}]}
        original = {"entities": ["blocking geometry"]}
        corrected = {"entities": ["corrected geometry"]}

        def render(world, staged, folder):
            write(folder / "camera_trajectory.json", {"trajectory": [camera]})
            video = folder / "proxy.mp4"
            video.write_text(json.dumps(world))
            return video

        def inspect(video, scene):
            ok = json.loads(video.read_text()) == corrected
            return {"checked": True, "passed": ok, "events": [],
                    "issues": [] if ok else ["object hidden in encoded frame"]}

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with patch("movie.guide_repair.build_simulation",
                       side_effect=lambda w, p: {"world": w, "shots": p["shots"]}), \
                    patch("movie.guide_repair.extract", return_value={0: folder / "first.png"}), \
                    patch("movie.guide_repair.check_opening_cast", return_value=None), \
                    patch("movie.interaction_visibility.inspect_interactions", side_effect=inspect), \
                    patch("movie.occlusion_repair.repair_geometry", return_value=(corrected, plan, ["aligned"])):
                verified, _, variant, _, _ = render_verified(folder, original, plan, {}, {}, render)
            log = read(folder / "guide-repair.json")
            self.assertEqual(verified, corrected)
            self.assertEqual(log["selected"], variant.name)
            self.assertEqual([r["passed"] for r in log["rounds"]], [False, True])
            self.assertEqual(read(variant / "proxy.mp4"), corrected)

    def test_unrepaired_guide_never_returns_a_submission_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            plan = {"shots": [{"camera": [{}]}]}
            with patch("movie.guide_repair.build_simulation", return_value={"shots": [{}]}), \
                    patch("movie.occlusion_repair.repair_geometry", return_value=({}, plan, [])):
                def render(world, staged, variant):
                    raise ProxyQualityError("obstructed")

                with self.assertRaisesRegex(ProxyQualityError, "obstructed"):
                    render_verified(folder, {}, plan, {}, {}, render)
            record = read(folder / "guide-repair.json")
            self.assertFalse(record["passed"])
            self.assertNotIn("selected", record)
