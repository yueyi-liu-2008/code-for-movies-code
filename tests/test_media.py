from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from movie.media import compact_review_evidence, evidence, extract, ffmpeg, verify_extra_cuts


class CompactReviewTests(unittest.TestCase):
    def test_distinguishes_unexpected_hard_cut_from_gradual_change(self):
        levels = (10, 12, 14, 16, 85, 87, 89, 91, 93)
        rgb = b"".join(bytes([value]) * (96 * 54 * 3) for value in levels)
        with patch("movie.media.ffmpeg", return_value=rgb):
            kept, evidence = verify_extra_cuts(Path("film.mp4"), [4, 7], [])
        self.assertEqual(kept, [4])
        self.assertEqual([item["confirmed"] for item in evidence], [True, False])

    def test_preserves_cut_sides_motion_tail_and_all_references(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "frames"
            (raw / "output").mkdir(parents=True)
            (raw / "proxy").mkdir()
            sampled = list(range(158))
            for f in sampled:
                Image.new("RGB", (32, 24), (f, 0, 0)).save(raw / "output" / f"{f:04d}.png")
                if f < 144:
                    Image.new("RGB", (32, 24), (0, f, 0)).save(raw / "proxy" / f"{f:04d}.png")
            inputs = [raw / "timeline.jpg", root / "first.jpg", root / "identity.jpg"]
            for p in inputs:
                Image.new("RGB", (60, 32), "white").save(p)
            context = {"plan": {"duration": 6, "shots": [
                {"start_frame": 0, "tracks": [{"action": "turn", "keys": [{"frame": 24}]}]},
                {"start_frame": 48, "tracks": [{"action": "place box", "keys": [{"frame": 95}]}]},
            ]}, "evidence": {"panels": ["timeline.jpg"], "sampled_frames": sampled,
                             "detected_cut_candidates": [50], "frame_count": 158, "fps": 24},
                "has_proxy": True, "references": [{"id": "actor", "attachment": 3}, {"id": "shop"}],
                "opening_frame": {"attachment": 2}}
            for budget, count in (("lean", 12), ("balanced", 16)):
                packed, sheets = compact_review_evidence(context, inputs, root / budget, budget=budget)
                frames = packed["evidence"]["sampled_frames"]
                self.assertEqual(len(frames), count)
                self.assertTrue({0, 47, 48, 49, 50, 143, 157}.issubset(frames))
                self.assertTrue(any(15 <= f <= 32 for f in frames))
                self.assertTrue(any(86 <= f <= 104 for f in frames))
                self.assertLessEqual(len(sheets), 5)
                for p in sheets:
                    with Image.open(p) as image:
                        self.assertLessEqual(max(image.size), 512)
                self.assertEqual(packed["opening_frame"]["attachment"], len(sheets))
                self.assertEqual(packed["opening_frame"]["tile"], "Opening")
                self.assertEqual(packed["references"][0]["attachment"], len(sheets))
                self.assertEqual(packed["references"][0]["tile"], "Reference 1")
                self.assertNotIn("attachment", packed["references"][1])
            self.assertEqual(context["evidence"]["sampled_frames"], sampled)
            self.assertEqual(context["references"][0]["attachment"], 3)
            self.assertEqual(context["opening_frame"], {"attachment": 2})


@unittest.skipUnless(which("ffmpeg"), "FFmpeg is required.")
class EvidenceTests(unittest.TestCase):
    def test_extract_handles_dense_twelve_second_timelines(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "dense.mp4"
            ffmpeg("-v", "error", "-f", "lavfi", "-i", "color=red:s=32x32:r=24:d=12",
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", video)
            expected = list(range(0, 288, 2)) + [287]
            self.assertEqual(list(extract(video, expected, root / "frames")), expected)

    def test_evidence_includes_returned_tail_and_both_sides_of_cut(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "longer-than-requested.mp4"
            ffmpeg("-v", "error", "-f", "lavfi", "-i", "color=red:s=320x256:r=24:d=2",
                   "-f", "lavfi", "-i", "color=blue:s=320x256:r=24:d=2.5",
                   "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0",
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", video)
            plan = {"duration": 4, "shots": [
                {"start_frame": 0, "tracks": [{
                    "action": "Walk a few steps, then shake her head.",
                    "keys": [{"frame": 0}, {"frame": 31}],
                }]},
                {"start_frame": 48, "tracks": []},
            ]}
            manifest, panels = evidence(video, None, plan, root / "frames")
            self.assertEqual(manifest["frame_count"], 108)
            self.assertEqual(manifest["detected_cut_candidates"], [48])
            self.assertEqual(manifest["sampled_frames"][-1], 107)
            self.assertIn(95, manifest["sampled_frames"])  # Last frame of the 4-second guide.
            self.assertTrue({47, 48, 49}.issubset(manifest["sampled_frames"]))
            self.assertTrue({29, 31, 33}.issubset(manifest["sampled_frames"]))
            self.assertTrue(all(path.is_file() for path in panels))
