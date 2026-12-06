from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from movie.pipeline import read, write
from movie.restart import prepare_restart
from tests.test_pipeline import FakeAgent


class RestartTest(unittest.TestCase):
    def test_fork_keeps_prefix_and_opening_but_starts_a_new_submission(self):
        with TemporaryDirectory() as td:
            src, dest = Path(td) / "old", Path(td) / "new"
            first, second = src / "segment-01", src / "segment-02/attempt-01"
            write(src / "plan.json", FakeAgent().plan("Story"))
            (src / "story.txt").write_text("Story")
            write(src / "progress.json", {"film": "film.mp4", "segments": [{"segment": 1}, {"segment": 2}]})
            write(first / "accepted.json", {"video": "attempt-01/video.mp4",
                                          "references": [{"file": "refs/one.jpg"}]})
            (first / "attempt-01").mkdir()
            (first / "attempt-01/video.mp4").write_bytes(b"first take")
            (src / "refs").mkdir()
            (src / "refs/one.jpg").write_bytes(b"identity")
            write(second / "camera-source-plan.json", {"shots": []})
            opening = "segment-02/attempt-01/opening-frame.png"
            write(second / "opening-source.json", {"file": opening, "image_sources": ["refs/one.jpg"]})
            (src / opening).write_bytes(b"photograph")
            for name in ("video.mp4", "proxy.mp4", "submission.json", "review.json"):
                (second / name).write_bytes(b"archived")
            result = prepare_restart(src, dest, 2)
            segment = result / "segment-02/attempt-01"
            self.assertEqual((result / "segment-01/attempt-01/video.mp4").read_bytes(), b"first take")
            self.assertEqual((result / opening).read_bytes(), b"photograph")
            self.assertEqual(set(p.name for p in segment.iterdir()),
                             {"camera-source-plan.json", "opening-source.json", "opening-frame.png"})
            self.assertEqual(read(result / "progress.json")["segments"], [{"segment": 1}])
            self.assertNotIn("film", read(result / "progress.json"))
            self.assertEqual((second / "submission.json").read_bytes(), b"archived")
            with self.assertRaises(ValueError):
                prepare_restart(src, dest, 2)
