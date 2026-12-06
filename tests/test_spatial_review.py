from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from movie import spatial_review
from movie.pipeline import InvalidModelData, grade_review


class SpatialReviewTests(unittest.TestCase):
    def setUp(self):
        self.plan = {"duration": 2, "shots": [{"start_frame": 0}, {"start_frame": 24}]}

    def test_missing_and_compressed_flat_guides_stay_unverifiable(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for lane in ("proxy", "output"):
                (folder / lane).mkdir()
            for f in (0, 12, 23, 24, 36, 47, 51):
                image = Image.new("RGB", (96, 54), (169, 35, 69))
                image.paste((169, 35, 70), (0, 0, 8, 54))
                image.save(folder / "output" / f"{f:04d}.png")
                if f == 47:
                    continue
                if f >= 24:
                    image.paste((35, 169, 70), (24, 10, 74, 40))
                image.save(folder / "proxy" / f"{f:04d}.png")
            context = {"plan": self.plan, "evidence": {"sampled_frames": [0, 12, 23, 24, 36, 47, 51]}}
            rows = spatial_review.checkpoints(context, folder)
            self.assertEqual([r["frame"] for r in rows], [0, 12, 23, 24, 36, 47])
            self.assertEqual([r["quality"] for r in rows],
                             ["featureless_guide"] * 3 + ["paired", "paired", "missing_guide"])
            same = {"face": "front", "direction": "center", "fact": "Headlights appear symmetric."}
            claim = [{"frame": r["frame"], "guide": same, "film": same, "layout": "matched"} for r in rows]
            review = spatial_review.apply({"issues": [], "observed_cuts": [24]}, claim, rows)
            self.assertEqual(review["spatial_alignment"]["status"], "unverifiable")
            grade = grade_review(review, self.plan)
            self.assertFalse(grade["pass"])
            self.assertEqual(grade["retry_issues"], [])

    def test_center_to_oblique_fails_even_if_model_calls_it_a_match(self):
        side = {"face": "profile", "direction": "left", "fact": "Nose screen left and wing screen right."}
        centered = {"face": "front", "direction": "center", "fact": "Grille centered with both flanks hidden."}
        oblique = {"face": "front", "direction": "left", "fact": "Near front wheel and left flank visible."}
        expected = [{"shot": 1, "frame": f, "quality": "paired"} for f in (78, 162)]
        answers = [{"frame": 78, "guide": side, "film": side, "layout": "matched"},
                   {"frame": 162, "guide": centered, "film": oblique, "layout": "matched"}]
        review = spatial_review.apply({"issues": [], "observed_cuts": []}, answers, expected)
        self.assertEqual([r["status"] for r in review["spatial_alignment"]["checks"]], ["matched", "mismatch"])
        self.assertEqual([(i["frame"], i["retry_kind"]) for i in review["issues"]], [(162, "proxy_nonadherence")])
        with self.assertRaises(InvalidModelData):
            spatial_review.apply({"issues": []}, [answers[0]] * 2, expected)
        with self.assertRaises(InvalidModelData):
            spatial_review.apply({"issues": []}, answers[:1], expected)
        answers[-1]["film"] = centered
        aligned = spatial_review.apply({"issues": [], "observed_cuts": []}, answers, expected)
        self.assertEqual(aligned["spatial_alignment"]["status"], "matched")
        self.assertTrue(grade_review(aligned, {"shots": [{"start_frame": 0}]})["pass"])


if __name__ == "__main__":
    unittest.main()
