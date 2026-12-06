import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from movie.opening_camera import OpeningPhotoMismatch
from movie.pipeline import Movie, PipelineError, read, write


class OpeningPhotoRepairTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name).resolve()
        self.attempt = self.run / "segment-02" / "attempt-01"
        self.attempt.mkdir(parents=True)
        (self.run / "story.txt").write_text("A transfer.")
        write(self.run / "progress.json", {})
        self.photo = self.attempt / "opening-frame.png"
        Image.new("RGB", (32, 32), "green").save(self.photo)
        self.opening = {"source": "gpt-image", "description": "A transfer.",
                        "entry_transition": "cut", "reference_ids": ["ref"],
                        "file": str(self.photo.relative_to(self.run))}
        write(self.attempt / "opening-source.json", self.opening)
        self.refs = [{"id": "ref", "kind": "identity", "target_id": "near", "file": "near.png", "view": "profile"}]
        Image.new("RGB", (32,32), "red").save(self.run / "near.png")
        self.staging = {"entities": [{"id":"near", "kind":"person", "label":"Jordan","color":"#bb0044"}]}
        self.plan = {"shots": [{"identity_ids":["near"]}]}
        self.movie = Movie(self.run, Mock(), Mock(), image_generator=Mock())
        self.movie.image_generator.generate.side_effect = lambda text, sources, out: Image.new("RGB",(32,32),"blue").save(out)
        self.seed = self.run/"seed.png"
        Image.new("RGB",(32,32)).save(self.seed)

    def test_alternate_is_generated_once_then_reused_and_refitted(self):
        proposal = {"camera": {"frame":0}, "reason": "visible", "near_to_far": ["near"]}
        def fit(_agent, world, plan, photo, folder):
            if photo == self.photo:
                raise OpeningPhotoMismatch(proposal)
            return {"frame":0}, {"fit":"ok"}
        with patch("movie.opening_camera.fit_opening_camera", side_effect=fit) as fitter, \
             patch("movie.camera_retarget.retarget_first_shot", side_effect=lambda p, c, **kw: copy.deepcopy(p)), \
             patch("movie.opening_seed.render_seed_frame", return_value=self.seed):
            for _ in range(2):
                fresh = copy.deepcopy(self.opening)
                _, _, report = self.movie.fit_guided_opening(self.attempt, self.staging, self.plan, fresh,
                                                             self.refs, [])
                self.assertEqual(report["repaired_from"], self.opening["file"])
                self.assertEqual(fresh["original_opening"], self.opening["file"])
                self.assertTrue((self.run/fresh["file"]).is_file())
            self.assertEqual([c.args[3] for c in fitter.call_args_list],
                             [self.photo, self.run/fresh["file"], self.run/fresh["file"]])
        text, refs, _ = self.movie.image_generator.generate.call_args.args
        self.assertEqual(refs,[self.seed, self.run/"near.png"])
        self.assertIn("nearest to farthest: Jordan",text)
        self.assertEqual(read(self.attempt/"opening-source.json"), self.opening)
        self.movie.image_generator.generate.assert_called_once()

    def test_continuations_and_transport_errors_never_repaint(self):
        for error, transition in [(PipelineError("connection"), "cut"), (OpeningPhotoMismatch({}), "continue")]:
            with self.subTest(transition=transition), patch("movie.opening_camera.fit_opening_camera",side_effect=error):
                with self.assertRaises(type(error)):
                    self.movie.fit_guided_opening(self.attempt,self.staging,self.plan,
                                                  {**self.opening, "entry_transition":transition},self.refs,[])
        self.movie.image_generator.generate.assert_not_called()
