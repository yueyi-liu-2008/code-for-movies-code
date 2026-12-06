from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from movie.pipeline import Movie, PipelineError, read, write
from movie.retake import prepare_retake, run_retake


class RetakeTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.library, self.out = self.root / "library", self.root / "retake"
        self.library.mkdir()
        self.out.mkdir()
        (self.library / "story.txt").write_text("The marker moves along the set.")
        write(self.library / "plan.json", {"title": "Movement", "identities": [], "segments": []})
        (self.library / "marker.jpg").write_bytes(b"original cropped photo")
        self.ref = {"id": "a", "target_id": "set", "kind": "scene", "view": "front", "file": "marker.jpg",
                    "source": "segment-01/attempt-01/video.mp4", "frame": 4}
        self.snapshot = self.library / "segment-01/accepted.json"
        write(self.snapshot, {"references": [self.ref]})
        self.guide, self.plan = self.root / "guide.json", self.root / "plan.json"
        self.shot = {"scene_id": "set", "start_frame": 0, "identity_ids": [], "tracks": [],
                     "camera": [{"frame": 0, "position": [1, 1, 2], "target": [0, 0, 0], "fov": 45}]}
        self.world = {"scenes": [{"id": "set", "description": "Area"}], "entities": []}
        write(self.guide, {"fps": 24, "frames": 120, "world": self.world, "shots": [self.shot]})
        write(self.plan, {"duration": 5, "prompt": "The marker advances.",
                          "shots": [{**self.shot, "camera": [], "description": "Follow the movement."}],
                          "opening_frame": {"description": "The opening angle.", "reference_ids": ["obsolete"]},
                          "references": [{"reference_id": "obsolete"}]})

    def test_checked_guide_retrieved_roles_and_single_accepted_segment_resume(self):
        prepare_retake(self.out, self.guide, self.plan, self.snapshot)
        job = read(self.out / "retake.json")
        self.assertEqual(job["plan"]["shots"][0]["camera"], self.shot["camera"])
        self.assertEqual(job["plan"]["opening_frame"]["description"], "The opening angle.")
        self.assertEqual(job["references"][0]["library_reference_id"], "a")
        self.assertEqual((self.out / job["references"][0]["file"]).read_bytes(), b"original cropped photo")
        (self.library / "marker.jpg").unlink()
        # Resuming uses the job-local snapshot including identity crops.
        prepare_retake(self.out, self.guide, self.plan, self.snapshot)
        agent = Mock()
        agent.retrieve.return_value = {"opening": [{"reference_id": "library-a", "reason": "first composition"}],
                                       "video": [], "selected": job["references"]}
        movie = Movie(self.out, agent, Mock())
        result = {"world": self.world, "references": job["references"], "attempt": 1,
                  "people": [], "props": [], "grade": {"pass": True}, "video": "attempt-01/video.mp4"}
        clip = self.out / "segment-02" / result["video"]
        clip.parent.mkdir(parents=True)
        accepted_bytes = b"accepted container, original video and audio tracks"
        clip.write_bytes(accepted_bytes)
        with patch.object(movie, "generate_segment", return_value=result) as generate:
            first = run_retake(movie)
            self.assertEqual(first.read_bytes(), accepted_bytes)
            first.write_bytes(b"old published transcode")
            self.assertEqual(run_retake(movie), first)
            self.assertEqual(first.read_bytes(), accepted_bytes)
            self.assertEqual(read(movie.progress_path)["audio_policy"], "preserve_accepted_tracks")
            generate.assert_called_once()
            agent.retrieve.assert_called_once()
            bound = generate.call_args.kwargs
            self.assertEqual(bound["max_attempts"], 1)
            self.assertEqual(bound["approved_plan"]["references"], [])
            self.assertEqual(bound["approved_plan"]["opening_frame"]["reference_ids"], ["library-a"])
            self.assertEqual(read(self.out / "world.json"), self.world)
            self.assertEqual(read(self.out / "progress.json")["film"], "film.mp4")

    def test_mismatched_cuts_and_occupied_directory_fail_before_generation(self):
        source = read(self.plan)
        source["shots"][0]["scene_id"] = "different"
        write(self.plan, source)
        with self.assertRaisesRegex(ValueError, "cuts"):
            prepare_retake(self.out, self.guide, self.plan, self.snapshot)
        existing = self.root / "another"
        existing.mkdir()
        (existing / "unrelated").touch()
        with self.assertRaises(PipelineError):
            prepare_retake(existing, self.guide, self.plan, self.snapshot)
