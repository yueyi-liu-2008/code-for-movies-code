import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from movie import __main__ as cli
from movie.ark_opening import ArkOpeningImages, MODEL as ARK_OPENING_MODEL
from movie.ark_video import ArkVideoClient, MODEL as ARK_VIDEO_MODEL
from movie.pipeline import Movie, read, write
from movie.retake import prepare_retake
from movie.video_upload import resolve_video_url


class CliVideoWiringTests(unittest.TestCase):
    def test_run_defaults_to_ark_seedance_and_ark_opening_with_video_resolver(self):
        with TemporaryDirectory() as td:
            out = Path(td) / "run-default"
            captured = {}

            def fake_movie(directory, agent, service, *, image_generator=None, **kw):
                captured["directory"] = directory
                captured["service"] = service
                captured["image_generator"] = image_generator
                m = Mock()
                m.run.return_value = directory / "film.mp4"
                return m

            with patch("sys.argv", ["movie", "run", "A clockmaker opens a brass box.", "--output", str(out)]), \
                 patch("movie.__main__.shutil.which", return_value="/usr/bin/ffmpeg"), \
                 patch("movie.ark_video.ark_key", return_value="ark-test-key-0123456789"), \
                 patch("movie.__main__.CodexAgent", return_value=Mock()), \
                 patch("movie.__main__.Movie", side_effect=fake_movie), \
                 patch("movie.__main__.publish_restart_comparison"), \
                 patch("movie.__main__.report", return_value=Path(td) / "report.md"):
                rc = cli.main()

            self.assertEqual(rc, 0)
            progress = read(out / "progress.json")
            self.assertEqual(progress["video_provider"], "ark")
            self.assertEqual(progress["video_model"], ARK_VIDEO_MODEL)
            self.assertEqual(progress["opening_provider"], "ark")
            self.assertEqual(progress["opening_model"], ARK_OPENING_MODEL)
            self.assertIsInstance(captured["service"], ArkVideoClient)
            self.assertIs(captured["service"].video_resolver, resolve_video_url)
            self.assertIsInstance(captured["image_generator"], ArkOpeningImages)

    def test_resume_preserves_existing_provider_unless_overridden(self):
        with TemporaryDirectory() as td:
            run_dir = Path(td) / "legacy-run"
            run_dir.mkdir()
            (run_dir / "story.txt").write_text("Story\n")
            write(run_dir / "progress.json", {
                "provider": "minimax",
                "video_provider": "shuyan",
                "video_region": "海南数眼",
                "video_model": "MiniMax-H3",
                "video_resolution": "768P",
                "opening_provider": "ark",
                "opening_model": ARK_OPENING_MODEL,
                "opening_effort": "2048x1152",
                "region": "cn",
                "model": "MiniMax-H3-Highspeed",
                "resolution": "480P",
                "segments": [],
                "report_date": "2026-12-02T00:00:00",
            })
            captured = {}

            def fake_movie(directory, agent, service, *, image_generator=None, **kw):
                captured["service"] = service
                m = Mock()
                m.run.return_value = directory / "film.mp4"
                return m

            with patch("sys.argv", ["movie", "resume", str(run_dir)]), \
                 patch("movie.__main__.shutil.which", return_value="/usr/bin/ffmpeg"), \
                 patch("movie.shuyan_video.shuyan_key", return_value="sk-shuyan-test-key-0123456789"), \
                 patch("movie.__main__.CodexAgent", return_value=Mock()), \
                 patch("movie.__main__.Movie", side_effect=fake_movie), \
                 patch("movie.__main__.publish_restart_comparison"), \
                 patch("movie.__main__.report", return_value=Path(td) / "report.md"):
                rc = cli.main()

            self.assertEqual(rc, 0)
            self.assertEqual(type(captured["service"]).__name__, "ShuyanH3Client")
            self.assertEqual(read(run_dir / "progress.json")["video_provider"], "shuyan")

            # Now override with --video-provider ark
            with patch("sys.argv", ["movie", "resume", str(run_dir), "--video-provider", "ark"]), \
                 patch("movie.__main__.shutil.which", return_value="/usr/bin/ffmpeg"), \
                 patch("movie.ark_video.ark_key", return_value="ark-test-key-0123456789"), \
                 patch("movie.__main__.CodexAgent", return_value=Mock()), \
                 patch("movie.__main__.Movie", side_effect=fake_movie), \
                 patch("movie.__main__.publish_restart_comparison"), \
                 patch("movie.__main__.report", return_value=Path(td) / "report.md"):
                rc = cli.main()

            self.assertEqual(rc, 0)
            self.assertIsInstance(captured["service"], ArkVideoClient)
            self.assertIs(captured["service"].video_resolver, resolve_video_url)
            self.assertEqual(read(run_dir / "progress.json")["video_provider"], "ark")

    def test_prepare_retake_preserves_ark_video_and_opening_providers(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            library, out = root / "library", root / "retake"
            library.mkdir()
            out.mkdir()
            (library / "story.txt").write_text("Story")
            write(library / "plan.json", {"title": "T", "identities": [], "segments": []})
            write(library / "progress.json", {
                "provider": "minimax",
                "video_provider": "ark",
                "video_region": "火山方舟",
                "video_model": ARK_VIDEO_MODEL,
                "video_resolution": "480p",
                "opening_provider": "ark",
                "opening_model": ARK_OPENING_MODEL,
                "opening_effort": "2048x1152",
            })
            write(library / "references.json", [])
            shot = {"scene_id": "set", "start_frame": 0, "identity_ids": [], "tracks": [],
                    "camera": [{"frame": 0, "position": [1, 1, 2], "target": [0, 0, 0], "fov": 45}]}
            world = {"scenes": [{"id": "set", "description": "Area"}], "entities": []}
            guide, plan = root / "guide.json", root / "plan.json"
            write(guide, {"fps": 24, "frames": 120, "world": world, "shots": [shot]})
            write(plan, {"duration": 5, "prompt": "Advance.",
                         "shots": [{**shot, "camera": [], "description": "Follow."}],
                         "opening_frame": {"description": "Opening.", "reference_ids": []},
                         "references": []})

            prepare_retake(out, guide, plan, library)
            saved = read(out / "progress.json")
            self.assertEqual(saved["video_provider"], "ark")
            self.assertEqual(saved["video_model"], ARK_VIDEO_MODEL)
            self.assertEqual(saved["opening_provider"], "ark")
            self.assertEqual(saved["opening_model"], ARK_OPENING_MODEL)

    def test_pipeline_ark_opening_source_and_person_ref_privacy_filter(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            (root / "story.txt").write_text("Two people meet with a brass key.")
            write(root / "progress.json", {
                "provider": "minimax",
                "video_provider": "ark",
                "opening_provider": "ark",
                "segments": [],
                "initial_references": [],
            })
            prop_ref = root / "refs" / "prop.jpg"
            person_ref = root / "refs" / "person.jpg"
            ark_person_ref = root / "refs" / "ark-person.jpg"
            prop_ref.parent.mkdir(parents=True)
            prop_ref.write_bytes(b"prop")
            person_ref.write_bytes(b"person")
            ark_person_ref.write_bytes(b"ark-person")
            ark_person_ref.with_name("ark-person.jpg.ark-origin.json").write_text("{}")

            identities = [
                {"id": "hero", "kind": "person", "prompt_name": "Hero", "color": "#338bed", "appearance": "Blue coat"},
                {"id": "key", "kind": "prop", "prompt_name": "Brass key", "color": "#e03460", "appearance": "Worn brass"},
            ]
            refs = [
                {"id": "ref-prop", "kind": "identity", "target_id": "key", "view": "front", "file": "refs/prop.jpg"},
                {"id": "ref-person", "kind": "identity", "target_id": "hero", "view": "front", "file": "refs/person.jpg"},
                {"id": "ref-ark-person", "kind": "identity", "target_id": "hero", "view": "side", "file": "refs/ark-person.jpg"},
            ]

            movie = Movie(root, Mock(), Mock(), image_generator=None)
            self.assertEqual(movie._opening_source_tag(), "ark-seedream")
            # Verify prepare_opening uses ArkOpeningImages when image_generator is None
            with patch("movie.ark_opening.ArkOpeningImages.generate", side_effect=lambda _d, _s, out: Path(out).write_bytes(b"png") or Path(out)) as gen_mock:
                attempt = root / "segment-01" / "attempt-01"
                attempt.mkdir(parents=True)
                opening = movie.prepare_opening(
                    attempt,
                    {"shots": [{"identity_ids": ["hero", "key"]}],
                     "opening_frame": {"description": "A quiet room.", "reference_ids": []}},
                    refs,
                    "opening",
                    None,
                    identities=identities,
                )
            gen_mock.assert_called_once()
            self.assertEqual(opening["source"], "ark-seedream")

            # Verify generate_segment filters non-Ark person identity crops when video_provider == "ark"
            plan_seg = {
                "duration": 4,
                "prompt": "Hero holds the brass key.",
                "shots": [{"start_frame": 0, "scene_id": "room", "description": "Hero holds key.",
                           "identity_ids": ["hero", "key"],
                           "camera": [{"frame": 0, "position": [0, 1.5, 3], "target": [0, 1, 0], "fov": 45}],
                           "tracks": [{"entity_id": "key", "action": "rests", "keys": [{"frame": 0, "position": [0, 1, 0], "yaw": 0}]}]}],
                "setup": {"scenes": [], "entities": []},
                "opening_frame": {"description": "Hero holds key.", "reference_ids": []},
                "references": [{"reference_id": r["id"], "reason": "keep"} for r in refs],
            }
            seg_dir = root / "segment-02"
            seg_attempt = seg_dir / "attempt-01"
            seg_attempt.mkdir(parents=True)
            write(seg_attempt / "plan.json", plan_seg)
            write(seg_attempt / "opening-source.json", {
                "file": "segment-02/attempt-01/opening-frame.png",
                "description": "Hero holds key.",
                "entry_transition": "cut",
                "reference_ids": [],
                "source": "ark-seedream",
                "image_prompt": "Hero holds key.",
                "image_sources": [],
                "image_recipe": "story_and_library",
                "seed_frame": None,
                "layout_frame": None,
            })
            (seg_attempt / "opening-frame.png").write_bytes(b"png")
            proxy = seg_attempt / "proxy.mp4"
            proxy.write_bytes(b"proxy")
            world = {
                "scenes": [{"id": "room", "description": "Room", "enclosure": None}],
                "entities": [
                    {"id": "room_floor", "kind": "architecture", "scene_id": "room",
                     "position": [0, 0, 0], "yaw": 0, "size": [4, 0.2, 4],
                     "parts": [{"id": "body", "parent_id": None, "shape": "box", "position": [0, 0, 0], "rotation": [0, 0, 0], "size": [4, 0.2, 4]}]},
                    {"id": "key", "kind": "prop", "scene_id": "room", "label": "Brass key",
                     "position": [0, 1, 0], "yaw": 0, "size": [0.1, 0.1, 0.1],
                     "parts": [{"id": "body", "parent_id": None, "shape": "box", "position": [0, 0, 0], "rotation": [0, 0, 0], "size": [0.1, 0.1, 0.1]},
                               {"id": "bit", "parent_id": "body", "shape": "box", "position": [0, 0, 0.05], "rotation": [0, 0, 0], "size": [0.05, 0.05, 0.05]}]},
                ],
                "connections": [],
            }
            plan_seg["setup"] = {"scenes": [], "entities": [], "connections": []}
            write(seg_attempt / "plan.json", plan_seg)

            submitted_images = []
            def fake_gen_video(_attempt, _prompt, chosen, _proxy, _duration, *, first_frame=None):
                submitted_images.extend(r["id"] for r in chosen)
                out_v = seg_attempt / "video.mp4"
                out_v.write_bytes(b"video")
                return out_v

            fake_review = (
                {"observed_cuts": [], "issues": [], "observations": "ok",
                 "scene_updates": [], "entity_updates": [], "reference_candidates": []},
                world,
                {"pass": True, "expected_cuts": [], "observed_cuts": [], "cut_errors": [], "retry_issues": []},
            )
            with patch.object(movie, "render_from_photo", return_value=proxy), \
                 patch("movie.screen_guidance.screen_guidance", return_value=None), \
                 patch.object(movie, "generate_video", side_effect=fake_gen_video), \
                 patch.object(movie, "review_video", return_value=fake_review):
                movie.generate_segment(
                    2, {"duration": 4, "prompt": "Hero holds the brass key.", "shots": [{"start_frame": 0, "scene_id": "room", "description": "Hero holds key."}]},
                    seg_dir, world, refs, transition="cut", prior_frame=None,
                    identities=identities, identity_history={}, approved_plan=plan_seg, max_attempts=1,
                )
            self.assertEqual(submitted_images, ["ref-prop", "ref-ark-person"])
