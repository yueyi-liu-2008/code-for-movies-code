import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from movie.geometry import PROXY_VERSION, build_simulation, render_detailed, render_proxy
from movie.media import ffmpeg
from movie.pipeline import Movie
from movie.proxy_quality import ProxyQualityError, check_opening_cast, failure, inspect_proxy, lens_repairs


def media(path, visible):
    filters = "color=c=0xa82345:size=160x90:rate=24:duration=1"
    if visible:
        filters += ",drawbox=x=50:y=25:w=60:h=35:color=gray:t=fill"
    ffmpeg("-loglevel", "error", "-y", "-f", "lavfi", "-i", filters, "-c:v", "libx264", path)


def scene(fov):
    world = {"scenes": [{"id": "room"}], "entities": []}
    plan = {"duration": 1, "shots": [{"description": "Locked closeup.", "start_frame": 0,
            "scene_id": "room", "camera": [{"frame": 0, "fov": fov}], "tracks": []}]}
    return world, plan


class ProxyQualityTests(unittest.TestCase):
    def test_fitted_cast_obscured_by_a_dominant_prop(self):
        world = {"entities": [{"id": "one", "kind": "person", "color": "#d82f64"},
                              {"id": "two", "kind": "person", "color": "#318ae0"},
                              {"id": "set_piece", "kind": "prop", "color": "#e9a02b"}]}
        shot = {"start_frame": 0, "end_frame": 24, "description": "Two people exchange a parcel.",
                "identity_ids": ["one", "two", "set_piece"]}
        fit = {"matches": [{"entity_id": "one", "photo_xy": [20, 30]},
                           {"entity_id": "one", "photo_xy": [20, 70]},
                           {"entity_id": "two", "photo_xy": [75, 40]}]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = Image.new("RGB", (160, 90), "#e9a02b")
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 159, 8), fill="#b7b7b7")
            draw.rectangle((36, 9, 41, 13), fill="#d82f64")
            draw.rectangle((92, 9, 97, 13), fill="#318ae0")
            png, mp4 = root / "guide.png", root / "guide.mp4"
            image.save(png)
            ffmpeg("-loglevel", "error", "-loop", "1", "-i", png, "-t", "1", "-r", "24",
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", mp4)
            spec = {"world": world, "shots": [shot], "frames": 24}
            self.assertIn("set_piece", inspect_proxy(mp4, spec)[0]["cast_error"])
            with self.assertRaisesRegex(ProxyQualityError, "photographed actors"):
                check_opening_cast(png, world, shot, fit)
            self.assertIsNone(check_opening_cast(png, world, shot, {"matches": fit["matches"][:2]}))
            shot["description"] = "A prop insert on the orange surface."
            self.assertTrue(inspect_proxy(mp4, spec)[0]["passed"])
            draw.rectangle((0, 0, 48, 60), fill="#d82f64")
            image.save(png)
            self.assertGreater(check_opening_cast(png, world, shot, fit)["one"], 10)

    def test_proxy_and_detailed_export_retry_a_flash_once_and_only_publish_a_good_take(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            stable, flashing = root / "stable.mp4", root / "flash.mp4"
            media(stable, True)
            ffmpeg("-loglevel", "error", "-i", stable, "-vf",
                   "drawbox=x=5:y=4:w=65:h=75:color=white:t=fill:enable='eq(n,8)'",
                   "-c:v", "libx264", flashing)
            (root / "progress.json").write_text('{"segments":[]}')
            (root / "story.txt").write_text("Orbit.")
            world, plan = scene(44)
            plan.update(prompt="Orbit.", references=[], setup={"scenes": [], "entities": []})
            plan["shots"][0]["camera"] = [
                {"frame": 0, "position": [0, 1, 3], "target": [0, 1, 0], "fov": 44},
                {"frame": 23, "position": [2, 1, 2], "target": [0, 1, 0], "fov": 44}]
            for detailed in (False, True):
                for recoverable in (False, True):
                    with self.subTest(detailed=detailed, recoverable=recoverable):
                        home = root / f"case-{detailed}-{recoverable}"
                        home.mkdir()
                        folder = home if detailed else home / "attempt-01"
                        report = folder / ("render_quality.json" if detailed else "proxy_quality.json")
                        video = folder / ("white_model.mp4" if detailed else "proxy.mp4")
                        calls = []

                        def render(simulation, data, candidate, camera, *, samples=1):
                            calls.append((samples, copy.deepcopy(simulation)))
                            candidate.write_bytes((stable if recoverable and samples == 2 else flashing).read_bytes())
                            data.write_text(json.dumps(simulation))
                            camera.write_text(json.dumps(simulation["shots"][0]["camera"]))

                        def export():
                            if detailed:
                                return render_detailed(world, plan, folder)
                            if recoverable:
                                return render_proxy(world, plan, folder)
                            # Exercise the real H3 boundary on a take whose camera is approved.
                            return movie.generate_segment(2, plan, home, world, [], transition="cut",
                                                          prior_frame=None, identities=[], identity_history={},
                                                          approved_plan=plan, max_attempts=1)

                        service = Mock()
                        images = Mock()
                        images.generate.side_effect = lambda prompt, sources, output: Image.new("RGB", (160, 90)).save(output)
                        movie = Movie(root, Mock(), service, image_generator=images)
                        with patch("movie.geometry._render", side_effect=render), \
                             patch("movie.opening_camera.fit_opening_camera",
                                   return_value=(plan["shots"][0]["camera"][0], {})):

                            if recoverable:
                                self.assertEqual(export(), video)
                                self.assertEqual(video.read_bytes(), stable.read_bytes())
                            else:
                                with self.assertRaisesRegex(ProxyQualityError, "frame 8"):
                                    export()
                                self.assertFalse(video.exists())
                                self.assertFalse((folder / "proxy_manifest.json").exists())
                                self.assertFalse((folder / "submission.json").exists())
                        service.submit.assert_not_called()
                        self.assertEqual([samples for samples, _ in calls], [1, 2])
                        self.assertEqual(calls[0][1], calls[1][1])
                        saved = json.loads(report.read_text())
                        self.assertEqual(saved["render_samples"], 2)
                        self.assertEqual(saved["motion_passed" if detailed else "passed"], recoverable)
                        self.assertEqual(saved["before_repair"][0]["flash_events"][0]["frame"], 8)
                        self.assertEqual(saved["shots"][0]["flash_count"], int(not recoverable))

    def test_temporal_gate_flags_large_bright_and_dark_patches_inside_a_shot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for frame in range(24):
                image = Image.new("RGB", (160, 90), "#666666" if frame < 12 else "#aaaaaa")
                draw = ImageDraw.Draw(image)
                draw.rectangle((5, 5, 30, 80), fill="#282828")
                if frame in (7, 16):
                    draw.rectangle((75, 30, 158, 70), fill="#eeeeee" if frame == 7 else "#222222")
                image.save(path / f"{frame:02}.png")
            ffmpeg("-loglevel", "error", "-framerate", "24", "-i", path / "%02d.png",
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", path / "guide.mp4")
            world, plan = scene(1.25)
            plan["shots"].append({**plan["shots"][0], "start_frame": 12,
                                  "camera": [{"frame": 12, "fov": 1.25}]})
            simulation = build_simulation(world, plan)
            results = inspect_proxy(path / "guide.mp4", simulation)
            self.assertEqual([r["passed"] for r in results], [False, False])
            self.assertEqual([r["flash_count"] for r in results], [1, 1])
            for row, frame, polarity in zip(results, [7, 16], ["bright", "dark"]):
                peak = row["flash_peak"]
                self.assertEqual([peak], row["flash_events"])
                self.assertEqual((peak["frame"], peak["polarity"]), (frame, polarity))
                self.assertAlmostEqual(peak["time_seconds"], frame / 24, places=4)
                self.assertGreater(peak["area_percent"], 18)
            self.assertIn("frame 7", failure(results))
            self.assertEqual(lens_repairs(simulation["shots"], results), [])

    def test_motion_and_an_intentional_one_frame_cutaway_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for frame in range(24):
                image = Image.new("RGB", (160, 90), "#606060" if frame != 12 else "#dddddd")
                draw = ImageDraw.Draw(image)
                draw.rectangle((5, 10, 15, 65), fill="#101010")
                # A fast, constant-appearance object crosses its own width per frame.
                x = (frame % 9) * 25 - 35
                draw.rectangle((x, 40, x + 22, 85), fill="#ffffff")
                image.save(path / f"{frame:02}.png")
            ffmpeg("-loglevel", "error", "-framerate", "24", "-i", path / "%02d.png",
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", path / "guide.mp4")
            shots = [{"start_frame": start, "end_frame": end} for start, end in [(0, 12), (12, 13), (13, 24)]]
            results = inspect_proxy(path / "guide.mp4", {"frames": 24, "shots": shots, "fps": 24})
            self.assertTrue(all(row["passed"] and row["flash_count"] == 0 for row in results))

    def test_each_shot_checked_and_legitimate_static_image_kept(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "guide.mp4"
            media(path, True)
            world, plan = scene(1.25)
            simulation = build_simulation(world, plan)
            self.assertTrue(inspect_proxy(path, simulation)[0]["passed"])
            subject = {"id": "walker", "size": [0.6, 1.7, 0.4]}
            simulation["world"]["entities"] = [subject]
            shot = simulation["shots"][0]
            shot.update(description="Locked wide shot.", identity_ids=["walker"])
            shot["camera"][0].update(position=[0, 1, 3], target=[0, 1, 0])
            self.assertIn("lens_error", inspect_proxy(path, simulation)[0])
            shot["camera"][0]["position"] = [0, 1, 120]
            self.assertTrue(inspect_proxy(path, simulation)[0]["passed"])
            media(path, False)
            simulation["shots"] = [
                {"start_frame": 0, "end_frame": 12, "description": "A locked shot of the car."},
                {"start_frame": 12, "end_frame": 24, "description": "A solid-color frame."}]
            self.assertEqual([r["passed"] for r in inspect_proxy(path, simulation)], [False, True])

    def test_unsubmitted_cache_heals_and_matches_old_plan_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory)
            world, plan = scene(1.25)
            raw_plan = copy.deepcopy(plan)
            data = attempt / "simulation" / "scene.json"
            data.parent.mkdir()
            data.write_text(json.dumps(build_simulation(world, plan)))
            (attempt / "camera_trajectory.json").write_text("{}")
            (attempt / "proxy_manifest.json").write_text(json.dumps({"proxy_version": PROXY_VERSION}))
            media(attempt / "proxy.mp4", False)

            def render(simulation, data, video, camera):
                data.write_text(json.dumps(simulation))
                camera.write_text("{}")
                media(video, simulation["shots"][0]["camera"][0]["fov"] > 40)

            with patch("movie.geometry._render", side_effect=render) as renderer:
                render_proxy(world, plan, attempt)
                self.assertAlmostEqual(plan["shots"][0]["camera"][0]["fov"], 71.620, places=3)
                self.assertTrue(json.loads((attempt / "proxy_quality.json").read_text())["passed"])
                render_proxy(world, raw_plan, attempt)
                self.assertEqual(raw_plan, plan)
                self.assertEqual(renderer.call_count, 1)

    def test_unusable_normal_lens_stops_and_submitted_files_are_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory)
            world, plan = scene(44)

            def render(simulation, data, video, camera):
                data.write_text(json.dumps(simulation))
                camera.write_text("{}")
                media(video, False)

            with patch("movie.geometry._render", side_effect=render):
                with self.assertRaisesRegex(ProxyQualityError, "shot 1"):
                    render_proxy(world, plan, attempt)
            self.assertFalse(json.loads((attempt / "proxy_quality.json").read_text())["passed"])
            video = attempt / "proxy.mp4"
            video.write_bytes(b"already submitted")
            (attempt / "submission.json").write_text('{"state":"submitted", "task_id":"existing"}')
            self.assertEqual(render_proxy(world, plan, attempt).read_bytes(), b"already submitted")

    def test_replan_can_replace_rejected_cache_and_keep_a_legitimate_telephoto(self):
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory)
            world, plan = scene(44)
            data = attempt / "simulation" / "scene.json"
            data.parent.mkdir()
            data.write_text(json.dumps(build_simulation(world, plan)))
            (attempt / "camera_trajectory.json").write_text("{}")
            (attempt / "proxy_manifest.json").write_text(json.dumps({"proxy_version": PROXY_VERSION}))
            media(attempt / "proxy.mp4", False)
            with self.assertRaises(ProxyQualityError):
                render_proxy(world, plan, attempt)

            def render(simulation, data, video, camera):
                data.write_text(json.dumps(simulation))
                camera.write_text("{}")
                media(video, True)

            world, reframed = scene(1.25)
            with patch("movie.geometry._render", side_effect=render) as renderer:
                render_proxy(world, reframed, attempt)
                renderer.assert_called_once()
                self.assertEqual(reframed["shots"][0]["camera"][0]["fov"], 1.25)
                self.assertTrue(json.loads((attempt / "proxy_quality.json").read_text())["passed"])
                with self.assertRaisesRegex(ValueError, "different simulation"):
                    render_proxy(world, plan, attempt)
