"""Check actual rendered MP4 pixels as well as the camera sidecar at every frame."""

import copy
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from movie.geometry import WEB
from movie.node_runtime import resolve_node_binary


class Mp4TimingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.node, cls.ffmpeg = resolve_node_binary(), shutil.which("ffmpeg")
        playwright_available = any(path.exists() for path in (
            WEB / "node_modules/playwright",
            Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright",
        ))
        if not cls.node or not cls.ffmpeg or not (os.getenv("CODE_MOVIES_PLAYWRIGHT") or playwright_available):
            raise unittest.SkipTest("Frame rendering requires Node, Playwright and FFmpeg")

    def export(self, root, config):
        source, movie, trajectory = [root / p for p in ("scene.json", "render.mp4", "camera.json")]
        source.write_text(json.dumps(config))
        subprocess.run([self.node, str(WEB / "export.cjs"), str(source), str(movie), str(trajectory)],
                       capture_output=True, check=True, timeout=90)
        out = subprocess.run([self.ffmpeg, "-hide_banner", "-loglevel", "info", "-i", str(movie),
                              "-vf", "showinfo", "-fps_mode", "passthrough",
                              "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             check=True, capture_output=True)
        times = [float(v) for v in re.findall(rb"\bn:\s*\d+\s+pts:\s*\d+\s+pts_time:([\d.]+)", out.stderr)]
        stride = config["width"] * config["height"] * 3
        self.assertEqual(len(times), config["frames"])
        self.assertEqual(len(out.stdout), stride * config["frames"])
        frames = [out.stdout[i:i + stride] for i in range(0, len(out.stdout), stride)]
        return frames, times, json.loads(trajectory.read_text())["trajectory"]

    def test_encoded_marker_matches_its_requested_frame_across_cut(self):
        width, height, fps, count, cut = 256, 144, 24, 32, 16
        part = {"id": "marker", "parent_id": None, "shape": "box", "position": [0, 0, 0],
                "rotation": [0, 0, 0], "size": [.3, .3, .01]}
        entity = {"id": "marker", "scene_id": "set", "kind": "prop", "position": [0, 0, 0],
                  "yaw": 0, "parts": [part]}
        config = {"world": {"connections": [], "entities": [entity]}, "width": width, "height": height,
                  "fps": fps, "frames": count, "prop_colors": {"marker": "#fa1029"}, "shots": []}
        expected_centers = []
        pixels_per_meter = height / (8 * math.tan(math.radians(20)))
        for start, end, direction in [(0, cut, 1), (cut, count, -1)]:
            shot = {"start_frame": start, "end_frame": end, "scene_id": "set", "camera": [
                {"frame": start, "position": [0, 0, 4 * direction], "target": [0, 0, 0], "fov": 40}],
                "tracks": [{"entity_id": "marker", "keys": []}]}
            for i in range(start, end):
                x = (i - 15.5) * .12
                y = -.35 * direction
                shot["tracks"][0]["keys"].append({"frame": i, "position": [x, y, 0], "yaw": 0})
                expected_centers.append((width / 2 - .5 + x * direction * pixels_per_meter,
                                         height / 2 - .5 - y * pixels_per_meter))
            config["shots"].append(shot)

        with TemporaryDirectory() as folder:
            frames, times, states = self.export(Path(folder), config)
            self.assertEqual([s["frame"] for s in states], list(range(count)))
            self.assertEqual([s["frame"] for s in states if s["hard_cut"]], [cut])

            for i, (t, (x, y)) in enumerate(zip(times, expected_centers)):
                with self.subTest(frame=i):
                    self.assertAlmostEqual(t, i / fps, delta=0.00001)
                    im = Image.frombytes("RGB", (width, height), frames[i])
                    row = im.crop((0, round(y), width, round(y) + 1))
                    column = im.crop((round(x), 0, round(x) + 1, height))
                    for line, center in ((row, x), (column, y)):
                        marker = [n for n, (r, g, b) in enumerate(line.getdata())
                                  if r > g + 50 and r > b + 40]
                        self.assertTrue(marker)
                        self.assertAlmostEqual((marker[0] + marker[-1]) / 2, center, delta=1.1)

    def test_legacy_fallback_only_in_views_without_authored_ground(self):
        width, height, fps = 160, 96, 24
        floor = {"id": "floor", "parent_id": None, "shape": "box", "position": [0, -.05, 0],
                 "rotation": [0, 0, 0], "size": [1.5, .1, 1.2]}
        architecture = {"id": "platform", "kind": "architecture", "scene_id": "platform",
                        "position": [0, 0, 0], "yaw": 0, "parts": [floor]}
        shots = []
        for i, region in enumerate(("platform", "empty", "platform")):
            start = 3 * i
            shots.append({"scene_id": region, "start_frame": start, "end_frame": start + 3,
                          "tracks": [], "camera": [{"frame": start, "position": [0, 2, 3],
                                                    "target": [0, 0, 0], "fov": 45}]})
        config = {"world": {"scenes": [{"id": "platform"}, {"id": "empty"}], "entities": [architecture]},
                  "width": width, "height": height, "fps": fps, "frames": 3, "shots": shots[:1]}
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with_floor = self.export(root, config)[0]
            connected = copy.deepcopy(config)
            connected["world"]["connections"] = []
            reference = self.export(root, connected)[0]
            for i, (legacy_frame, reference_frame) in enumerate(zip(with_floor, reference)):
                self.assertTrue(legacy_frame == reference_frame, f"Authored-ground frame {i} changed")

            config.update(frames=9, shots=shots)
            legacy = self.export(root, config)[0]
            # Away from the small modeled platform, the legacy no-geometry shot needs a
            # visible ground. Both visits to the authored platform should show its background.
            for i, frame in enumerate(legacy):
                pixel = 3 * ((height - 8) * width + 8)
                corner_delta = max(abs(frame[pixel + c] - with_floor[0][pixel + c]) for c in range(3))
                with self.subTest(frame=i):
                    if 3 <= i < 6:
                        self.assertGreater(corner_delta, 10)
                    else:
                        self.assertLessEqual(corner_delta, 3)
