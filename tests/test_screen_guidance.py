import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from movie.media import ffmpeg
from movie.screen_guidance import HEIGHT, WIDTH, _frame_rows, _palette, screen_guidance


def entity(eid, color, kind="prop", scene="here"):
    return {"id": eid, "color": color, "kind": kind, "scene_id": scene}


def shot(start, *ids):
    return {
        "start_frame": start,
        "identity_ids": list(ids),
        "tracks": [{"entity_id": eid} for eid in ids],
    }


class ScreenGuidanceTests(unittest.TestCase):
    def test_real_video_samples_all_shots_even_with_motion_and_a_cut(self):
        plan = {"duration": 2, "shots": [shot(0, "alpha"), shot(24, "beta")]}
        # Both colors appear in both shots. Report only the explicit current identity.
        world = {"entities": [entity("alpha", "#e03460"), entity("beta", "#338bed")]}
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            for i in range(48):
                frame = Image.new("RGB", (WIDTH, HEIGHT), "#aaa9a6")
                draw = ImageDraw.Draw(frame)
                x = 20 + i if i < 24 else 105
                draw.rectangle((x, 20, x + 51, 64), fill="#e03460")
                draw.rectangle((153, 70, 204, 113), fill="#338bed")
                draw.point((245, 139), fill="#e03460")
                frame.save(work / f"{i:02d}.png")
            path = work / "source.mp4"
            ffmpeg(
                "-v",
                "error",
                "-framerate",
                "24",
                "-i",
                work / "%02d.png",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                path,
            )
            observed = screen_guidance(path, plan, world)
            self.assertEqual(observed["columns"], ["frame", "id", "cx", "cy", "w", "h"])
            self.assertEqual(
                [(r[0], r[1]) for r in observed["rows"]],
                [(0, "alpha"), (12, "alpha"), (23, "alpha"), (24, "beta"), (36, "beta"), (47, "beta")],
            )
            for frame, eid, cx, cy, width, height in observed["rows"]:
                wanted = (
                    (100 * (20 + frame + 26) / WIDTH, 100 * 42.5 / HEIGHT)
                    if eid == "alpha"
                    else (70, 64)
                )
                self.assertAlmostEqual(cx, wanted[0], delta=1.1)
                self.assertAlmostEqual(cy, wanted[1], delta=1.1)
                self.assertAlmostEqual(width, 20, delta=1)
                self.assertAlmostEqual(height, 30, delta=2)
            bounded = screen_guidance(path, plan, world, max_rows=2)
            self.assertEqual(bounded["rows"], [observed["rows"][0], observed["rows"][-1]])
            self.assertEqual(screen_guidance(path, {**plan, "duration": 5}, world)["rows"], [])

    def test_hue_wrap_and_detached_speckles_do_not_enlarge_the_region(self):
        palette = _palette({"entities": [entity("x", "#fb1831")]}, [shot(0, "x")])
        frame = Image.new("RGB", (WIDTH, HEIGHT), "#b2b2b2")
        draw = ImageDraw.Draw(frame)
        draw.rectangle((20, 42, 75, 96), fill="#ef221b")  # Hue 1 wraps to the registered hue 250.
        draw.rectangle((208, 12, 214, 18), fill="#f91022")
        rows = _frame_rows(frame, ["x"], palette)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0][1], 19, delta=1)
        self.assertAlmostEqual(rows[0][3], 22, delta=1)
        draw.rectangle((145, 40, 211, 97), fill="#df1422")
        self.assertEqual(_frame_rows(frame, ["x"], palette), [])

    def test_neutral_offscreen_ambiguous_and_solid_color_observations_are_omitted(self):
        s = shot(0, "gray", "red", "extra", "blue")
        world = {
            "entities": [
                entity("gray", "#cccccc"),
                entity("red", "#fc2346"),
                entity("extra", "#ca1943"),
                entity("blue", "#338bed"),
            ]
        }
        palette = _palette(world, [s])
        self.assertEqual(set(palette), {"blue"})
        for shade in ("#aaa9a7", "#338bed", "#08080a"):
            img = Image.new("RGB", (WIDTH, HEIGHT), shade)
            self.assertEqual(_frame_rows(img, ["blue"], palette), [])
        # A static subject located in another set is not eligible.
        blank = {**s, "tracks": [], "scene_id": "elsewhere"}
        with patch("movie.screen_guidance.ffmpeg") as decode:
            self.assertEqual(
                screen_guidance("unused", {"duration": 1, "shots": [blank]}, world)["rows"], []
            )
            decode.assert_not_called()

    def test_static_explicit_subjects_follow_their_actual_scene_across_cuts(self):
        world = {
            "entities": [
                entity("first", "#e03460", "person", "a"),
                entity("second", "#338bed", "prop", "b"),
            ],
            "connections": [],
        }
        shots = [
            {
                "start_frame": i,
                "scene_id": region,
                "identity_ids": ["first", "second"],
                "tracks": [{"entity_id": "first", "keys": [{"frame": i}]}] if i == 2 else [],
            }
            for i, region in enumerate(("a", "b", "b", "b"))
        ]
        plan = {"duration": 1, "frame_count": 4, "shots": shots}
        image = Image.new("RGB", (WIDTH, HEIGHT), "#adadad")
        draw = ImageDraw.Draw(image)
        draw.rectangle((10, 15, 30, 62), fill="#e03460")
        draw.rectangle((140, 24, 185, 70), fill="#338bed")
        with patch("movie.screen_guidance.ffmpeg", return_value=image.tobytes() * 4):
            seen = [(row[0], row[1]) for row in screen_guidance(None, plan, world)["rows"]]
        self.assertEqual(
            seen,
            [(0, "first"), (1, "second"), (2, "first"), (2, "second"), (3, "first"), (3, "second")],
        )
