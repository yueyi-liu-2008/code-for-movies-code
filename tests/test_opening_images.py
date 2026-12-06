from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from movie.opening_images import (
    IMAGE_EFFORT,
    IMAGE_MODEL,
    OpeningImageError,
    OpeningImages,
    _save_png,
)


class OpeningImagesTest(unittest.TestCase):
    def test_routes_ordered_references_to_ark_opening_and_resizes_png(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene, subject = root / "scene.jpg", root / "subject.png"
            Image.new("RGB", (320, 256)).save(scene)
            Image.new("RGB", (320, 256)).save(subject)
            destination = root / "attempt" / "opening.png"
            raw_generated = root / "raw.png"
            Image.new("RGB", (512, 384), "blue").save(raw_generated, format="PNG")

            calls = []

            def fake_ark_generate(description, sources, output):
                calls.append((description, list(sources), output))
                _save_png(raw_generated, output)
                return output

            with patch("movie.ark_opening.ArkOpeningImages.generate", side_effect=fake_ark_generate):
                result = OpeningImages(timeout=120).generate(
                    "A tight view at the start of the shot",
                    [scene, subject],
                    destination,
                )

            self.assertEqual(result, destination)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], "A tight view at the start of the shot")
            self.assertEqual(calls[0][1], [scene.resolve(), subject.resolve()])
            self.assertEqual(calls[0][2], destination)
            with Image.open(result) as image:
                self.assertEqual(image.size, (960, 540))
                self.assertEqual(image.format, "PNG")

    def test_validates_inputs_and_rejects_unreadable_or_small_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "opening.png"

            with self.assertRaises(ValueError):
                OpeningImages().generate("   ", [], output)

            bad_file = root / "not_image.txt"
            bad_file.write_text("hi", encoding="utf-8")
            with self.assertRaises(ValueError):
                OpeningImages().generate("A room", [bad_file], output)

            corrupt = root / "corrupt.png"
            corrupt.write_bytes(b"not an image")
            with self.assertRaisesRegex(OpeningImageError, "unreadable"):
                _save_png(corrupt, output)
            self.assertFalse(output.exists())

            tiny = root / "tiny.png"
            Image.new("RGB", (128, 128)).save(tiny, format="PNG")
            with self.assertRaisesRegex(OpeningImageError, "256"):
                _save_png(tiny, output)
            self.assertFalse(output.exists())

    def test_zero_legacy_codex_or_gpt6_literals(self):
        self.assertEqual(IMAGE_MODEL, "doubao-seedream-5-0-pro-260628")
        self.assertEqual(IMAGE_EFFORT, "2048x1152")
        content = (Path(__file__).resolve().parents[1] / "movie" / "opening_images.py").read_text(encoding="utf-8")
        self.assertIsNone(
            re.search(r"\bcodex\b|gpt-6|chatgpt\.com/backend-api|atlascloud", content, re.IGNORECASE)
        )
