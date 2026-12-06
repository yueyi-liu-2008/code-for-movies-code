import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from movie.atlas_images import AtlasImages, EDIT_MODEL, TEXT_MODEL
from movie.geometry import WIDTH, HEIGHT
from movie.opening_images import OpeningImageError


class AtlasImagesTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.output = self.root / "opening-frame.png"
        patcher = patch("movie.atlas_images.AtlasH3Client")
        self.client = patcher.start().return_value
        self.addCleanup(patcher.stop)
        self.client._atlas_json.return_value = {"data": {"id": "test-job"}}
        self.client.status.return_value = {"status": "succeeded", "content": {"url": "https://example.test/image"}}
        self.client.download.side_effect = lambda _, dest: Image.new("RGB", (1024, 576), "crimson").save(dest)
        self.images = AtlasImages(poll_interval=0)

    def request(self):
        return json.loads(self.client._atlas_json.call_args.args[2])

    def test_text_generation_and_atomic_png(self):
        self.assertEqual(self.images.generate("First shot", [], self.output), self.output)
        request = self.request()
        self.assertEqual(request["model"], TEXT_MODEL)
        self.assertNotIn("images", request)
        self.assertEqual(request["size"], "2048x1152")
        with Image.open(self.output) as frame:
            self.assertEqual((frame.format, frame.mode, frame.size), ("PNG", "RGB", (WIDTH, HEIGHT)))
        manifest = json.loads(self.output.with_suffix(".atlas.json").read_text())
        self.assertEqual(manifest["prediction_id"], "test-job")
        self.assertEqual(manifest["state"], "completed")

    def test_reference_order_and_resume(self):
        refs = [self.root / "actor.jpg", self.root / "room.png"]
        for path in refs:
            Image.new("RGB", (32, 32), "green").save(path)
        self.client._upload.side_effect = lambda path, mime, kind: {"url": "https://example.test/" + path.name}
        self.images.timeout = 0
        with self.assertRaisesRegex(OpeningImageError, "pending"):
            self.images.generate("Keep the actor and room", refs, self.output)
        self.images.timeout = 10
        self.images.generate("Keep the actor and room", refs, self.output)
        self.client._atlas_json.assert_called_once()
        self.assertEqual(self.client._upload.call_count, 2)
        self.assertEqual(self.request()["model"], EDIT_MODEL)
        self.assertEqual(self.request()["images"], ["https://example.test/actor.jpg", "https://example.test/room.png"])

    def test_invalid_references_never_submit(self):
        path = self.root / "source.txt"
        path.write_text("data")
        with self.assertRaises(ValueError):
            self.images.generate("shot", [path], self.output)
        self.client._upload.assert_not_called()
        self.client._atlas_json.assert_not_called()

    def test_resume_preserves_paid_prompt_and_attachment_order_after_recipe_upgrade(self):
        source = self.root / "layout.png"
        Image.new("RGB", (32, 18), "gray").save(source)
        self.client._upload.return_value = {"url": "https://example.test/layout"}
        self.images.timeout = 0
        with self.assertRaisesRegex(OpeningImageError, "pending"):
            self.images.generate("Original framing brief", [source], self.output)
        manifest = self.output.with_suffix(".atlas.json")
        recorded = json.loads(manifest.read_text())["request"]
        self.images.timeout = 10
        with self.assertRaisesRegex(OpeningImageError, "different references"):
            self.images.resume([], self.output)
        self.images.resume([source], self.output)
        self.assertEqual(json.loads(manifest.read_text())["request"], recorded)
        self.client._atlas_json.assert_called_once()
        self.client._upload.assert_called_once()


if __name__ == "__main__":
    unittest.main()
