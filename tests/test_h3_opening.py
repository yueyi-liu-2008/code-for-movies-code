import base64
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from movie.h3 import APIError, H3Client, build_request


def data(content, kind):
    return base64.b64decode(content[f"{kind}_url"]["url"].split(",", 1)[1])


class H3OpeningTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.opening = self.media("opening.png", b"opening")
        self.identity = self.media("identity.jpg", b"identity")
        self.proxy = self.media("proxy.mp4", b"proxy")

    def media(self, name, content):
        path = self.directory / name
        path.write_bytes(content)
        return path

    def test_opening_without_other_media_uses_native_first_frame(self):
        request = build_request("Start here.", first_frame=self.opening)
        text, image = request["content"]
        self.assertEqual(text["text"], "Start here.")
        self.assertEqual(image["role"], "first_frame")
        self.assertEqual(data(image, "image"), b"opening")
        self.assertEqual(request["ratio"], "16:9")
        self.assertEqual(request["model"], "MiniMax-H3-Highspeed")
        self.assertEqual(request["resolution"], "480P")

    def test_opening_precedes_identity_and_proxy_in_mixed_request(self):
        client = H3Client(api_key="local-test", model="MiniMax-H3-Lite")
        with patch.object(client, "_json", return_value={"task_id": "dummy"}) as post:
            task_id = client.submit("Begin with <Picture 1>.", [self.identity], self.proxy, 8,
                                    first_frame=self.opening)
        request = post.call_args.args[2]
        self.assertEqual(task_id, "dummy")
        self.assertEqual(request["duration"], 8)
        self.assertEqual(request["model"], "MiniMax-H3-Lite")
        opening, identity, proxy = request["content"][1:]
        self.assertEqual([item["role"] for item in (opening, identity, proxy)],
                         ["reference_image", "reference_image", "reference_video"])
        self.assertEqual(data(opening, "image"), b"opening")
        self.assertEqual(data(identity, "image"), b"identity")
        self.assertEqual(data(proxy, "video"), b"proxy")

    def test_opening_counts_against_nine_reference_images(self):
        request = build_request("Generate.", [self.identity] * 8, first_frame=self.opening)
        self.assertEqual(len(request["content"]), 10)
        self.assertEqual(request["content"][1]["role"], "reference_image")
        self.assertEqual(len(build_request("Generate.", [self.identity] * 9)["content"]), 10)
        with self.assertRaisesRegex(APIError, "up to nine"):
            build_request("Generate.", [self.identity] * 9, first_frame=self.opening)
