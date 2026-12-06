import base64
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from movie.atlas_video import AtlasH3Client
from movie.h3 import APIError, SubmissionUncertain


class AtlasVideoTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.client = AtlasH3Client(api_key="synthetic-token-for-unit-tests")

    def media(self, name):
        path = self.folder / name
        path.write_bytes(name.encode())
        return path

    def test_native_first_frame_and_five_second_minimum(self):
        frame = self.media("frame.png")
        with patch.object(self.client, "_atlas_json", return_value={"data": {"id": "task"}}) as send:
            with self.assertRaisesRegex(APIError, "5 to 15"):
                self.client.submit("Start", duration=4, first_frame=frame)
            send.assert_not_called()
            self.assertEqual(self.client.submit("Start", duration=5, first_frame=frame), "task")
        body = json.loads(send.call_args.args[2])
        self.assertEqual(body["model"], "minimax/h3-fast/image-to-video")
        self.assertEqual(body["resolution"], "480P")
        self.assertEqual(base64.b64decode(body["image"].split(",")[1]), frame.read_bytes())

    def test_mixed_refs_keep_opening_identity_proxy_order_and_types(self):
        opening, ref, proxy = [self.media(name) for name in ("frame.png", "actor.jpg", "white.mp4")]
        uploads = [
            {"data": {"download_url": "https://media.invalid/opening.png"}},
            {"data": {"url": "https://media.invalid/actor.jpg"}},
            {"url": "https://media.invalid/white.mp4"},
        ]
        with patch.object(self.client, "_atlas_json", side_effect=uploads + [{"data": {"id": "123"}}]) as send:
            self.assertEqual(self.client.submit("Track", [ref], proxy, 8, first_frame=opening), "123")
        for call in send.call_args_list[:3]:
            self.assertEqual(call.args[1], "/uploadMedia")
            self.assertIn(b'name="file"', call.args[2])
        final = send.call_args_list[-1]
        self.assertTrue(final.kwargs["creating"])
        self.assertEqual(final.args[1], "/generateVideo")
        body = json.loads(final.args[2])
        self.assertEqual(body["model"], "minimax/h3-fast/reference-to-video")
        self.assertEqual(body["ratio"], "16:9")
        self.assertEqual([row["type"] for row in body["refers"]], ["image", "image", "video"])
        self.assertEqual([row["url"].split("/")[-1] for row in body["refers"]], ["opening.png", "actor.jpg", "white.mp4"])

    def test_poll_success_and_missing_url(self):
        with patch.object(self.client, "_atlas_json", side_effect=[
            {"data": {"status": "processing"}}, {"data": {"status": "completed", "outputs": []}},
            {"data": {"status": "succeeded", "outputs": ["https://cdn.invalid/movie.mp4"]}},
        ]):
            self.assertEqual(self.client.status("task"), {"status": "running"})
            with self.assertRaises(APIError) as error:
                self.client.status("task")
            self.assertTrue(error.exception.retryable)
            self.assertEqual(self.client.status("task")["content"]["url"], "https://cdn.invalid/movie.mp4")

    def test_uncertain_create_distinct_from_rejection(self):
        with patch("movie.atlas_video.subprocess.run", return_value=subprocess.CompletedProcess([], 0, b'{}\n502')):
            with self.assertRaises(SubmissionUncertain):
                self.client.submit("Hello", duration=6)
        with patch("movie.atlas_video.subprocess.run", return_value=subprocess.CompletedProcess([], 0, b'{"msg":"balance"}\n402')):
            with self.assertRaises(APIError) as error:
                self.client.submit("Hello", duration=6)
        self.assertNotIsInstance(error.exception, SubmissionUncertain)
        self.assertEqual(error.exception.status_code, 402)
