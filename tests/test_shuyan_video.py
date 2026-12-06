import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from movie.h3 import APIError, SubmissionUncertain
from movie.shuyan_video import ShuyanH3Client, shuyan_key


class ShuyanVideoTests(unittest.TestCase):
    def setUp(self):
        self.key = "sk-synthetic-test-key"
        self.client = ShuyanH3Client(api_key=self.key)

    def test_second_segment_uses_four_reference_images_and_one_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            images = [folder / f"{n}.jpg" for n in range(4)]
            guide = folder / "actual-proxy.mp4"
            for path in [*images, guide]:
                path.write_bytes(path.name.encode())
            with patch.object(self.client._api_opener, "open", return_value=io.BytesIO(b'{"task_id":"id1"}')) as opener:
                task = self.client.submit("frame and movement", images[1:], guide, 6, first_frame=images[0])
            request = opener.call_args.args[0]
            self.assertEqual(task, "id1")
            self.assertEqual(request.full_url, "https://platform.shuyanai.com/hailuo/v2/video_generation")
            body = json.loads(request.data)
            self.assertEqual((body["resolution"], body["model"], body["ratio"]),("768P","MiniMax-H3","16:9"))
            self.assertNotIn("generate_audio", body)
            self.assertEqual([item["role"] for item in body["content"][1:]],
                             ["reference_image"]*4 + ["reference_video"])
            self.assertTrue(body["content"][-1]["video_url"]["url"].startswith("data:video/mp4;base64,"))
            self.assertNotIn(self.key, str(body))

    def test_query_unwraps_task_and_id_only_is_retryable(self):
        response = b'{"task":{"id":"a","status":"succeeded","content":{"url":"https://sample.test/film"}}}'
        with patch.object(self.client._api_opener, "open", return_value=io.BytesIO(response)) as opener:
            self.assertEqual(self.client.status("a")["content"]["url"], "https://sample.test/film")
        self.assertEqual(opener.call_args.args[0].full_url, "https://platform.shuyanai.com/hailuo/v2/query/video_generation/a")
        with patch.object(self.client._api_opener, "open", return_value=io.BytesIO(b'{"task":{"id":"a"}}')):
            with self.assertRaises(APIError) as ctx:
                self.client.status("a")
            self.assertTrue(ctx.exception.retryable)

    def test_rejected_and_unknown_creation_are_distinct_and_redacted(self):
        for code, expected in [(402, APIError), (502, SubmissionUncertain)]:
            error = {"error": {"message": "insufficient balance for "+self.key, "http_code":str(code)}}
            failure = HTTPError("https://test.example", code, "error", {}, io.BytesIO(json.dumps(error).encode()))
            with patch.object(self.client._api_opener, "open", side_effect=failure):
                with self.assertRaises(APIError) as ctx:
                    self.client.submit("frame")
                self.assertIs(type(ctx.exception), expected)
                self.assertNotIn(self.key, str(ctx.exception))
                self.assertIn("insufficient balance", str(ctx.exception))

    def test_distributor_refusal_does_not_leave_an_uncertain_creation(self):
        response = {"error": {"message": "分组 x 下模型 MiniMax-H3 无可用渠道（distributor）"}}
        error = HTTPError("https://test.example", 503, "unavailable", {}, io.BytesIO(json.dumps(response).encode()))
        with patch.object(self.client._api_opener, "open", side_effect=error):
            with self.assertRaises(APIError) as ctx:
                self.client.submit("frame")
        self.assertIs(type(ctx.exception), APIError)
        self.assertEqual(ctx.exception.status_code, 503)

    def test_private_credentials(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"SHUYAN_API_KEY":""}):
            home = Path(tmp)
            file = home/".config/code-for-movies/shuyan-h3.key"
            file.parent.mkdir(parents=True)
            file.write_text(self.key)
            with patch("movie.shuyan_video.Path.home", return_value=home):
                file.chmod(0o644)
                with self.assertRaises(APIError):
                    shuyan_key()
                file.chmod(0o600)
                self.assertEqual(shuyan_key(),self.key)
