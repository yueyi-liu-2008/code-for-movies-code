import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from movie.h3 import APIError
from movie.video_upload import resolve_video_url


class _FakeHTTPResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class VideoUploadTests(unittest.TestCase):
    def test_custom_upload_endpoint_returns_https_and_rejects_non_https(self):
        with TemporaryDirectory() as td:
            video = Path(td) / "proxy.mp4"
            video.write_bytes(b"mp4-bytes")

            with patch.dict(
                os.environ,
                {"CODE_MOVIES_VIDEO_UPLOAD_URL": "https://upload.example.test/media",
                 "CODE_MOVIES_VIDEO_UPLOAD_TOKEN": "tok-secret"},
                clear=False,
            ), patch("movie.video_upload.urlopen", return_value=_FakeHTTPResponse(
                json.dumps({"url": "https://cdn.example.test/proxy.mp4"}).encode("utf-8")
            )) as mock_open:
                self.assertEqual(resolve_video_url(video), "https://cdn.example.test/proxy.mp4")
                req = mock_open.call_args.args[0]
                self.assertEqual(req.headers.get("Authorization"), "Bearer tok-secret")

            with patch.dict(
                os.environ,
                {"CODE_MOVIES_VIDEO_UPLOAD_URL": "https://upload.example.test/media"},
                clear=False,
            ), patch("movie.video_upload.urlopen", return_value=_FakeHTTPResponse(
                json.dumps({"url": "asset://file-12345"}).encode("utf-8")
            )):
                with self.assertRaisesRegex(APIError, "HTTPS"):
                    resolve_video_url(video)

    def test_atlas_upload_fallback_and_missing_credentials(self):
        with TemporaryDirectory() as td:
            video = Path(td) / "proxy.mp4"
            video.write_bytes(b"mp4-bytes")

            with patch.dict(os.environ, {"CODE_MOVIES_VIDEO_UPLOAD_URL": "", "ATLAS_API_KEY": "apikey-test-1234567890"}, clear=False), \
                 patch("movie.video_upload.AtlasH3Client._upload", return_value={"url": "https://oss.example.test/v.mp4", "type": "video"}) as upload:
                self.assertEqual(resolve_video_url(video), "https://oss.example.test/v.mp4")
                upload.assert_called_once_with(video, "video/mp4", "video")

            with patch.dict(os.environ, {"CODE_MOVIES_VIDEO_UPLOAD_URL": "", "ATLAS_API_KEY": "apikey-test-1234567890"}, clear=False), \
                 patch("movie.video_upload.AtlasH3Client._upload", return_value={"url": "http://insecure.test/v.mp4", "type": "video"}):
                with self.assertRaisesRegex(APIError, "non-HTTPS"):
                    resolve_video_url(video)

            with patch.dict(os.environ, {"CODE_MOVIES_VIDEO_UPLOAD_URL": "", "ATLAS_API_KEY": "", "ATLASCLOUD_API_KEY": ""}, clear=False), \
                 patch("movie.video_upload.atlas_key", side_effect=FileNotFoundError("no key")):
                with self.assertRaisesRegex(APIError, "No HTTPS video uploader"):
                    resolve_video_url(video)
