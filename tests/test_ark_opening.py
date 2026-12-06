import base64
import hashlib
import json
from pathlib import Path
import ssl
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import URLError

from PIL import Image

from movie.ark_opening import ArkOpeningImages, MODEL
from movie.ark_video import ArkVideoClient
from movie.h3 import APIError, _transport_detail
from movie.opening_images import OpeningImageError


def _make_png(path: Path, size=(2048, 1152), color=(40, 90, 140)):
    Image.new("RGB", size, color).save(path, format="PNG")


class ArkOpeningTests(unittest.TestCase):
    def test_text_to_image_writes_unmodified_png_and_ark_origin_receipt(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            output = root / "opening-frame.png"
            sample_png = root / "provider-source.png"
            _make_png(sample_png)
            raw_bytes = sample_png.read_bytes()

            gen = ArkOpeningImages(api_key="ark-test-key-0123456789")
            with patch("movie.ark_opening._request_seedream", return_value=(
                {"model": MODEL, "created": 1700000000, "usage": {"total_tokens": 9216}},
                "https://ark-acg-cn-beijing.tos-cn-beijing.volces.com/opening.png?sig=1",
                "req-t2i-1",
            )) as req_mock, patch("movie.h3.H3Client.download", side_effect=lambda _u, dest: Path(dest).write_bytes(raw_bytes)):
                result = gen.generate("A brass teapot on an oak table.", [], output)

            self.assertEqual(result, output)
            self.assertEqual(output.read_bytes(), raw_bytes)
            self.assertEqual(req_mock.call_args.kwargs["image_uris"], ())
            origin = json.loads(output.with_name(output.name + ".ark-origin.json").read_text())
            self.assertEqual(origin["mode"], "text_to_image")
            self.assertEqual(origin["model"], MODEL)
            self.assertEqual(origin["sha256"], hashlib.sha256(raw_bytes).hexdigest())
            self.assertEqual(origin["request_id"], "req-t2i-1")
            manifest = json.loads(output.with_suffix(".ark.json").read_text())
            self.assertEqual(manifest["state"], "ready")

    def test_seeded_cut_opening_sends_image_uris_and_works_with_ark_video_client(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            seed = root / "frame-0000.png"
            ref = root / "prop.jpg"
            _make_png(seed, size=(960, 540), color=(20, 40, 60))
            Image.new("RGB", (400, 400), (180, 120, 60)).save(ref, format="JPEG")
            output = root / "opening-frame.png"
            provider_png = root / "generated.png"
            _make_png(provider_png)
            raw_bytes = provider_png.read_bytes()

            gen = ArkOpeningImages(api_key="ark-test-key-0123456789")
            with patch("movie.ark_opening._request_seedream", return_value=(
                {"model": MODEL, "created": 1700000001, "usage": {"input_images": 2, "total_tokens": 9216}},
                "https://ark-acg-cn-beijing.tos-cn-beijing.volces.com/seeded.png?sig=2",
                "req-i2i-2",
            )) as req_mock, patch("movie.h3.H3Client.download", side_effect=lambda _u, dest: Path(dest).write_bytes(raw_bytes)):
                gen.generate("Compose from Image 1 with prop from Image 2.", [seed, ref], output)

            sent_uris = req_mock.call_args.kwargs["image_uris"]
            self.assertEqual(len(sent_uris), 2)
            self.assertTrue(sent_uris[0].startswith("data:image/png;base64,"))
            self.assertTrue(sent_uris[1].startswith("data:image/jpeg;base64,"))
            self.assertEqual(base64.b64decode(sent_uris[0].split(",", 1)[1]), seed.read_bytes())
            origin = json.loads(output.with_name(output.name + ".ark-origin.json").read_text())
            self.assertEqual(origin["mode"], "image_to_image")

            # Verify ArkVideoClient accepts the seeded opening via ark_original_https and rejects non-HTTPS video URLs
            proxy = root / "proxy.mp4"
            proxy.write_bytes(b"mp4-proxy")
            client = ArkVideoClient("ark-test-key-0123456789", video_resolver=lambda _p: "https://cdn.example.test/proxy.mp4")
            with patch.object(client, "_json", return_value={"id": "cgt-seeded"}) as post:
                self.assertEqual(client.submit("Move across the table.", [ref], proxy, 4, first_frame=output), "cgt-seeded")
            self.assertEqual(
                post.call_args.args[2]["content"][1],
                {"type": "image_url", "role": "reference_image", "image_url": {"url": origin["url"]}},
            )

            bad_client = ArkVideoClient("ark-test-key-0123456789", video_resolver=lambda _p: "asset://file-123")
            proxy2 = root / "sub" / "proxy.mp4"
            proxy2.parent.mkdir()
            proxy2.write_bytes(b"mp4-proxy-2")
            with self.assertRaisesRegex(APIError, "HTTPS"):
                bad_client.submit("Move.", [], proxy2, 4, first_frame=output)

    def test_resume_and_invalid_reference_validation(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            output = root / "opening-frame.png"
            bad_ref = root / "bad.txt"
            bad_ref.write_text("not an image")
            gen = ArkOpeningImages(api_key="ark-test-key-0123456789")
            with self.assertRaises(ValueError):
                gen.generate("Describe shot", [bad_ref], output)

            sample_png = root / "sample.png"
            _make_png(sample_png)
            raw_bytes = sample_png.read_bytes()
            with patch("movie.ark_opening._request_seedream", return_value=(
                {"model": MODEL},
                "https://ark-acg-cn-beijing.tos-cn-beijing.volces.com/resume.png",
                "req-r1",
            )) as req_mock, patch("movie.h3.H3Client.download", side_effect=OSError("network blip")):
                with self.assertRaises(OSError):
                    gen.generate("Resumable shot", [], output)
            self.assertFalse(output.exists())
            with patch("movie.h3.H3Client.download", side_effect=lambda _u, dest: Path(dest).write_bytes(raw_bytes)):
                resumed = gen.resume([], output)
            self.assertEqual(resumed, output)
            req_mock.assert_called_once()
            with self.assertRaisesRegex(OpeningImageError, "different references"):
                gen.resume([sample_png], output)

    def test_transport_detail_reports_ssl_error_name_not_enoexec(self):
        err = ssl.SSLEOFError(8, "EOF occurred in violation of protocol")
        self.assertEqual(_transport_detail(err), "SSLEOFError")
        self.assertEqual(_transport_detail(URLError(err)), "SSLEOFError")

    def test_finalize_retries_retryable_api_error_and_propagates_non_retryable(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            sample_png = root / "sample.png"
            _make_png(sample_png)
            raw_bytes = sample_png.read_bytes()
            gen = ArkOpeningImages(api_key="ark-test-key-0123456789")

            output = root / "opening-retry.png"
            attempts = []

            def flaky_download(_url, dest):
                attempts.append(len(attempts) + 1)
                if len(attempts) == 1:
                    Path(dest).write_bytes(b"partial-corrupt")
                    raise APIError("H3 download failed (SSLEOFError).", retryable=True)
                if len(attempts) == 2:
                    raise APIError("H3 download failed (SSLEOFError).", retryable=True)
                Path(dest).write_bytes(raw_bytes)
                return Path(dest)

            with patch("movie.ark_opening._request_seedream", return_value=(
                {"model": MODEL},
                "https://ark-acg-cn-beijing.tos-cn-beijing.volces.com/retry.png",
                "req-retry",
            )), patch("movie.h3.H3Client.download", side_effect=flaky_download), patch(
                "movie.ark_opening.time.sleep"
            ) as sleep_mock:
                result = gen.generate("Retryable download shot", [], output)

            self.assertEqual(result, output)
            self.assertEqual(len(attempts), 3)
            self.assertEqual(sleep_mock.call_count, 2)
            self.assertEqual(output.read_bytes(), raw_bytes)

            output_nr = root / "opening-nonretry.png"
            with patch("movie.ark_opening._request_seedream", return_value=(
                {"model": MODEL},
                "https://ark-acg-cn-beijing.tos-cn-beijing.volces.com/nonretry.png",
                "req-nr",
            )), patch(
                "movie.h3.H3Client.download",
                side_effect=APIError("Invalid HTTPS URL.", retryable=False),
            ) as dl_mock, patch("movie.ark_opening.time.sleep") as sleep_mock_nr:
                with self.assertRaises(APIError):
                    gen.generate("Non-retryable download shot", [], output_nr)
            dl_mock.assert_called_once()
            sleep_mock_nr.assert_not_called()
