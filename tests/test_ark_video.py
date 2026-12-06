import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from movie.ark_video import ArkVideoClient, BASE_URL, MODEL, TASKS
from movie.h3 import APIError, SubmissionUncertain


class ArkVideoTests(unittest.TestCase):
    def test_multimodal_task_and_bound_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            opening, ref, video = root / "open.png", root / "id.jpg", root / "proxy.mp4"
            Image.new("RGB", (960, 540)).save(opening)
            Image.new("RGB", (256, 587)).save(ref)
            video.write_bytes(b"verified guide")
            uploader = Mock(return_value="https://ark-example.test/scoped.mp4?temporary=1")
            client = ArkVideoClient("dedicated", video_resolver=uploader)
            with patch.object(client, "_json", return_value={"id": "cgt-test"}) as post:
                for trial in range(2):
                    self.assertEqual(client.submit("Perform the handoff.", [ref], video, 6, first_frame=opening), "cgt-test")
                uploader.assert_called_once_with(video)
            operation, endpoint, payload = post.call_args.args
            self.assertEqual(client.base_url+endpoint, BASE_URL+TASKS)
            self.assertEqual((payload["model"], payload["duration"],payload["ratio"],payload["resolution"]),
                             (MODEL,6,"16:9","480p"))
            self.assertEqual(payload['omni_reference_task_type'], 'reference')
            _, still, identity, guide = payload["content"]
            self.assertEqual([e["role"] for e in (still, identity, guide)],
                             ["reference_image", "reference_image", "reference_video"])
            self.assertEqual(base64.b64decode(still["image_url"]["url"].split(",")[1]), opening.read_bytes())
            scaled = base64.b64decode(identity["image_url"]["url"].split(",")[1])
            with Image.open(BytesIO(scaled)) as sent:
                self.assertEqual(sent.size, (300,688))
            self.assertEqual((root/"ark-inputs/reference-02.png").read_bytes(), scaled)
            self.assertEqual(guide["video_url"]["url"], uploader.return_value)
            binding = json.loads((root/"ark-video-reference.json").read_text())
            self.assertEqual(binding["sha256"], hashlib.sha256(video.read_bytes()).hexdigest())
            video.write_bytes(b"changed guide")
            with self.assertRaisesRegex(APIError,"different local video"):
                client.submit("shot", [],video,6)

    def test_original_seedream_url_is_used_verbatim_and_receipt_is_bound_to_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            picture, video = root / "opening.png", root / "proxy.mp4"
            Image.new("RGB", (400, 300)).save(picture)
            video.write_bytes(b"exact guide")
            source = {"model": "doubao-seedream-5-0-pro-260421", "mode": "text_to_image",
                      "source_file": picture.name, "request_id": "ark-request", "sha256": hashlib.sha256(
                          picture.read_bytes()).hexdigest(), "url": "https://test.volces.com/image?signature=unique"}
            binding = root / "opening.png.ark-origin.json"
            binding.write_text(json.dumps(source))
            client = ArkVideoClient("dedicated", video_resolver=lambda p: "https://test.example/guide")
            with patch.object(client, "_json", return_value={"id": "cgt-test"}) as post:
                client.submit("Use the opening composition", [], video, first_frame=picture)
                self.assertEqual(post.call_args.args[2]["content"][1], {
                    "type": "image_url", "role": "reference_image", "image_url": {"url": source["url"]}})
                receipt = json.loads((root / "ark-inputs.json").read_text())["images"][0]
                self.assertEqual(receipt["transport"], "ark_original_https")
                self.assertEqual(receipt["origin_model"], source["model"])
                self.assertEqual(receipt["origin_request_id"], "ark-request")
                self.assertFalse(receipt["normalized"])
                self.assertNotIn("signature", json.dumps(receipt))
                Image.new("RGB", (400, 300), "blue").save(picture)
                with self.assertRaisesRegex(APIError, "unmodified"):
                    client.submit("Use the opening composition", [], video, first_frame=picture)
                self.assertEqual(post.call_count, 1)

    def test_query_states_and_uncertain_creation(self):
        client = ArkVideoClient("dedicated")
        with patch.object(client, "_json", return_value={"status":"succeeded","content":{"video_url":"https://cdn.example/v"}}) as query:
            self.assertEqual(client.status("cgt-11"),{"status":"succeeded","content":{"url":"https://cdn.example/v"}})
            self.assertEqual(query.call_args.args[1], TASKS+"/cgt-11")
        with patch.object(client, "_json", return_value={"status":"expired"}):
            self.assertEqual(client.status("cgt-11")["status"], "failed")
        with patch.object(client, "_json", return_value={}):
            with self.assertRaises(SubmissionUncertain):
                client.submit("Text-only.")
