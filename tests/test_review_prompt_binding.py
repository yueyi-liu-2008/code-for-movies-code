"""Exercise the actual native prompt assembly locally, without a provider."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from movie.agent import CodexAgent
from movie.rebuild_delta import _xyz, fit


class CapturedRequest(Exception):
    pass


def context(label):
    world = {"scenes": [{"id": "zone"}], "entities": [
        {"id": "item", "label": label, "kind": "prop", "size": [2, 4, 1], "position": [0, 1, 0],
         "yaw": 0, "color": "#2255ff", "parts": [], "scene_id": "zone"},
        {"id": "actor", "prompt_name": "Performer", "kind": "person", "size": [.5, 2, .3], "position": [0, 0, 0],
         "yaw": 0, "color": "#cc9933", "parts": [], "scene_id": "zone"},
        {"id": "unrelated", "label": "Hidden background name", "kind": "architecture", "size": [1,1,1],
         "position": [0,0,0], "yaw": 0, "color": "#ccc", "parts": [], "scene_id": "elsewhere"},
    ]}
    plan = {"duration": 1, "references": [], "opening_frame": {"reference_ids": []}, "shots": [
        {"start_frame": 0, "scene_id": "zone", "description": "Transfer the moving item.",
         "camera": [{"frame": 0, "position": [2,3,4], "target": [0,1,0], "fov": 50}],
         "tracks": [{"entity_id": id_, "keys": [{"frame": 0, "position": [0,1,0], "yaw": 0}]}
                    for id_ in ("actor", "item")]}]}
    return {"has_proxy": True, "plan": plan, "world": world,
            "references": [], "evidence": {"sampled_frames": [0,12,23], "fps": 24, "panels": ["panel.jpg"]}}


class PromptBindingTests(unittest.TestCase):
    def test_native_compact_and_dense_reviews_bind_current_input(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = Image.new("RGB", (24, 24), "white")
            image.save(root / "panel.jpg")
            for lane in ("output", "proxy"):
                (root / lane).mkdir()
                for f in (0,12,23):
                    image.save(root / lane / f"{f:04d}.png")
            agent = CodexAgent(binary="/unused")
            for label in ("Signal kite", "Folding stand"):
                ctx = context(label)
                for dense in (False, True):
                    if dense:
                        ctx["validation_error"] = "Previous response requires correction."
                    with patch.object(agent, "_request", side_effect=CapturedRequest) as send:
                        with self.assertRaises(CapturedRequest):
                            agent.review(ctx, [root / "panel.jpg"])
                    stage, prompt, schema, _, _ = send.call_args.args
                    self.assertEqual(stage, "review" if dense else "review-verdict")
                    self.assertIn("alignment", schema["required"])
                    self.assertIn(label, prompt)
                    self.assertNotIn("Folding stand" if label == "Signal kite" else "Signal kite", prompt)
                    self.assertIn('"spatial_checks":', prompt)
                    if dense:
                        self.assertIn("Previous response requires correction.", prompt)
                    else:
                        start = prompt.index('{"detected"')
                        data, _ = json.JSONDecoder().raw_decode(prompt[start:])
                        self.assertEqual(data["shots"][0][:3], [0,"zone",[0,1]])
                        self.assertEqual([s[1] for s in data["subjects"]], ["Performer", label])
                        self.assertNotIn("Hidden background name", prompt)

    def test_rebuild_measurements_match_host_geometry(self):
        ctx = context("Fixture")
        agent = Mock(detail="auto")
        agent._request.return_value = {"deep": 1, "points": [], "supports": [], "note": "Needs more evidence."}
        with patch("movie.rebuild_delta._sheet", return_value=Path("evidence.jpg")):
            fit(ctx["plan"], ctx["plan"], 24, None, None, ctx["world"], agent, Path("."))
        _, prompt, _, _, _ = agent._request.call_args.args
        data = json.loads(prompt[prompt.index('\n{') + 1:])
        self.assertEqual(data["entity_fields"], ["id","label","guide_color","height_fraction","model_width_m"])
        self.assertEqual(data["shots"][0]["slots"], [1,0])
        self.assertNotIn("Hidden background name", prompt)
        for i,e in enumerate(ctx["world"]["entities"][:2]):
            row = data["entities"][str(i)]
            expected_y = _xyz(e,ctx["plan"]["shots"][0],0)[1]
            self.assertAlmostEqual(1 + e["size"][1]*row[3], expected_y)
            self.assertEqual(row[4], e["size"][0])
