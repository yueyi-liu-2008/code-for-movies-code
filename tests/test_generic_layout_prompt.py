import json
import unittest
from unittest.mock import Mock

from movie.bootstrap_agent import reconstruct
from movie.pipeline import compile_prompt


class GenericPromptTest(unittest.TestCase):
    def test_unrelated_story_does_not_receive_other_stories_or_forms(self):
        class Captured(Exception):
            pass
        agent = Mock()
        agent._request.side_effect = Captured
        plan = {"prompt": "Slow orbit around a floating prism.", "shots": [
            {"start_frame": 0, "scene_id": "studio", "identity_ids": ["prism"],
             "camera": [{"position": [0, 0, 3], "target": [0, 0, 0]}]}]}
        context = {"plan": plan, "evidence": {}, "identities": [
            {"id": "prism", "kind": "prop", "prompt_name": "Quartz prism", "color": "#f04d32"},
            {"id": "car", "kind": "prop", "prompt_name": "Rally vehicle", "color": "#52b973"}]}
        with self.assertRaises(Captured):
            reconstruct(agent, context, [])
        text = agent._request.call_args.args[1]
        instructions, data = text.rsplit("\n", 1)
        self.assertEqual(set(json.loads(data)["available_forms"]), {"custom"})
        self.assertIn("Quartz prism", data)
        for token in ("rally", "music box", "workshop", "clockmaker"):
            self.assertNotIn(token, text.lower())
        self.assertNotIn("prism", instructions)

    def test_h3_screen_measurements_require_a_guide_and_fit_the_prompt(self):
        world = {"scenes": [], "entities": [{"id": "q", "kind": "prop", "label": "Quartz"}]}
        plan = {"prompt": "Orbit.", "duration": 6, "shots": [{"start_frame": 0, "description": "Follow.",
                                               "identity_ids": [], "tracks": [], "scene_id": "s"}]}
        layout = {"rows": [[72, "q", 48, 57, 35, 24]]}
        base = compile_prompt(plan, [], world, True)
        guided = compile_prompt(plan, [], world, True, screen_layout=layout)
        self.assertLess(guided.index("Screen checkpoints"), guided.index("Orbit."))
        self.assertIn("00:03.000 Quartz: center 48% across, 57% down; width 35%, height 24%; left/right margins 30.5%/34.5%", guided)
        self.assertNotIn("Screen checkpoints", compile_prompt(plan, [], world, False, screen_layout=layout))
        plan["prompt"] += "x" * (6999 - len(base))
        self.assertEqual(len(compile_prompt(plan, [], world, True, screen_layout=layout)), 6999)

    def test_guided_shot_sets_lens_and_keeps_duplicate_story_once(self):
        world = {"scenes": [], "entities": []}
        shot = {"description": "Cross the square.", "start_frame": 0, "identity_ids": [], "tracks": [],
                "camera": [{"fov": 45}, {"fov": 45}]}
        plan = {"prompt": shot["description"], "duration": 6, "shots": [shot]}
        prompt = compile_prompt(plan, [], world, True, opening_transition="cut")
        self.assertEqual(prompt.count(shot["description"]), 1)
        self.assertIn("45-degree vertical field of view", prompt)
        self.assertIn("guide camera starts at this photographed viewpoint", prompt)
        self.assertIn("one uninterrupted take", prompt)
        shot["camera"][1]["fov"] = 60
        self.assertNotIn("Hold the guide's", compile_prompt(plan, [], world, True))
        direct = compile_prompt(plan, [], world, False, opening_transition="opening")
        self.assertNotIn("<Video 1>", direct)
        self.assertIn("supplied first-frame image", direct)
