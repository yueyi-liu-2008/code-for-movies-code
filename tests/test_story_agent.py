import copy
import json
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from movie.agent import CodexAgent, CodexError
from movie.pipeline import InvalidModelData
from movie.story_agent import assemble


def draft():
    front = {"t": 0, "p": 0, "who": [0, 1], "action": "Lin unlocks the door and says “等我”。"}
    back = {
        "t": 2.5,
        "p": 1,
        "who": [0, 1],
        "action": "From the courtyard, track Lin as she pockets the key.",
    }
    return {
        "title": "The key",
        "look": "Photorealistic, cool dusk.",
        "cast": [
            ["lin", "person", "Lin", "Short hair, red coat."],
            ["key", "prop", "Brass key", "Bent brass."],
        ],
        "places": [["hall", "Oak door opens onto courtyard."], ["court", "Brick court with an oak door."]],
        "clips": [
            {"d": 6, "entry": "opening", "new": [], "shots": [front, back]},
            {
                "d": 4,
                "entry": "continue",
                "shots": [{**back, "t": 0}],
                "new": [{"id": "hatch", "p": 1, "detail": "Low iron hatch below the sill."}],
            },
        ],
        "opening": "Lin stops at the lock with the bent brass key.",
        "first_views": ["front", "reverse"],
    }


class StoryTests(unittest.TestCase):
    def test_host_resolves_cut_durations_ids_opening_and_dialogue(self):
        plan = assemble(draft(), True)
        first, second = plan["segments"]
        self.assertEqual([s["start_frame"] for s in first["shots"]], [0, 60])
        self.assertEqual([s["scene_id"] for s in first["shots"]], ["hall", "court"])
        self.assertEqual(first["shots"][0]["identity_ids"], ["lin", "key"])
        self.assertEqual({i["kind"] for i in plan["identities"]}, {"person", "prop"})
        self.assertEqual(len({i["color"] for i in plan["identities"]}), 2)
        self.assertIn("等我", first["prompt"])
        self.assertIn("red coat", first["prepared_opening"]["description"])
        self.assertEqual([c[0]["frame"] for c in first["prepared_opening"]["cameras"]], [0, 60])
        self.assertEqual(second["landmarks"][0]["scene_id"], "court")
        self.assertNotIn("prepared_opening", second)

    def test_invalid_library_index_duration_and_discontinuous_entry(self):
        initial = draft()
        for section, key, value in [
            (initial["clips"][1]["shots"][0], "who", [2]),
            (initial["clips"][0]["shots"][1], "t", 6),
            (initial["clips"][1]["shots"][0], "p", 0),
        ]:
            saved = copy.copy(section[key])
            section[key] = value
            with self.assertRaises(InvalidModelData):
                assemble(initial, True)
            section[key] = saved

    def test_existing_seed_references_bypass_frame_zero_plan(self):
        value = draft()
        value.pop("first_views")
        value.pop("opening")
        agent = CodexAgent.__new__(CodexAgent)
        agent._request = Mock(return_value=value)
        plan = agent.plan("Use the supplied reference.")
        self.assertNotIn("prepared_opening", plan["segments"][0])
        self.assertNotIn("first_views", agent._request.call_args.args[2]["properties"])

    def test_atlas_story_durations_allow_short_shots_inside_longer_clips(self):
        value = draft()
        value["clips"][1]["d"] = 5
        agent = CodexAgent(min_clip_seconds=5)
        agent._request = Mock(return_value=value)
        plan = agent.plan_with_opening("Keep the cut at 2.5 seconds.")
        _, prompt, schema, _, _ = agent._request.call_args.args
        allowed = schema["properties"]["clips"]["items"]["properties"]["d"]["enum"]
        self.assertEqual(allowed, list(range(5, 16)))
        self.assertIn("5–15 whole seconds", prompt)
        self.assertEqual(plan["segments"][0]["shots"][1]["start_frame"], 60)

    def test_invalid_cast_receives_one_storyboard_repair(self):
        invalid = draft()
        invalid["cast"][0].pop()
        agent = CodexAgent.__new__(CodexAgent)
        agent._request = Mock(side_effect=[invalid, draft()])
        self.assertEqual(len(agent.plan_with_opening("Cross the hall.")["segments"]), 2)
        second = agent._request.call_args_list[1].args
        self.assertEqual(second[0], "story-plan")
        self.assertIn("4 nonempty entries", second[1])
        agent._request = Mock(side_effect=[invalid, invalid])
        with self.assertRaises(InvalidModelData):
            agent.plan_with_opening("Cross the hall.")
        self.assertEqual(agent._request.call_count, 2)

    def test_harness_planner_retries_invalid_completed_output_and_logs_usage(self):
        invalid = CompletedProcess([], 0, stdout=json.dumps({
            "conversationId": "conv-1",
            "response": {"conversationId": "conv-1", "status": "completed", "output": "{", "usage": {"total_tokens": 50}},
        }), stderr="")
        valid = CompletedProcess([], 0, stdout=json.dumps({
            "conversationId": "conv-2",
            "response": {"conversationId": "conv-2", "status": "completed", "output": json.dumps(draft()),
                         "usage": {"input_tokens": 100, "output_tokens": 23, "total_tokens": 123}},
        }), stderr="")
        with TemporaryDirectory() as directory, \
                patch.dict("os.environ", {"ANTIGRAVITY_LS_ADDRESS": "127.0.0.1:9999", "ANTIGRAVITY_CSRF_TOKEN": "tok"}), \
                patch("movie.agent._rpc_post", return_value={}), \
                patch("movie.agent.subprocess.run", side_effect=[invalid, valid]) as call:
            path = Path(directory) / "usage.jsonl"
            agent = CodexAgent(binary="/usr/local/bin/agentapi", metrics_path=path)
            plan = agent.plan_with_opening("Cross the hall.")
            self.assertEqual(len(plan["segments"]), 2)
            for request in call.call_args_list:
                argv = request.args[0]
                self.assertEqual(argv[:3], [agent.binary, "new-conversation", "--model=gemini-4-neon-low"])
                self.assertNotIn("--profile=geometry", argv)
                self.assertNotIn("--schema", argv)
            self.assertIn("failed JSON/schema validation", call.call_args.args[0][-1])
            rows = [json.loads(row) for row in path.read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(
                (rows[-1]["harness"], rows[-1]["model"], rows[-1]["reasoning_effort"], rows[-1]["usage"]["total_tokens"]),
                ("antigravity-agentapi", "gemini-4-neon-low", "low", 123),
            )

    def test_harness_planner_does_not_retry_provider_error(self):
        with patch.dict("os.environ", {"ANTIGRAVITY_LS_ADDRESS": "127.0.0.1:9999", "ANTIGRAVITY_CSRF_TOKEN": "tok"}), \
                patch("movie.agent.subprocess.run", return_value=CompletedProcess([], 1, "", "Harness HTTP 401")) as call:
            with self.assertRaisesRegex(CodexError, "Harness HTTP 401"):
                CodexAgent(binary="/usr/local/bin/agentapi").plan("Cross the hall.")
            call.assert_called_once()
