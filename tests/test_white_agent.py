import copy
import json
import unittest
from unittest.mock import Mock

from movie.agent import CodexAgent, PART_COLUMNS, _compact_world, _schema
from movie.pipeline import EMPTY_WORLD, normalize_prep, with_model_validation


class WhiteAgentTests(unittest.TestCase):
    def test_parts_round_trip_without_rounding_or_losing_extensions(self):
        part = dict(zip(PART_COLUMNS, ["door", None, "box", [1.0021, 2, 3], [0, 0, 0], [2, 2, 0.12]]))
        original = {
            "entities": [
                {"id": "wall", "parts": [part]},
                {"id": "legacy", "parts": [{**part, "joint": "hinge"}]},
            ]
        }
        compact = _compact_world(original)
        rows = compact["entities"][0]["part_rows"]
        self.assertEqual([dict(zip(PART_COLUMNS, row)) for row in rows], [part])
        self.assertEqual(compact["entities"][1], original["entities"][1])
        self.assertIn("parts", original["entities"][0])

    def test_unseeded_opening_is_planned_once_and_validated(self):
        agent = CodexAgent.__new__(CodexAgent)
        agent._request = Mock(return_value={
            "title":"Shop","look":"Warm","cast":[],"places":[["shop","A shop."]],
            "clips":[{"d":4,"entry":"opening","new":[],"shots":[{"t":0,"p":0,"who":[],"action":"Enter."}]}],
            "opening":"Wide view of the shop.","first_views":["front"]})
        story = agent.plan_with_opening("Visit a shop.")
        segment = story["segments"][0]
        context = {"initial": True, "segment": segment}
        result = agent.prepare(context)
        validate = lambda plan: normalize_prep(plan, segment, EMPTY_WORLD, [], True)
        self.assertEqual(validate(result)["entities"], [])
        agent._request.assert_called_once()

        # A bad bundled camera receives the same bounded semantic repair as older plans.
        bad = copy.deepcopy(context)
        bad["segment"]["prepared_opening"]["cameras"][0][0]["frame"] = 3
        agent._ask = Mock(return_value=result)
        with_model_validation(agent.prepare, validate, bad, [])
        self.assertIn("validation_error", agent._ask.call_args.args[1])
        agent._ask.reset_mock()
        agent.prepare({**context, "reference_candidates": [{"id": "seed"}]})
        agent._ask.assert_called_once()

    def test_story_schema_only_contains_needed_definitions(self):
        self.assertNotIn("$defs", _schema("plan"))
        schema = _schema("plan", with_opening=True)
        self.assertEqual(set(schema["$defs"]), {"vector", "camera_key"})
        self.assertNotIn("enclosure", json.dumps(schema))
