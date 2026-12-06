import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from movie.build_agent import _build, _complete
from movie.pipeline import InvalidModelData, overlay


def landscape():
    floor = {
        "id": "stone",
        "parent_id": None,
        "shape": "box",
        "position": [0, 0, 0],
        "rotation": [0, 0, 0],
        "size": [5, 0.2, 4],
    }
    entity = {
        "id": "deck",
        "scene_id": "yard",
        "parts": [floor],
        "kind": "architecture",
        "position": [0, 0, 0],
        "size": [5, 0.2, 4],
        "yaw": 0,
    }
    return {
        "scenes": [{"id": "yard", "description": "Paved yard", "enclosure": None}],
        "entities": [entity],
        "connections": [],
    }


class BuildAgentTests(unittest.TestCase):
    def test_new_story_landmark_in_established_location_triggers_extension(self):
        world = landscape()
        required = {"id": "canopy", "description": "Shelter over the ticket booth", "scene_id": "yard"}
        segment = {"shots": [{"scene_id": "yard"}], "landmarks": [required]}
        self.assertFalse(_complete(segment, world))
        addition = {**world["entities"][0], "id": "canopy"}
        with patch(
            "movie.extend_agent.extend",
            return_value={"scenes": [], "entities": [addition], "connections": []},
        ) as extend:
            _, staging = _build(None, {"world": world, "segment": segment, "identities": []}, [])
        self.assertEqual(extend.call_args.args[1]["missing_landmarks"], [required])
        self.assertTrue(_complete(segment, staging))

    def test_known_complete_set_reused_even_after_camera_repair(self):
        world = landscape()
        context = {
            "world": world,
            "segment": {"shots": [{"scene_id": "yard"}]},
            "identities": [],
            "validation_error": "camera correction",
        }
        with patch("movie.extend_agent.extend") as extend:
            setup, staging = _build(None, context, [])
        extend.assert_not_called()
        self.assertIs(staging, world)
        self.assertEqual(setup["entities"], [])

    def test_reuse_successful_geometry_after_restart_or_failed_camera(self):
        setup = landscape()
        with tempfile.TemporaryDirectory() as folder:
            context = {
                "world": {"scenes": [], "entities": []},
                "identities": [],
                "segment": {"shots": [{"scene_id": "yard"}]},
                "_geometry_checkpoint": str(Path(folder) / "geometry.json"),
            }
            with patch("movie.extend_agent.extend", return_value=setup) as extend:
                _, staging = _build(None, context, [])
                _, resumed = _build(None, {**context, "validation_error": "camera repair"}, [])
                self.assertEqual(staging, resumed)
                extend.assert_called_once()
                changed = {
                    **context,
                    "segment": {"shots": [{"scene_id": "yard", "identity_ids": ["lantern"]}]},
                }
                with self.assertRaises(InvalidModelData):
                    _build(None, changed, [])
                self.assertEqual(extend.call_count, 2)
        self.assertEqual(context["world"]["scenes"], [])
        self.assertTrue(_complete(context["segment"], overlay(context["world"], setup)))
