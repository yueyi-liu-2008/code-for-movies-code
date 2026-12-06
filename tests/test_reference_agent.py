import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from PIL import Image

from movie.reference_agent import candidates, retrieve


class ReferenceRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.folder = self.root / "segment-02" / "retrieval"
        self.shot = {"scene_id": "indoor", "identity_ids": ["visitor", "case"], "description": "Reverse view at the door."}
        self.segment = {"shots": [self.shot], "prompt": "Visitor carries the case from the doorway."}
        self.world = {"connections": [{"kind": "passage", "from_scene": "indoor", "to_scene": "outside"}]}
        self.refs = []
        for i, (kind, target) in enumerate([
                ("scene", "indoor"), ("scene", "indoor"), ("identity", "case"), ("identity", "visitor"),
                ("scene", "outside"), ("scene", "remote"), ("identity", "not_present")]):
            ref = {"id": f"r{i}", "file": f"r{i}.jpg", "kind": kind, "target_id": target,
                   "view": ["wide front", "reverse doorway"][i % 2], "reason": "prior film view"}
            Image.new("RGB", (128, 72), "#817768").save(self.root / ref["file"])
            self.refs.append(ref)

    def test_named_identities_props_adjacent_regions_and_legacy_seed(self):
        pool = candidates(self.refs, self.segment, self.world, [], "cut")
        self.assertEqual({r["target_id"] for r in pool}, {"indoor", "outside", "case", "visitor"})
        self.assertEqual(sum(r["target_id"] == "indoor" for r in pool), 2)
        legacy = {"shots": [{"scene_id": "unknown", "description": "A stranger appears."}]}
        seeded = [{**self.refs[1], "id": "seed-01"}]
        self.assertEqual(candidates(seeded, legacy, {}, [], "opening"), seeded)

    def test_empty_selection_and_resume_use_only_prior_pool(self):
        agent = Mock()
        agent._request.return_value = {"picks": [{"tile": 1, "use": "both", "why": "matches indoor reverse view"}]}
        initial = retrieve(agent, self.root, self.refs, self.segment, self.world, [], self.folder, transition="cut")
        self.assertEqual(initial["opening"], initial["video"])
        self.assertEqual(len(initial["selected"]), 1)
        self.assertNotIn("remote", agent._request.call_args.args[1])
        args = (agent, self.root, self.refs, self.segment, self.world, [], self.folder)
        self.assertEqual(retrieve(*args, transition="cut"), initial)
        agent._request.assert_called_once()
        agent._request.return_value = {"picks": []}
        repaired = retrieve(*args, transition="cut", repair={"issues": [{"description": "Wrong coat."}]})
        self.assertEqual(repaired, {"selected": [], "video": [], "opening": []})
        self.assertEqual(agent._request.call_count, 2)
        self.assertIn("Wrong coat.", agent._request.call_args.args[1])

    def test_empty_seed_and_invalid_role(self):
        agent = Mock()
        result = retrieve(agent, self.root, [], self.segment, self.world, [], self.folder, transition="opening")
        self.assertEqual(result["selected"], [])
        agent._request.assert_not_called()
        agent._request.return_value = {"picks": [{"tile": 1, "use": "video", "why": "matches actor"}]}
        with self.assertRaises(ValueError):
            retrieve(agent, self.root, self.refs, self.segment, self.world, [], self.folder, transition="opening")
        self.assertEqual(json.loads((self.folder / "retrieval.json").read_text())["answer"], {"picks": []})

    def test_only_unambiguous_confirmed_crops_skip_ranking(self):
        agent = Mock()
        refs = [{**r, "source": "accepted.mp4", "frame": 37} for r in self.refs[2:4]]
        args = (agent, self.root, refs, self.segment, self.world, [], self.folder)
        result = retrieve(*args, transition="cut")
        self.assertEqual({r["target_id"] for r in result["selected"]}, {"visitor", "case"})
        self.assertEqual(result["opening"], result["video"])
        agent._request.assert_not_called()
        agent._request.return_value = {"picks": []}
        refs[0].pop("frame")
        retrieve(*args, transition="cut")
        agent._request.assert_called_once()
