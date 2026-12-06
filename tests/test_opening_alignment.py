import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from movie.agent import CodexUnavailable, STAGE_TIMEOUTS
from movie.opening_alignment import CHECKS, _soft_composition_match, grade, require


class OpeningAlignmentTests(unittest.TestCase):
    def answer(self):
        return {"anchors": [{"id": "actor", "guide_box": [14, 12, 42, 86], "image_box": [14, 12, 42, 86]}],
                "checks": dict.fromkeys(CHECKS, "match"), "evidence": "Screen left front facing.", "fix": ""}

    def test_size_or_shift_rejected_even_when_visual_agent_marks_every_category_matched(self):
        for box, issue in (([25, 12, 53, 86], "center x"), ([18, 12, 46, 86], "center x"),
                           ([5, 10, 51, 86], "width"), ([12, 12, 44, 86], "width"), ([], "missing")):
            with self.subTest(box=box):
                observation = self.answer()
                observation["anchors"][0]["image_box"] = box
                reasons = grade(observation, [{"id": "actor"}])
                self.assertTrue(any(issue in problem for problem in reasons), reasons)

    def test_wrong_category_camera_occlusion_crop_or_landmarks_block_a_perfect_box(self):
        for check in CHECKS:
            with self.subTest(check=check):
                observation = self.answer()
                observation["checks"][check] = "different"
                self.assertTrue(grade(observation, [{"id": "actor"}]))
        self.assertFalse(grade(self.answer(), [{"id": "actor"}]))
        self.assertTrue(grade(self.answer(), [{"id": "second_actor"}]))

    def test_stage_timeouts_include_opening_visual_stages(self):
        for stage in (
            "opening-composition",
            "opening-landmarks",
            "opening-photo-layers",
            "opening-photo-integrity",
        ):
            with self.subTest(stage=stage):
                self.assertGreaterEqual(STAGE_TIMEOUTS.get(stage, 0), 900)

    def test_require_propagates_agent_error_from_landmarks_and_layers(self):
        class _FakeAgent:
            def _request(self, *_args, **_kwargs):
                raise AssertionError("not expected directly")

            def compare_opening(self, *_args, **_kwargs):
                return {
                    "anchors": [{"id": "actor", "guide_box": [10, 10, 40, 80], "image_box": [10, 10, 40, 80]}],
                    "checks": {
                        "subjects": "match",
                        "viewpoint": "match",
                        "crop": "match",
                        "occlusion": "match",
                        "scene_layout": "match",
                    },
                    "evidence": "test",
                    "fix": "adjust viewpoint",
                }

        def _make_textured(path, bg):
            img = Image.new("RGB", (64, 36), bg)
            draw = ImageDraw.Draw(img)
            draw.rectangle([10, 6, 36, 30], fill=(230, 230, 230))
            draw.rectangle([40, 12, 56, 32], fill=(180, 180, 180))
            img.save(path)

        with TemporaryDirectory() as td:
            root = Path(td)
            guide = root / "guide.png"
            candidate = root / "candidate.png"
            _make_textured(guide, (30, 50, 70))
            _make_textured(candidate, (40, 60, 80))

            def _make_repair(dest, _report):
                _make_textured(dest, (40, 60, 80))

            failing_first = {
                "anchors": [{"id": "actor", "guide_box": [10, 10, 40, 80], "image_box": [10, 10, 40, 80]}],
                "checks": {
                    "subjects": "match",
                    "viewpoint": "different",
                    "crop": "match",
                    "occlusion": "match",
                    "scene_layout": "match",
                },
                "evidence": "viewpoint off",
                "fix": "fix viewpoint",
            }
            failing_second = {
                "anchors": [{"id": "actor", "guide_box": [10, 10, 40, 80], "image_box": [10, 10, 40, 80]}],
                "checks": {
                    "subjects": "match",
                    "viewpoint": "match",
                    "crop": "different",
                    "occlusion": "match",
                    "scene_layout": "match",
                },
                "evidence": "crop off",
                "fix": "fix crop",
            }

            agent = _FakeAgent()
            with patch.object(agent, "compare_opening", side_effect=[failing_first, failing_second]):
                with patch("movie.opening_landmarks.locate", side_effect=CodexUnavailable("Harness opening-landmarks exceeded 900s")):
                    with self.assertRaises(CodexUnavailable):
                        require(agent, guide, candidate, [{"id": "actor"}], _make_repair)

        with TemporaryDirectory() as td2:
            root2 = Path(td2)
            guide2 = root2 / "guide.png"
            candidate2 = root2 / "candidate.png"
            _make_textured(guide2, (30, 50, 70))
            _make_textured(candidate2, (40, 60, 80))

            def _make_repair2(dest, _report):
                _make_textured(dest, (40, 60, 80))

            failing_second_layout = {
                "anchors": [{"id": "actor", "guide_box": [10, 10, 40, 80], "image_box": [10, 10, 40, 80]}],
                "checks": {
                    "subjects": "match",
                    "viewpoint": "match",
                    "crop": "match",
                    "occlusion": "match",
                    "scene_layout": "different",
                },
                "evidence": "layout off",
                "fix": "fix layout",
            }
            agent2 = _FakeAgent()
            with patch.object(agent2, "compare_opening", side_effect=[failing_first, failing_second_layout]):
                with patch("movie.opening_layers.compose", side_effect=CodexUnavailable("Harness opening-photo-layers exceeded 900s")):
                    with self.assertRaises(CodexUnavailable):
                        require(agent2, guide2, candidate2, [{"id": "actor"}], _make_repair2)

    def test_grade_scaled_center_and_prop_size_and_narrow_person_tolerances(self):
        # Wide landmark (width=84.8%): 4.05pp center-x shift passes scaled tolerance (0.06 * 84.8 = 5.09pp)
        landmark_obs = {
            "anchors": [{"id": "landmark", "guide_box": [15.2, 0.0, 100.0, 100.0], "image_box": [11.15, 0.0, 95.95, 100.0]}],
            "checks": dict.fromkeys(CHECKS, "match"),
            "evidence": "Wide landmark aligned.",
            "fix": "",
        }
        self.assertEqual(grade(landmark_obs, [{"id": "landmark", "kind": "architecture"}]), [])

        # Prop width 33.4% -> 37.0% (3.6pp <= 0.12 * 33.4 = 4.008pp) passes
        prop_obs = {
            "anchors": [{"id": "tool", "guide_box": [33.3, 40.0, 66.7, 70.0], "image_box": [31.5, 40.0, 68.5, 70.0]}],
            "checks": dict.fromkeys(CHECKS, "match"),
            "evidence": "Prop aligned.",
            "fix": "",
        }
        self.assertEqual(grade(prop_obs, [{"id": "tool", "kind": "prop"}]), [])

        # Narrow profile person (width 11.7% -> 20.0%) passes when viewpoint=match and center aligned
        person_obs = {
            "anchors": [{"id": "walker", "guide_box": [24.15, 10.0, 35.85, 90.0], "image_box": [20.5, 10.0, 40.5, 90.0]}],
            "checks": dict.fromkeys(CHECKS, "match"),
            "evidence": "Garment bulk matches pose.",
            "fix": "",
        }
        self.assertEqual(grade(person_obs, [{"id": "walker", "kind": "person"}]), [])
        person_obs_bad_view = {**person_obs, "checks": {**person_obs["checks"], "viewpoint": "different"}}
        self.assertTrue(grade(person_obs_bad_view, [{"id": "walker", "kind": "person"}]))

    def test_soft_composition_match_and_clean_reseed_fallback(self):
        def _make_textured(path, bg, rect=(10, 6, 36, 30)):
            img = Image.new("RGB", (64, 36), bg)
            draw = ImageDraw.Draw(img)
            draw.rectangle(list(rect), fill=(230, 230, 230))
            draw.rectangle([40, 12, 56, 32], fill=(180, 180, 180))
            img.save(path)

        soft_result = {
            "deterministic": {"aspect_ratio_diff": 0.0, "candidate_luma_span": 180, "edge_cosine": 0.92, "edge_corr": 0.65},
            "observation": {
                "anchors": [{"id": "actor", "guide_box": [20, 10, 32, 90], "image_box": [16.5, 10, 35.5, 90]}],
                "checks": dict.fromkeys(CHECKS, "match"),
                "evidence": "Aligned.",
                "fix": "",
            },
        }
        self.assertTrue(_soft_composition_match(soft_result, [{"id": "actor", "kind": "person"}]))
        bad_edge = {**soft_result, "deterministic": {**soft_result["deterministic"], "edge_corr": 0.2}}
        self.assertFalse(_soft_composition_match(bad_edge, [{"id": "actor", "kind": "person"}]))

        with TemporaryDirectory() as td:
            root = Path(td)
            guide = root / "guide.png"
            cand = root / "cand.png"
            _make_textured(guide, (30, 50, 70))
            _make_textured(cand, (40, 60, 80))

            bad_ans = {
                "anchors": [{"id": "actor", "guide_box": [20, 10, 40, 90], "image_box": [55, 10, 85, 90]}],
                "checks": {**dict.fromkeys(CHECKS, "match"), "subjects": "different", "scene_layout": "different"},
                "evidence": "Shifted.",
                "fix": "Move left.",
            }
            good_ans = {
                "anchors": [{"id": "actor", "guide_box": [20, 10, 40, 90], "image_box": [20, 10, 40, 90]}],
                "checks": dict.fromkeys(CHECKS, "match"),
                "evidence": "Exact.",
                "fix": "",
            }
            agent = Mock()
            agent._request = Mock()
            agent.compare_opening.side_effect = [bad_ans, bad_ans, good_ans]
            reseed_calls = []

            def _repair(dest, _rep):
                _make_textured(dest, (45, 65, 85))

            def _reseed(dest, _rep):
                reseed_calls.append(dest)
                _make_textured(dest, (35, 55, 75))

            out_img, out_rep = require(agent, guide, cand, [{"id": "actor", "kind": "person"}], _repair, reseed=_reseed)
            self.assertEqual(len(reseed_calls), 1)
            self.assertEqual(out_img, reseed_calls[0])
            self.assertTrue(out_rep.is_file())

    def test_soft_composition_match_tight_fallback_and_small_anchor_swatches(self):
        from movie.opening_alignment import _swatches

        tight_result = {
            "deterministic": {"aspect_ratio_diff": 0.0, "candidate_luma_span": 171, "edge_cosine": 0.9098, "edge_corr": 0.583},
            "observation": {
                "anchors": [
                    {"id": "left_actor", "guide_box": [8.7, 23.5, 25.0, 100.0], "image_box": [8.3, 22.2, 25.4, 100.0]},
                    {"id": "right_actor", "guide_box": [72.4, 23.0, 94.7, 100.0], "image_box": [73.5, 20.2, 95.0, 100.0]},
                ],
                "checks": {
                    "subjects": "match",
                    "viewpoint": "different",
                    "crop": "match",
                    "occlusion": "match",
                    "scene_layout": "different",
                },
                "evidence": "Tight framing.",
                "fix": "",
            },
        }
        anchors = [{"id": "left_actor", "kind": "person"}, {"id": "right_actor", "kind": "person"}]
        self.assertTrue(_soft_composition_match(tight_result, anchors))

        bad_corr = {
            **tight_result,
            "deterministic": {**tight_result["deterministic"], "edge_corr": 0.48},
        }
        self.assertFalse(_soft_composition_match(bad_corr, anchors))
        bad_crop = {
            **tight_result,
            "observation": {
                **tight_result["observation"],
                "checks": {**tight_result["observation"]["checks"], "crop": "different"},
            },
        }
        self.assertFalse(_soft_composition_match(bad_crop, anchors))

        with TemporaryDirectory() as td:
            root = Path(td)
            cand = root / "cand.png"
            img = Image.new("RGB", (1000, 1000), (40, 40, 40))
            draw = ImageDraw.Draw(img)
            # Small 2.2% x 2.3% plaque surrounded by distinct dark border inside >=12% context window
            draw.rectangle([489, 570, 511, 593], fill=(20, 60, 180))
            draw.rectangle([450, 530, 550, 630], outline=(240, 220, 40), width=4)
            img.save(cand)
            out_sheet = root / "swatches.jpg"
            _swatches(cand, [{"id": "plaque", "image_box": [48.9, 57.0, 51.1, 59.3]}], out_sheet)
            with Image.open(out_sheet) as sheet:
                tile0 = sheet.crop((3, 3, 197, 147))
                extrema = tile0.convert("L").getextrema()
                # Yellow border outside the 2.2% plaque is included only when context window >= 12%
                self.assertGreater(extrema[1] - extrema[0], 100)

    def test_minor_sliver_exemption_and_forced_best_of_attempts_fallback(self):
        # Tiny pocket tool (<5% w) and border sliver (<6% touching right edge) do not block aligned major subjects
        obs = {
            "anchors": [
                {"id": "zhou_ning", "guide_box": [42.5, 0.0, 80.2, 54.0], "image_box": [40.8, 0.0, 84.3, 63.6]},
                {"id": "old_leather_shoe", "guide_box": [42.0, 35.4, 56.0, 72.1], "image_box": [41.1, 43.5, 57.0, 73.5]},
                {"id": "brass_awl", "guide_box": [66.4, 0.0, 67.1, 5.5], "image_box": [64.4, 7.6, 70.2, 24.0]},
                {"id": "umbrella_customer", "guide_box": [96.1, 17.0, 100.0, 62.5], "image_box": []},
            ],
            "checks": {
                "subjects": "different",
                "viewpoint": "match",
                "crop": "different",
                "occlusion": "match",
                "scene_layout": "match",
            },
            "evidence": "Main subjects match; border sliver missing.",
            "fix": "None needed.",
        }
        anchors = [
            {"id": "zhou_ning", "kind": "person"},
            {"id": "old_leather_shoe", "kind": "prop"},
            {"id": "brass_awl", "kind": "prop"},
            {"id": "umbrella_customer", "kind": "person"},
        ]
        # Note zhou_ning height shifted 9.6pp -> exceeds 12% of 54 (6.48pp) -> still triggers major height issue,
        # but check exact minor exemption when major subjects match within tolerance:
        obs_major_ok = {
            **obs,
            "anchors": [
                {"id": "zhou_ning", "guide_box": [42.5, 0.0, 80.2, 58.0], "image_box": [41.0, 0.0, 82.0, 62.0]},
                {"id": "old_leather_shoe", "guide_box": [42.0, 35.4, 56.0, 72.1], "image_box": [41.5, 36.0, 56.5, 72.5]},
                obs["anchors"][2],
                obs["anchors"][3],
            ],
        }
        self.assertEqual(grade(obs_major_ok, anchors), [])

        with TemporaryDirectory() as td:
            root = Path(td)
            guide = root / "guide.png"
            cand = root / "cand.png"
            for p, rect in ((guide, [10, 6, 36, 30]), (cand, [22, 10, 48, 34])):
                img = Image.new("RGB", (64, 36), (30, 50, 70))
                ImageDraw.Draw(img).rectangle(rect, fill=(230, 230, 230))
                img.save(p)

            weak_ans = {
                "anchors": [{"id": "actor", "guide_box": [20, 10, 45, 90], "image_box": [45, 10, 70, 90]}],
                "checks": dict.fromkeys(CHECKS, "different"),
                "evidence": "Poor match.",
                "fix": "Move left.",
            }
            better_ans = {
                "anchors": [{"id": "actor", "guide_box": [20, 10, 45, 90], "image_box": [28, 12, 53, 90]}],
                "checks": {**dict.fromkeys(CHECKS, "match"), "scene_layout": "different", "viewpoint": "different"},
                "evidence": "Best of 3.",
                "fix": "Minor.",
            }
            agent = Mock(spec=["compare_opening"])
            agent.compare_opening.side_effect = [weak_ans, better_ans, weak_ans]

            def _make_img(dest, _rep, rect):
                img = Image.new("RGB", (64, 36), (30, 50, 70))
                ImageDraw.Draw(img).rectangle(rect, fill=(230, 230, 230))
                img.save(dest)

            out_img, out_rep = require(
                agent,
                guide,
                cand,
                [{"id": "actor", "kind": "person"}],
                lambda d, r: _make_img(d, r, [12, 6, 38, 30]),
                reseed=lambda d, r: _make_img(d, r, [24, 10, 50, 34]),
                accept_best_on_exhaustion=True,
            )
            self.assertEqual(out_img.parent.name, out_rep.parent.name)
            rep = json.loads(out_rep.read_text()) if out_rep.exists() else {}
            self.assertTrue(rep.get("forced_best_of_attempts"))
            self.assertEqual(rep.get("attempt_count"), 3)
