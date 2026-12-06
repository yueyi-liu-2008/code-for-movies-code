import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from movie.agent import CodexAgent
from movie.opening_camera import OpeningPhotoMismatch
from movie.pipeline import (
    InvalidModelData,
    Movie,
    PipelineError,
    grade_review,
    read,
    segment_transition,
    valid_plan,
    write,
)
from movie.story_agent import assemble, split_hard_cuts


def _director_draft_with_internal_hard_cut():
    return {
        "title": "Courtyard threshold",
        "look": "Naturalistic overcast daylight, 35mm cinema lens.",
        "cast": [
            ["traveler", "person", "Traveler", "Short black hair, navy trench coat, leather satchel."],
            ["lantern", "prop", "Brass lantern", "Weathered octagonal brass lantern with warm glass."],
        ],
        "places": [
            ["corridor", "Timber corridor leading to a heavy wooden gate."],
            ["courtyard", "Wet stone courtyard outside the wooden gate."],
        ],
        "clips": [
            {
                "d": 6,
                "entry": "opening",
                "split_reason": "opening",
                "new": [],
                "shots": [
                    {
                        "t": 0,
                        "p": 0,
                        "who": [0, 1],
                        "action": "Medium tracking shot behind the traveler walking toward the gate with the lantern.",
                    },
                    {
                        "t": 2.5,
                        "p": 1,
                        "who": [0, 1],
                        "action": "Reverse angle from the courtyard as the traveler steps across the threshold.",
                    },
                ],
            }
        ],
        "opening": "The traveler stands in the timber corridor holding the brass lantern.",
        "first_views": ["front", "reverse"],
    }


class DirectorCutAndContinuationTests(unittest.TestCase):
    def test_director_prompts_require_hard_cut_clips_offscreen_splits_and_last_frame_reuse(self):
        root = Path(__file__).resolve().parents[1] / "movie" / "instructions"
        story_md = (root / "story.md").read_text(encoding="utf-8")
        plan_md = (root / "plan.md").read_text(encoding="utf-8")

        for token in ("hard_cut", "offscreen_reentry", "duration_limit", "trim_d"):
            self.assertIn(token, story_md)
            self.assertIn(token, plan_md)
        self.assertIn("last frame", story_md.lower())
        self.assertIn("last frame", plan_md.lower())

    def test_split_hard_cuts_creates_new_short_clip_per_cut_with_exact_trim_duration(self):
        raw = _director_draft_with_internal_hard_cut()
        normalized = split_hard_cuts(raw, minimum=4)
        self.assertEqual(len(normalized["clips"]), 2)
        self.assertEqual(normalized["first_views"], ["front"])

        plan = valid_plan(assemble(raw, True, minimum=4, enforce_cut_splits=True))
        self.assertEqual(len(plan["segments"]), 2)

        seg1, seg2 = plan["segments"]
        self.assertEqual(seg1["entry_transition"], "opening")
        self.assertEqual(seg1["split_reason"], "opening")
        self.assertEqual(seg1["duration"], 4)
        self.assertAlmostEqual(seg1["trim_duration"], 2.5)
        self.assertEqual(len(seg1["shots"]), 1)
        self.assertEqual(seg1["shots"][0]["start_frame"], 0)
        self.assertEqual(len(seg1["prepared_opening"]["cameras"]), 1)

        self.assertEqual(seg2["entry_transition"], "cut")
        self.assertEqual(seg2["split_reason"], "hard_cut")
        self.assertEqual(seg2["duration"], 4)
        self.assertAlmostEqual(seg2["trim_duration"], 3.5)
        self.assertEqual(len(seg2["shots"]), 1)
        self.assertEqual(seg2["shots"][0]["start_frame"], 0)
        self.assertEqual(seg2["shots"][0]["scene_id"], "courtyard")

    def test_director_agent_enforces_offscreen_exit_and_reentry_split_in_zh_and_en(self):
        unsplit = {
            "title": "Alley pass",
            "look": "Soft rainy afternoon, realistic cinema.",
            "cast": [
                ["walker", "person", "Walker", "Olive raincoat, canvas backpack."],
            ],
            "places": [
                ["alley", "Narrow brick alley with wet cobblestones and a wooden bench."],
            ],
            "clips": [
                {
                    "d": 8,
                    "entry": "opening",
                    "split_reason": "opening",
                    "new": [],
                    "shots": [
                        {
                            "t": 0,
                            "p": 0,
                            "who": [0],
                            "action": "Fixed medium-wide view of the alley as the walker exits left and later walks back in.",
                        }
                    ],
                }
            ],
            "opening": "The walker stands beside the wooden bench in the wet brick alley.",
            "first_views": ["front"],
        }
        repaired = copy.deepcopy(unsplit)
        repaired["clips"] = [
            {
                "d": 4,
                "trim_d": 3.5,
                "entry": "opening",
                "split_reason": "opening",
                "new": [],
                "shots": [
                    {
                        "t": 0,
                        "p": 0,
                        "who": [0],
                        "action": "Fixed medium-wide shot of the alley; the walker walks left and completely exits the frame, leaving the empty wet alley.",
                    }
                ],
            },
            {
                "d": 5,
                "trim_d": 4.5,
                "entry": "continue",
                "split_reason": "offscreen_reentry",
                "new": [],
                "shots": [
                    {
                        "t": 0,
                        "p": 0,
                        "who": [0],
                        "action": "Continuing smoothly from the same locked camera on the empty alley, the walker re-enters from the left edge and sits on the bench.",
                    }
                ],
            },
        ]

        for story_text in (
            "固定机位对着湿润的砖巷，穿橄榄色雨衣的行人向画面左侧走去直至完全出镜，画面停留在空巷一秒后，行人再次从左侧重新入镜走到木长椅旁坐下。",
            "Locked-off camera in a wet brick alley: the walker in an olive raincoat walks left until completely out of frame, and after a brief empty beat re-enters the frame from the left to sit on the bench.",
        ):
            agent = CodexAgent(min_clip_seconds=4)
            agent._request = Mock(side_effect=[copy.deepcopy(unsplit), copy.deepcopy(repaired)])
            plan = valid_plan(agent.plan_with_opening(story_text))
            self.assertEqual(agent._request.call_count, 2)
            self.assertIn("offscreen_reentry", agent._request.call_args_list[1].args[1])
            self.assertEqual(len(plan["segments"]), 2)
            self.assertEqual(plan["segments"][1]["entry_transition"], "continue")
            self.assertEqual(plan["segments"][1]["split_reason"], "offscreen_reentry")

    def test_continuous_split_reasons_force_continue_transition(self):
        for reason in ("duration_limit", "offscreen_reentry"):
            raw = {
                "title": "Long walk",
                "look": "Daylight cinema.",
                "cast": [["runner", "person", "Runner", "Grey hoodie, dark trousers."]],
                "places": [["path", "Tree-lined park path."]],
                "clips": [
                    {
                        "d": 15,
                        "entry": "opening",
                        "split_reason": "opening",
                        "new": [],
                        "shots": [{"t": 0, "p": 0, "who": [0], "action": "Tracking the runner along the path."}],
                    },
                    {
                        "d": 6,
                        "entry": "cut",  # Intentionally wrong; assemble must coerce continuous splits to continue.
                        "split_reason": reason,
                        "new": [],
                        "shots": [{"t": 0, "p": 0, "who": [0], "action": "Continuing the same uninterrupted tracking shot."}],
                    },
                ],
            }
            plan = valid_plan(assemble(raw, False, minimum=4, enforce_cut_splits=True))
            self.assertEqual(plan["segments"][1]["entry_transition"], "continue")
            self.assertEqual(segment_transition(plan["segments"][1], first=False), "continue")

    def test_prepare_opening_reuses_prior_last_frame_for_continuous_splits_and_generates_for_hard_cut(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "story.txt").write_text("Continuous vs hard cut opening test.", encoding="utf-8")
            write(run_dir / "progress.json", {"provider": "ark", "video_provider": "ark"})

            prev_output_dir = run_dir / "segment-01" / "attempt-01" / "frames" / "output"
            prev_output_dir.mkdir(parents=True, exist_ok=True)
            last_frame_trimmed = prev_output_dir / "0059.png"
            Image.new("RGB", (320, 180), (42, 84, 126)).save(last_frame_trimmed)
            Image.new("RGB", (320, 180), (200, 10, 10)).save(prev_output_dir / "0095.png")
            prev_video = run_dir / "segment-01" / "attempt-01" / "video.mp4"
            prev_video.write_bytes(b"fake")
            write(prev_video.parent / "evidence.json", {"frame_count": 96, "fps": 24})

            image_gen = Mock()
            image_gen.source_name = "ark-seedream"

            def _fake_generate(_prompt, _files, out_path):
                Image.new("RGB", (320, 180), (180, 160, 120)).save(out_path)

            image_gen.generate.side_effect = _fake_generate
            movie = Movie(run_dir, agent=Mock(), service=Mock(), image_generator=image_gen)

            # 1) previous_end_frame respects trim_duration (2.5s -> frame 59, not padded frame 95).
            extracted_prior = movie.previous_end_frame(prev_video, target_duration=2.5)
            self.assertEqual(extracted_prior, last_frame_trimmed)

            # 2) Both duration_limit and offscreen_reentry reuse prior_frame without calling image_generator.
            for idx, reason in enumerate(("duration_limit", "offscreen_reentry"), start=2):
                attempt = run_dir / f"segment-0{idx}" / "attempt-01"
                seg_plan = {
                    "duration": 5,
                    "split_reason": reason,
                    "prompt": "Seamless continuation.",
                    "references": [],
                    "opening_frame": {"description": "Same continuous frame.", "reference_ids": []},
                    "shots": [{"start_frame": 0, "scene_id": "alley", "description": "Continues.", "identity_ids": []}],
                }
                opening = movie.prepare_opening(
                    attempt,
                    seg_plan,
                    references=[],
                    transition="continue",
                    prior_frame=extracted_prior,
                )
                self.assertEqual(opening["entry_transition"], "continue")
                self.assertEqual(opening["split_reason"], reason)
                self.assertEqual(opening["image_recipe"], "continuation")
                self.assertNotIn("image_prompt", opening)
                self.assertIsNone(read(attempt / "opening-source.json")["image_prompt"])
                self.assertNotIn(opening["source"], ("ark-seedream", "gpt-image"))
                with Image.open(run_dir / opening["file"]) as copied:
                    self.assertEqual(copied.getpixel((10, 10)), (42, 84, 126))
            image_gen.generate.assert_not_called()

            # 3) Missing prior_frame on a continuous segment raises PipelineError instead of calling Seedream.
            bad_attempt = run_dir / "segment-04" / "attempt-01"
            with self.assertRaises(PipelineError):
                movie.prepare_opening(
                    bad_attempt,
                    {
                        "duration": 5,
                        "split_reason": "duration_limit",
                        "prompt": "Broken continuation.",
                        "references": [],
                        "shots": [{"start_frame": 0, "scene_id": "alley", "description": "Continues."}],
                    },
                    references=[],
                    transition="continue",
                    prior_frame=None,
                )
            image_gen.generate.assert_not_called()

            # 4) Hard cut DOES call image_generator to synthesize a fresh opening frame.
            cut_attempt = run_dir / "segment-05" / "attempt-01"
            cut_opening = movie.prepare_opening(
                cut_attempt,
                {
                    "duration": 4,
                    "split_reason": "hard_cut",
                    "prompt": "Reverse angle hard cut.",
                    "references": [],
                    "opening_frame": {"description": "New reverse-angle composition.", "reference_ids": []},
                    "shots": [{"start_frame": 0, "scene_id": "courtyard", "description": "Reverse angle."}],
                },
                references=[],
                transition="cut",
                prior_frame=None,
            )
            self.assertEqual(cut_opening["source"], "ark-seedream")
            self.assertEqual(image_gen.generate.call_count, 1)

    def test_fit_guided_opening_preserves_continuation_camera_when_actor_is_offscreen(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "story.txt").write_text("Offscreen continuation camera fallback.", encoding="utf-8")
            write(run_dir / "progress.json", {"provider": "ark", "video_provider": "ark"})
            attempt = run_dir / "segment-02" / "attempt-01"
            attempt.mkdir(parents=True, exist_ok=True)
            still = attempt / "opening-frame.png"
            Image.new("RGB", (320, 180), (60, 70, 80)).save(still)

            movie = Movie(run_dir, agent=Mock(), service=Mock(), image_generator=Mock())
            plan = {
                "duration": 5,
                "split_reason": "offscreen_reentry",
                "shots": [
                    {
                        "start_frame": 0,
                        "scene_id": "alley",
                        "description": "Empty alley before walker re-enters.",
                        "camera": [{"frame": 0, "position": [0.0, 1.6, 4.2], "target": [0.0, 1.2, 0.0], "fov": 42}],
                        "tracks": [],
                    }
                ],
            }
            opening = {
                "file": str(still.relative_to(run_dir)),
                "entry_transition": "continue",
                "source": "segment-01/attempt-01/frames/output/0083.png",
            }
            prior_cam = {"position": [0.2, 1.65, 4.0], "target": [0.0, 1.2, 0.0], "fov": 40}

            with patch(
                "movie.opening_camera.fit_opening_camera",
                side_effect=OpeningPhotoMismatch({"camera": prior_cam, "reason": "No visible actor in empty frame"}),
            ):
                out_plan, cam, report = movie.fit_guided_opening(
                    attempt,
                    {"scenes": [{"id": "alley"}], "entities": []},
                    plan,
                    opening,
                    references=[],
                    identities=[],
                    previous_camera=prior_cam,
                )
            self.assertIs(out_plan, plan)
            self.assertEqual(cam, prior_cam)
            self.assertTrue(report["continuation_camera_preserved"])

    def test_grade_review_ignores_cuts_past_trim_duration(self):
        plan = {
            "duration": 4,
            "trim_duration": 2.5,
            "shots": [{"start_frame": 0, "scene_id": "hall", "description": "Single short shot."}],
        }
        review = {
            "observed_cuts": [72],  # At 3.0s, inside padded tail past 2.5s (frame 60)
            "issues": [],
            "observations": "Clean up to 2.5s.",
        }
        grade = grade_review(review, plan)
        self.assertTrue(grade["pass"])
        self.assertEqual(grade["observed_cuts"], [])


if __name__ == "__main__":
    unittest.main()
