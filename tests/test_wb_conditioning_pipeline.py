import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from movie import spatial_review
from movie.agent import _validate
from movie.ark_video import ArkVideoClient, MAX_PROMPT_CHARS
from movie.h3 import APIError, SensitiveContentError
from movie.pipeline import (
    ARK_MAX_PROMPT_CHARS,
    ARK_RESERVED_CHECKPOINT_CHARS,
    EMPTY_WORLD,
    Movie,
    PipelineError,
    compile_prompt,
    grade_review,
    projected_layout,
    prune_ark_video_references,
    read,
    write,
)
from movie.proxy_quality import ProxyQualityError
from movie.story_agent import assemble


def _draw_textured_png(path, *, pattern="rect", size=(320, 180)):
    img = Image.new("RGB", size, (24, 30, 42))
    draw = ImageDraw.Draw(img)
    if pattern == "rect":
        draw.rectangle([30, 20, 140, 150], fill=(210, 160, 70), outline=(255, 255, 255), width=3)
        draw.ellipse([180, 40, 290, 150], fill=(60, 175, 130), outline=(15, 20, 25), width=3)
    else:
        draw.polygon([(20, 160), (160, 20), (300, 160)], fill=(190, 70, 90), outline=(240, 240, 240))
        draw.rectangle([120, 90, 260, 170], fill=(40, 95, 200), outline=(255, 255, 255), width=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def _make_world_and_identities():
    identities = [
        {"id": "hero", "kind": "person", "prompt_name": "Hero", "color": "#e03460", "appearance": "Blue wool coat."},
        {"id": "lantern", "kind": "prop", "prompt_name": "Brass lantern", "color": "#30b771", "appearance": "Weathered brass."},
    ]
    world = {
        "scenes": [{"id": "yard", "description": "Stone courtyard.", "enclosure": None}],
        "entities": [
            {
                "id": "yard_ground",
                "scene_id": "yard",
                "label": "ground",
                "kind": "architecture",
                "position": [0, 0, 0],
                "yaw": 0,
                "size": [8, 0.2, 8],
                "parts": [{"id": "floor", "parent_id": None, "shape": "box", "position": [0, -0.1, 0], "rotation": [0, 0, 0], "size": [8, 0.2, 8]}],
            },
            {
                "id": "hero",
                "scene_id": "yard",
                "label": "Hero",
                "kind": "person",
                "position": [0, 0, 0],
                "yaw": 0,
                "size": [0.5, 1.7, 0.4],
                "parts": [
                    {"id": "body", "parent_id": None, "shape": "box", "position": [0, 0.5, 0], "rotation": [0, 0, 0], "size": [0.4, 1.0, 0.4]},
                    {"id": "head", "parent_id": "body", "shape": "sphere", "position": [0, 0.6, 0], "rotation": [0, 0, 0], "size": [0.25, 0.25, 0.25]},
                ],
            },
            {
                "id": "lantern",
                "scene_id": "yard",
                "label": "Brass lantern",
                "kind": "prop",
                "position": [0.4, 0.9, 0.1],
                "yaw": 0,
                "size": [0.2, 0.3, 0.2],
                "parts": [
                    {"id": "body", "parent_id": None, "shape": "cylinder", "position": [0, 0.15, 0], "rotation": [0, 0, 0], "size": [0.16, 0.24, 0.16]},
                    {"id": "handle", "parent_id": "body", "shape": "box", "position": [0, 0.15, 0], "rotation": [0, 0, 0], "size": [0.18, 0.04, 0.04]},
                ],
            },
        ],
        "connections": [],
    }
    return world, identities


class ArkVideoConditioningTests(unittest.TestCase):
    def test_ark_submit_normalizes_tokens_strips_flags_and_defaults_audio_false(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            opening = _draw_textured_png(root / "opening.png")
            detail = _draw_textured_png(root / "detail.png", pattern="poly")
            video = root / "proxy.mp4"
            video.write_bytes(b"guide-bytes")
            client = ArkVideoClient("ark-test-key", video_resolver=lambda _p: "https://cdn.example/guide.mp4")

            with patch.object(client, "_json", return_value={"id": "cgt-ark-1"}) as post:
                task_id = client.submit(
                    "Follow <Video 1> from <Picture 1> using <Picture 2>. --camerafixed true",
                    [detail],
                    video,
                    6,
                    first_frame=opening,
                )
            self.assertEqual(task_id, "cgt-ark-1")
            payload = post.call_args.args[2]
            self.assertFalse(payload["generate_audio"])
            self.assertEqual(payload["ratio"], "16:9")
            self.assertEqual(payload["omni_reference_task_type"], "reference")
            self.assertNotIn("camera_fixed", payload)
            self.assertNotIn("camerafixed", payload)
            prompt_text = payload["content"][0]["text"]
            self.assertIn("@Video1", prompt_text)
            self.assertIn("@Image1", prompt_text)
            self.assertIn("@Image2", prompt_text)
            self.assertNotIn("<Video 1>", prompt_text)
            self.assertNotIn("<Picture 1>", prompt_text)
            self.assertNotIn("camerafixed", prompt_text.lower())
            roles = [item["role"] for item in payload["content"][1:]]
            self.assertEqual(roles, ["reference_image", "reference_image", "reference_video"])

            # Native opening without proxy_video or extra images uses first_frame + adaptive ratio
            with patch.object(client, "_json", return_value={"id": "cgt-ark-2"}) as post_native:
                client.submit("Direct shot.", [], None, 4, first_frame=opening)
            native_payload = post_native.call_args.args[2]
            self.assertEqual(native_payload["ratio"], "adaptive")
            self.assertEqual(native_payload["content"][1]["role"], "first_frame")
            self.assertNotIn("omni_reference_task_type", native_payload)

            # Prompt limit is 20000 characters
            long_prompt = "x" * MAX_PROMPT_CHARS
            with patch.object(client, "_json", return_value={"id": "cgt-ark-20k"}):
                self.assertEqual(client.submit(long_prompt, [], None, 4, first_frame=opening), "cgt-ark-20k")
            with self.assertRaises(APIError):
                client.submit("x" * (MAX_PROMPT_CHARS + 1), [], None, 4, first_frame=opening)

            # Inline --camera_fixed / --camerafixed flags are stripped even when proxy_video is None
            with patch.object(client, "_json", return_value={"id": "cgt-ark-no-flags"}) as post_clean:
                client.submit("Direct shot. --camera_fixed=true --camerafixed false", [], None, 4, first_frame=opening)
            self.assertEqual(post_clean.call_args.args[2]["content"][0]["text"], "Direct shot.")


class PromptingAndPruningTests(unittest.TestCase):
    def test_story_agent_omits_segment1_settings_on_later_clips(self):
        draft = {
            "title": "Yard",
            "look": "Natural daylight, 35mm lens.",
            "cast": [["hero", "person", "Hero", "Wool coat."]],
            "places": [["yard", "Spotless whitewashed stone courtyard."], ["lane", "Narrow cobblestone alley."]],
            "clips": [
                {"d": 4, "entry": "opening", "shots": [{"t": 0, "p": 0, "who": [0], "action": "Hero stands by the wall."}], "new": []},
                {"d": 4, "entry": "cut", "shots": [{"t": 0, "p": 0, "who": [0], "action": "Hero crosses the empty yard."}], "new": []},
            ],
            "opening": "Hero stands in the yard.",
            "first_views": ["front"],
        }
        plan = assemble(draft, True)
        seg1, seg2 = plan["segments"]
        self.assertIn("Spotless whitewashed stone courtyard.", seg1["prompt"])
        self.assertNotIn("Spotless whitewashed stone courtyard.", seg2["prompt"])
        self.assertTrue(seg2["prompt"].startswith("Natural daylight, 35mm lens."))

    def test_compile_prompt_ark_video_first_dedup_static_and_multishot_guidance(self):
        world, identities = _make_world_and_identities()
        plan = {
            "duration": 8,
            "prompt": "Natural daylight, 35mm lens. Hard cut to Hero holding the lantern in a tripod shot. Reverse angle without the lantern.",
            "shots": [
                {
                    "start_frame": 0,
                    "scene_id": "yard",
                    "description": "Hard cut to Hero holding the lantern in a tripod shot.",
                    "identity_ids": ["hero", "lantern"],
                    "camera": [
                        {"frame": 0, "position": [0, 1.5, 4], "target": [0, 1.0, 0], "fov": 45},
                        {"frame": 95, "position": [0, 1.5, 4], "target": [0, 1.0, 0], "fov": 45},
                    ],
                    "tracks": [
                        {"entity_id": "hero", "action": "Stands still.", "keys": [{"frame": 0, "position": [0, 0, 0], "yaw": 0}]},
                        {"entity_id": "lantern", "action": "Held steady.", "keys": [{"frame": 0, "position": [0.4, 0.9, 0.1], "yaw": 0}]},
                    ],
                },
                {
                    "start_frame": 96,
                    "scene_id": "yard",
                    "description": "Cut to reverse angle without the lantern.",
                    "identity_ids": ["hero"],
                    "camera": [
                        {"frame": 96, "position": [0, 1.5, -4], "target": [0, 1.0, 0], "fov": 45},
                    ],
                    "tracks": [
                        {"entity_id": "hero", "action": "Turns toward the gate.", "keys": [{"frame": 96, "position": [0, 0, 0], "yaw": 3.14}]},
                    ],
                },
            ],
        }
        refs = [{"id": "ref-hero", "kind": "identity", "target_id": "hero", "view": "back", "file": "refs/hero.jpg"}]
        rows = [[f, "hero", 50, 50, 20, 60] for f in range(0, 192, 8)]
        prompt = compile_prompt(
            plan,
            refs,
            world,
            True,
            opening_transition="cut",
            identities=identities,
            screen_layout={"rows": rows},
            video_provider="ark",
        )
        self.assertIn("@Video1", prompt)
        self.assertIn("@Image1", prompt)
        self.assertIn("@Image2", prompt)
        self.assertNotIn("<Video 1>", prompt)
        self.assertNotIn("<Picture 1>", prompt)
        self.assertLess(prompt.index("@Video1"), prompt.index("@Image1"))
        self.assertNotIn("[Shot 1] Hard cut", prompt)
        self.assertIn("[Shot 1] Hero holding the lantern in a locked-off camera shot.", prompt)
        self.assertNotIn("tripod", prompt.lower())
        self.assertEqual(prompt.count("Hero holding the lantern"), 1)
        self.assertIn("Keep a locked-off camera throughout this shot", prompt)
        self.assertIn("do not carry over Brass lantern from [Shot 1]", prompt)
        self.assertIn("opposing camera angle", prompt)
        self.assertIn("00:07.667 Hero:", prompt)

        # Transitive action verb "Cut the rope..." must not be stripped
        rope_plan = {
            "duration": 4,
            "prompt": "Warm sun.",
            "shots": [{"start_frame": 0, "scene_id": "yard", "description": "Cut the rope cleanly.", "identity_ids": [], "camera": [], "tracks": []}],
        }
        rope_prompt = compile_prompt(rope_plan, [], world, True, opening_transition="cut", video_provider="ark")
        self.assertIn("[Shot 1] Cut the rope cleanly.", rope_prompt)

        # Projected layout accounts for header upfront and Ark reserves 2800 chars
        self.assertEqual(projected_layout(rows[:2], {e["id"]: e for e in world["entities"]}, 10, video_ref="@Video1"), "")
        huge_plan = copy.deepcopy(plan)
        huge_plan["prompt"] = "x" * (ARK_MAX_PROMPT_CHARS - ARK_RESERVED_CHECKPOINT_CHARS + 100)
        with self.assertRaisesRegex(Exception, str(ARK_MAX_PROMPT_CHARS - ARK_RESERVED_CHECKPOINT_CHARS)):
            compile_prompt(huge_plan, refs, world, True, screen_layout={"rows": rows}, video_provider="ark")

    def test_prune_ark_video_references_drops_consumed_same_angle_crops_but_keeps_multishot_or_unconsumed(self):
        segment = {
            "shots": [
                {"start_frame": 0, "scene_id": "yard", "identity_ids": ["hero", "lantern"], "tracks": [
                    {"entity_id": "hero", "keys": [{"frame": 0, "position": [0, 0, 0], "yaw": 0.0}]},
                    {"entity_id": "lantern", "keys": [{"frame": 0, "position": [0.4, 0.9, 0.1], "yaw": 0.0}]},
                ]},
                {"start_frame": 96, "scene_id": "alley", "identity_ids": ["hero"], "tracks": [
                    {"entity_id": "hero", "keys": [{"frame": 96, "position": [0, 0, 0], "yaw": 2.0}]},
                ]},
            ],
            "landmarks": [{"id": "arch", "scene_id": "alley", "description": "Stone arch"}],
        }
        chosen = [
            {"id": "ref-yard", "kind": "scene", "target_id": "yard", "source": "s1.mp4"},
            {"id": "ref-alley", "kind": "scene", "target_id": "alley", "source": "s1.mp4"},
            {"id": "ref-lantern", "kind": "identity", "target_id": "lantern", "source": "s1.mp4"},
            {"id": "ref-hero", "kind": "identity", "target_id": "hero", "source": "s1.mp4"},
            {"id": "ref-fresh-prop", "kind": "identity", "target_id": "lantern"},
        ]
        pruned = prune_ark_video_references(
            chosen,
            segment,
            "cut",
            opening={"reference_ids": ["ref-yard"]},
        )
        self.assertEqual([r["id"] for r in pruned], ["ref-hero", "ref-fresh-prop"])

    def test_compile_prompt_strips_cut_punctuation_sanitizes_static_tripod_and_omits_empty_ark_image2(self):
        world, identities = _make_world_and_identities()
        for shot_desc, expected in (
            ("Hard cut. Hero enters the yard.", "[Shot 1] Hero enters the yard."),
            ("Hard cut — Hero enters.", "[Shot 1] Hero enters."),
            ("Hard cut – Hero enters.", "[Shot 1] Hero enters."),
        ):
            plan = {
                "duration": 4,
                "prompt": "Natural daylight.",
                "shots": [
                    {
                        "start_frame": 0,
                        "scene_id": "yard",
                        "description": shot_desc,
                        "identity_ids": ["hero"],
                        "camera": [{"frame": 0, "position": [0, 1.5, 4], "target": [0, 1.0, 0], "fov": 45}],
                        "tracks": [],
                    }
                ],
            }
            prompt = compile_prompt(
                plan,
                [],
                world,
                True,
                opening_transition="cut",
                identities=identities,
                video_provider="ark",
            )
            self.assertIn(expected, prompt)
            self.assertNotIn("@Image2", prompt)

        tripod_plan = {
            "duration": 4,
            "prompt": "Stationary tripod camera holds wide.",
            "shots": [
                {
                    "start_frame": 0,
                    "scene_id": "yard",
                    "description": "Static tripod camera watches Hero near a wooden tripod prop.",
                    "identity_ids": ["hero"],
                    "camera": [{"frame": 0, "position": [0, 1.5, 4], "target": [0, 1.0, 0], "fov": 45}],
                    "tracks": [],
                }
            ],
        }
        tripod_prompt = compile_prompt(
            tripod_plan,
            [],
            world,
            True,
            opening_transition="cut",
            identities=identities,
            video_provider="ark",
        )
        self.assertIn("Stationary camera holds wide.", tripod_prompt)
        self.assertIn("[Shot 1] Static camera watches Hero near a wooden tripod prop.", tripod_prompt)
        self.assertNotIn("static tripod camera", tripod_prompt.lower())
        self.assertNotIn("stationary tripod camera", tripod_prompt.lower())

        ref = [{"id": "ref-hero", "kind": "identity", "target_id": "hero", "view": "back", "file": "refs/hero.jpg"}]
        prompt_with_ref = compile_prompt(
            tripod_plan,
            ref,
            world,
            True,
            opening_transition="cut",
            identities=identities,
            video_provider="ark",
        )
        self.assertIn("never start from or cut to @Image2 or later pictures", prompt_with_ref)
        self.assertIn("gray-clay white-model proxy", prompt_with_ref)
        self.assertIn("never the flat marker color or clay shading", prompt_with_ref)
        self.assertLess(prompt_with_ref.index("@Video1"), prompt_with_ref.index("@Image1"))

    def test_repair_image_preserves_scene_description_color_cues_and_skips_broken_swatches(self):
        from movie.opening_alignment import repair_image
        with TemporaryDirectory() as td:
            root = Path(td)
            guide = _draw_textured_png(root / "guide.png", pattern="rect")
            cand = _draw_textured_png(root / "cand.png", pattern="poly")
            out = root / "repaired.png"
            gen = Mock()
            bad_sub = {
                "observation": {
                    "anchors": [{"id": "hero", "guide_box": [20, 10, 45, 85], "image_box": [60, 10, 90, 85]}],
                    "checks": {"subjects": "different", "viewpoint": "match", "crop": "match", "occlusion": "match", "scene_layout": "different"},
                    "fix": "Remove extra subject.",
                },
                "issues": ["subjects: different"],
            }
            repair_image(
                gen,
                out,
                guide,
                cand,
                bad_sub,
                "Warm brick workshop. Hero wears blue wool.",
                color_cues=["In Image 1, #e03460 marks Hero."],
            )
            desc, sources, _ = gen.generate.call_args.args
            self.assertEqual(sources, [guide])
            self.assertIn("Warm brick workshop", desc)
            self.assertIn("#e03460 marks Hero", desc)
            self.assertIn("Never leave gray clay", desc)

            gen.generate.reset_mock()
            ok_sub = {
                "observation": {
                    "anchors": [{"id": "hero", "guide_box": [20, 10, 45, 85], "image_box": [20, 10, 45, 85]}],
                    "checks": {"subjects": "match", "viewpoint": "different", "crop": "match", "occlusion": "match", "scene_layout": "match"},
                    "fix": "Turn slightly.",
                },
                "issues": ["viewpoint: different"],
            }
            repair_image(gen, root / "repaired2.png", guide, cand, ok_sub, "Warm brick workshop.")
            desc2, sources2, _ = gen.generate.call_args.args
            self.assertEqual(len(sources2), 2)
            self.assertIn("Image 2 is a sheet", desc2)


class PipelineConditioningGatesTests(unittest.TestCase):
    def test_prepare_opening_wires_seed_anchors_and_alignment_repair_on_nonuniform_images(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "story.txt").write_text("Hero in yard.")
            write(root / "progress.json", {"segments": [], "initial_references": [], "video_provider": "ark"})
            world, identities = _make_world_and_identities()
            attempt = root / "segment-02" / "attempt-01"
            attempt.mkdir(parents=True)
            seed_path = attempt / "opening-seed" / "abc" / "frame-0000.png"
            _draw_textured_png(seed_path, pattern="rect")

            agent = Mock()
            agent.supports_opening_alignment = True
            agent.compare_opening.side_effect = [
                {
                    "checks": {"subjects": "match", "viewpoint": "match", "crop": "match", "occlusion": "match", "scene_layout": "match"},
                    "evidence": "Aligned.",
                    "fix": "",
                    "anchors": [{"id": "hero", "guide_box": [30, 20, 70, 85], "image_box": [30, 20, 70, 85]}],
                },
            ]

            gen_calls = []

            def fake_gen(desc, files, out):
                gen_calls.append(desc)
                # First generate writes mismatched pattern (short-circuited deterministically by strict_deterministic=True);
                # repair writes matching rect texture and passes compare_opening.
                _draw_textured_png(out, pattern="poly" if len(gen_calls) == 1 else "rect")
                return out

            img_gen = Mock()
            img_gen.source_name = "ark-seedream"
            img_gen.generate.side_effect = fake_gen
            movie = Movie(root, agent, Mock(), image_generator=img_gen)
            plan = {
                "prompt": "Hero stands in yard.",
                "opening_frame": {"description": "Hero in courtyard.", "reference_ids": []},
                "shots": [{"start_frame": 0, "scene_id": "yard", "identity_ids": ["hero"], "tracks": []}],
            }
            with patch("movie.opening_seed.render_seed_frame", return_value=seed_path):
                opening = movie.prepare_opening(attempt, plan, [], "cut", None, identities=identities, staging=world)

            self.assertEqual(len(gen_calls), 2)
            self.assertIn("solely as a temporary ID tag", gen_calls[1])
            self.assertIn("Blue wool coat", gen_calls[1])
            self.assertEqual(agent.compare_opening.call_count, 1)
            self.assertIn("alignment_report", opening)
            self.assertTrue((root / opening["alignment_report"]).is_file())
            self.assertNotEqual(opening["file"], "segment-02/attempt-01/opening-frame.png")
            self.assertEqual(opening["original_unaligned_file"], "segment-02/attempt-01/opening-frame.png")

    def test_fit_guided_opening_verify_seed_alignment_rerolls_and_blocks_persistent_drift(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "story.txt").write_text("Hero in yard.")
            write(root / "progress.json", {"segments": [], "initial_references": [], "video_provider": "ark"})
            attempt = root / "segment-02" / "attempt-01"
            attempt.mkdir(parents=True)
            photo = _draw_textured_png(attempt / "opening-frame.png", pattern="rect")
            seed_path = _draw_textured_png(attempt / "opening-seed" / "k" / "frame-0000.png", pattern="rect")
            opening = {
                "file": str(photo.relative_to(root)),
                "description": "Wide courtyard view.",
                "entry_transition": "cut",
                "reference_ids": [],
                "source": "ark-seedream",
                "seed_frame": str(seed_path.relative_to(root)),
            }
            write(attempt / "opening-source.json", {**opening, "image_prompt": "Wide.", "image_sources": [opening["seed_frame"]]})
            world, identities = _make_world_and_identities()
            plan = {
                "duration": 4,
                "prompt": "Hero in yard.",
                "shots": [{"start_frame": 0, "scene_id": "yard", "identity_ids": ["hero"], "camera": [{"frame": 0, "position": [0, 1.5, 4], "target": [0, 1, 0], "fov": 45}], "tracks": []}],
                "opening_frame": {"description": "Wide courtyard view.", "reference_ids": []},
                "references": [],
            }
            img_gen = Mock()
            img_gen.source_name = "ark-seedream"
            img_gen.generate.side_effect = lambda _d, _s, out: _draw_textured_png(out, pattern="rect")
            movie = Movie(root, Mock(spec=[]), Mock(), image_generator=img_gen)

            # First fit drifts > 4.5pp; reroll returns <= 6.5pp and succeeds
            with patch("movie.opening_camera.fit_opening_camera", side_effect=[
                ({"frame": 0, "position": [0, 1.5, 4], "target": [0, 1, 0], "fov": 45}, {"seed_median_error_pp": 8.2, "fit_median_error_pp": 1.1}),
                ({"frame": 0, "position": [0, 1.5, 4], "target": [0, 1, 0], "fov": 45}, {"seed_median_error_pp": 5.0, "fit_median_error_pp": 1.4}),
            ]), patch("movie.opening_seed.render_seed_frame", return_value=seed_path):
                _, _, report = movie.fit_guided_opening(attempt, world, plan, opening, [], identities)
            self.assertTrue(report["rerolled_cut_opening"])
            self.assertTrue((attempt / "opening-cut-reroll.json").is_file())

            # Persistent approximate_6dof_fit after reroll raises PipelineError
            with patch("movie.opening_camera.fit_opening_camera", return_value=(
                {"frame": 0, "position": [0, 1.5, 4], "target": [0, 1, 0], "fov": 45},
                {"seed_median_error_pp": 2.0, "fit_median_error_pp": 1.0, "pose_source": "approximate_6dof_fit"},
            )):
                with self.assertRaisesRegex(PipelineError, "approximate_6dof_fit"):
                    movie.fit_guided_opening(attempt, world, plan, opening, [], identities)

    def test_reroll_cut_opening_after_alignment_repair_regenerates_fresh_seeded_still(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "story.txt").write_text("Hero in yard.")
            write(root / "progress.json", {"segments": [], "initial_references": [], "video_provider": "ark"})
            world, identities = _make_world_and_identities()
            attempt = root / "segment-02" / "attempt-01"
            attempt.mkdir(parents=True)
            seed_path = _draw_textured_png(attempt / "opening-seed" / "abc" / "frame-0000.png", pattern="rect")

            agent = Mock()
            agent.supports_opening_alignment = True
            agent.compare_opening.return_value = {
                "checks": {"subjects": "match", "viewpoint": "match", "crop": "match", "occlusion": "match", "scene_layout": "match"},
                "evidence": "Aligned.",
                "fix": "",
                "anchors": [{"id": "hero", "guide_box": [30, 20, 70, 85], "image_box": [30, 20, 70, 85]}],
            }

            gen_calls = []

            def fake_gen(desc, files, out):
                gen_calls.append((desc, list(files), out))
                _draw_textured_png(out, pattern="poly" if len(gen_calls) == 1 else "rect")
                out.with_suffix(".ark.json").write_text("{}", encoding="utf-8")
                out.with_suffix(".atlas.json").write_text("{}", encoding="utf-8")
                out.with_name(out.name + ".ark-origin.json").write_text("{}", encoding="utf-8")
                return out

            img_gen = Mock()
            img_gen.source_name = "ark-seedream"
            img_gen.generate.side_effect = fake_gen
            movie = Movie(root, agent, Mock(), image_generator=img_gen)
            plan = {
                "duration": 4,
                "prompt": "Hero stands in yard.",
                "opening_frame": {"description": "Hero in courtyard.", "reference_ids": []},
                "shots": [{
                    "start_frame": 0,
                    "scene_id": "yard",
                    "identity_ids": ["hero"],
                    "camera": [{"frame": 0, "position": [0, 1.5, 4], "target": [0, 1, 0], "fov": 45}],
                    "tracks": [],
                }],
                "references": [],
            }
            with patch("movie.opening_seed.render_seed_frame", return_value=seed_path):
                opening = movie.prepare_opening(attempt, plan, [], "cut", None, identities=identities, staging=world)

            self.assertEqual(len(gen_calls), 2)
            self.assertEqual(opening["original_unaligned_file"], "segment-02/attempt-01/opening-frame.png")
            self.assertTrue((attempt / "opening-frame.png").is_file())
            _draw_textured_png(attempt / "opening-repair" / "opening-frame.png", pattern="poly")
            write(attempt / "opening-repair" / "opening-source.json", {"file": "segment-02/attempt-01/opening-repair/opening-frame.png"})
            _draw_textured_png(attempt / "photo-first" / "opening-frame.png", pattern="poly")
            (attempt / "photo-first" / "opening-frame.ark.json").write_text("{}", encoding="utf-8")

            with patch("movie.opening_camera.fit_opening_camera", side_effect=[
                ({"frame": 0, "position": [0, 1.5, 4], "target": [0, 1, 0], "fov": 45}, {"seed_median_error_pp": 8.2, "fit_median_error_pp": 1.1}),
                ({"frame": 0, "position": [0, 1.5, 4], "target": [0, 1, 0], "fov": 45}, {"seed_median_error_pp": 2.0, "fit_median_error_pp": 1.0}),
            ]), patch("movie.opening_seed.render_seed_frame", return_value=seed_path):
                _, _, report = movie.fit_guided_opening(attempt, world, plan, opening, [], identities)

            self.assertTrue(report["rerolled_cut_opening"])
            self.assertEqual(len(gen_calls), 3)
            self.assertEqual(gen_calls[2][1][0], seed_path)
            self.assertEqual(agent.compare_opening.call_count, 2)
            self.assertNotEqual(opening["image_recipe"], "existing_image")
            self.assertIsNotNone(opening["seed_frame"])
            self.assertFalse((attempt / "opening-repair").exists())
            self.assertFalse((attempt / "photo-first" / "opening-frame.png").exists())
            unfit = attempt / "opening-unfit-01"
            self.assertTrue((unfit / "opening-frame.png").is_file())
            self.assertTrue((unfit / "opening-frame.ark.json").is_file())
            self.assertTrue((unfit / "opening-frame.atlas.json").is_file())
            self.assertTrue((unfit / "opening-frame.png.ark-origin.json").is_file())
            self.assertTrue((unfit / "opening-repair" / "opening-frame.png").is_file())
            self.assertTrue((unfit / "photo-first" / "opening-frame.png").is_file())

    def test_sensitive_reroll_after_alignment_repair_regenerates_fresh_safe_image(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "story.txt").write_text("Hero in yard.")
            write(root / "progress.json", {"segments": [], "initial_references": [], "video_provider": "ark", "stage_initial_proxy": True})
            world, identities = _make_world_and_identities()

            agent = Mock()
            agent.supports_initial_proxy = True
            agent.supports_opening_alignment = True
            agent.compare_opening.return_value = {
                "checks": {"subjects": "match", "viewpoint": "match", "crop": "match", "occlusion": "match", "scene_layout": "match"},
                "evidence": "Aligned.",
                "fix": "",
                "anchors": [{"id": "hero", "guide_box": [30, 20, 70, 85], "image_box": [30, 20, 70, 85]}],
            }
            prep_template = {
                "duration": 4,
                "prompt": "Hero in yard.",
                "shots": [{"start_frame": 0, "scene_id": "yard", "description": "Hero stands.", "identity_ids": ["hero"],
                           "camera": [{"frame": 0, "position": [0, 1.5, 4], "target": [0, 1, 0], "fov": 45}],
                           "tracks": [{"entity_id": "hero", "action": "Stands.", "keys": [{"frame": 0, "position": [0, 0, 0], "yaw": 0}]}]}],
                "setup": {"scenes": [{"id": "yard", "description": "Yard", "enclosure": None}], "entities": world["entities"], "connections": []},
                "opening_frame": {"description": "Portrait at gate.", "reference_ids": []},
                "references": [],
            }
            agent.prepare.side_effect = lambda *_a, **_kw: copy.deepcopy(prep_template)
            agent.prepare.__name__ = "prepare"
            agent.review.return_value = {
                "observed_cuts": [], "issues": [], "observations": "Good.",
                "scene_updates": [{"scene": {"id": "yard", "description": "Yard", "enclosure": None}, "evidence_frame": 0}],
                "entity_updates": [{"entity": world["entities"][1], "evidence_frame": 0, "state_note": "ok"}],
                "reference_candidates": [
                    {"kind": "identity", "id": "hero", "frame": 0, "bbox": [0.2, 0.1, 0.3, 0.7], "view": "front", "reason": "Hero."}
                ],
            }
            agent.review.__name__ = "review"
            agent.retrieve.return_value = {"opening": [], "video": [], "selected": []}

            submitted_frames = []

            def fake_submit(prompt, chosen, proxy, dur, *, first_frame=None):
                submitted_frames.append((first_frame, first_frame.read_bytes() if first_frame else b""))
                if len(submitted_frames) == 1:
                    raise SensitiveContentError("privacy", content_index=1, provider_code="InputImageSensitiveContentDetected.PrivacyInformation")
                return "task-ok"

            svc = Mock()
            svc.submit.side_effect = fake_submit
            svc.status.return_value = {"status": "succeeded", "content": {"url": "https://cdn.example/ok.mp4"}}
            svc.download.side_effect = lambda _u, out: out.write_bytes(b"mp4") or out

            gen_calls = []

            def fake_gen(desc, files, out):
                gen_calls.append((desc, list(files), out))
                _draw_textured_png(out, pattern="poly" if len(gen_calls) == 1 else "rect")
                if len(gen_calls) == 3:
                    # Ensure distinct safe image bytes while preserving rect layout signal
                    img = Image.open(out)
                    img.putpixel((5, 5), (250, 250, 250))
                    img.save(out)
                out.with_suffix(".ark.json").write_text("{}", encoding="utf-8")
                out.with_suffix(".atlas.json").write_text("{}", encoding="utf-8")
                out.with_name(out.name + ".ark-origin.json").write_text("{}", encoding="utf-8")
                return out

            img_gen = Mock()
            img_gen.source_name = "ark-seedream"
            img_gen.generate.side_effect = fake_gen
            seed = _draw_textured_png(root / "segment-01" / "attempt-01" / "opening-seed" / "k" / "frame-0000.png", pattern="rect")

            def fake_render_from_photo(att, _st, pl, _op, **_kw):
                p = att / "proxy.mp4"
                p.write_bytes(b"proxy")
                write(att / "camera_trajectory.json", {"trajectory": [{"frame": 0, **pl["shots"][0]["camera"][0]}]})
                return p

            def fake_ev(_v, _p, _pl, folder):
                f0 = folder / "output" / "0000.png"
                f0.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 64)).save(f0)
                return {"sampled_frames": [0], "frame_count": 96, "panels": ["output/0000.png"]}, [f0]

            mv = Movie(root, agent, svc, image_generator=img_gen, poll_interval=0.0)
            with patch("movie.opening_seed.render_seed_frame", return_value=seed), \
                 patch("movie.screen_guidance.screen_guidance", return_value=None), \
                 patch("movie.pipeline.evidence", side_effect=fake_ev), \
                 patch.object(mv, "render_from_photo", side_effect=fake_render_from_photo):
                mv.generate_segment(
                    1,
                    {
                        "duration": 4,
                        "entry_transition": "opening",
                        "prompt": "Hero in yard.",
                        "shots": [{"start_frame": 0, "scene_id": "yard", "description": "Hero stands.", "identity_ids": ["hero"]}],
                        "prepared_opening": {"description": "Portrait at gate.", "cameras": [[{"frame": 0, "position": [0, 1.5, 4], "target": [0, 1, 0], "fov": 45}]]},
                    },
                    root / "segment-01",
                    copy.deepcopy(EMPTY_WORLD),
                    [],
                    transition="opening",
                    prior_frame=None,
                    identities=identities,
                    identity_history={},
                )

            attempt = root / "segment-01" / "attempt-01"
            self.assertEqual(len(gen_calls), 3)
            self.assertEqual(gen_calls[2][1][0], seed)
            self.assertEqual(agent.compare_opening.call_count, 2)
            self.assertEqual(len(submitted_frames), 2)
            self.assertNotEqual(submitted_frames[0][1], submitted_frames[1][1])
            cond = read(attempt / "conditions.json")
            self.assertNotEqual(cond["opening_frame"]["image_recipe"], "existing_image")
            self.assertIsNotNone(cond["opening_frame"]["seed_frame"])
            self.assertEqual(submitted_frames[1][1], (root / cond["opening_frame"]["file"]).read_bytes())
            rejected = attempt / "opening-rejected-1"
            self.assertTrue((rejected / "opening-frame.png").is_file())
            self.assertTrue((rejected / "opening-frame.ark.json").is_file())
            self.assertTrue((rejected / "opening-frame.atlas.json").is_file())
            self.assertTrue((rejected / "opening-frame.png.ark-origin.json").is_file())

    def test_sensitive_reroll_preserves_seed_framing_and_render_from_photo_checks_proxy_alignment(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "story.txt").write_text("Hero in yard.")
            write(root / "progress.json", {"segments": [], "initial_references": [], "video_provider": "ark"})
            world, identities = _make_world_and_identities()

            agent = Mock()
            agent.supports_initial_proxy = True
            prep_template = {
                "duration": 4,
                "prompt": "Hero in yard.",
                "shots": [{"start_frame": 0, "scene_id": "yard", "description": "Hero stands.", "identity_ids": ["hero"],
                           "camera": [{"frame": 0, "position": [0, 1.5, 4], "target": [0, 1, 0], "fov": 45}],
                           "tracks": [{"entity_id": "hero", "action": "Stands.", "keys": [{"frame": 0, "position": [0, 0, 0], "yaw": 0}]}]}],
                "setup": {"scenes": [{"id": "yard", "description": "Yard", "enclosure": None}], "entities": world["entities"], "connections": []},
                "opening_frame": {"description": "Portrait at gate.", "reference_ids": []},
                "references": [],
            }
            agent.prepare.side_effect = lambda *_a, **_kw: copy.deepcopy(prep_template)
            agent.prepare.__name__ = "prepare"
            agent.review.return_value = {
                "observed_cuts": [], "issues": [], "observations": "Good.",
                "scene_updates": [{"scene": {"id": "yard", "description": "Yard", "enclosure": None}, "evidence_frame": 0}],
                "entity_updates": [{"entity": world["entities"][1], "evidence_frame": 0, "state_note": "ok"}],
                "reference_candidates": [
                    {"kind": "identity", "id": "hero", "frame": 0, "bbox": [0.2, 0.1, 0.3, 0.7], "view": "front", "reason": "Hero."}
                ],
            }
            agent.review.__name__ = "review"
            agent.retrieve.return_value = {"opening": [], "video": [], "selected": []}

            svc = Mock()
            svc.submit.side_effect = [
                SensitiveContentError("privacy", content_index=1, provider_code="InputImageSensitiveContentDetected.PrivacyInformation"),
                "task-ok",
            ]
            svc.status.return_value = {"status": "succeeded", "content": {"url": "https://cdn.example/ok.mp4"}}
            svc.download.side_effect = lambda _u, out: out.write_bytes(b"mp4") or out

            img_gen = Mock()
            img_gen.source_name = "ark-seedream"
            img_gen.generate.side_effect = lambda _d, _s, out: Image.new("RGB", (64, 64), "#556677").save(out) or out
            seed = root / "seed.png"
            Image.new("RGB", (64, 64), "#112233").save(seed)

            def fake_render_from_photo(att, _st, pl, _op, **_kw):
                p = att / "proxy.mp4"
                p.write_bytes(b"proxy")
                write(att / "camera_trajectory.json", {"trajectory": [{"frame": 0, **pl["shots"][0]["camera"][0]}]})
                return p

            def fake_ev(_v, _p, _pl, folder):
                f0 = folder / "output" / "0000.png"
                f0.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 64)).save(f0)
                return {"sampled_frames": [0], "frame_count": 96, "panels": ["output/0000.png"]}, [f0]

            mv = Movie(root, agent, svc, image_generator=img_gen, poll_interval=0.0)
            with patch("movie.opening_seed.render_seed_frame", return_value=seed), \
                 patch("movie.screen_guidance.screen_guidance", return_value=None), \
                 patch("movie.pipeline.evidence", side_effect=fake_ev), \
                 patch.object(mv, "render_from_photo", side_effect=fake_render_from_photo):
                mv.generate_segment(
                    1,
                    {
                        "duration": 4,
                        "entry_transition": "opening",
                        "prompt": "Hero in yard.",
                        "shots": [{"start_frame": 0, "scene_id": "yard", "description": "Hero stands.", "identity_ids": ["hero"]}],
                        "prepared_opening": {"description": "Portrait at gate.", "cameras": [[{"frame": 0, "position": [0, 1.5, 4], "target": [0, 1, 0], "fov": 45}]]},
                    },
                    root / "segment-01",
                    copy.deepcopy(EMPTY_WORLD),
                    [],
                    transition="opening",
                    prior_frame=None,
                    identities=identities,
                    identity_history={},
                )
            # Progress has stage_initial_proxy unset, 1-shot seg1 was direct unless stage_initial_proxy=True; test with stage_initial_proxy=True below
            reroll_desc = img_gen.generate.call_args_list[1].args[0]
            self.assertIn("Wider medium-wide cinematic framing", reroll_desc)

            # With seed framing active (Segment 2 / proxy), Wider medium-wide is omitted!
            write(root / "progress.json", {"segments": [], "initial_references": [], "video_provider": "ark", "stage_initial_proxy": True})
            img_gen.generate.reset_mock()
            svc.submit.side_effect = [
                SensitiveContentError("privacy", content_index=1, provider_code="InputImageSensitiveContentDetected.PrivacyInformation"),
                "task-ok-2",
            ]
            mv2 = Movie(root, agent, svc, image_generator=img_gen, poll_interval=0.0)
            with patch("movie.opening_seed.render_seed_frame", return_value=seed), \
                 patch("movie.screen_guidance.screen_guidance", return_value=None), \
                 patch("movie.pipeline.evidence", side_effect=fake_ev), \
                 patch.object(mv2, "render_from_photo", side_effect=fake_render_from_photo):
                mv2.generate_segment(
                    1,
                    {
                        "duration": 4,
                        "entry_transition": "opening",
                        "prompt": "Hero in yard.",
                        "shots": [{"start_frame": 0, "scene_id": "yard", "description": "Hero stands.", "identity_ids": ["hero"]}],
                        "prepared_opening": {"description": "Portrait at gate.", "cameras": [[{"frame": 0, "position": [0, 1.5, 4], "target": [0, 1, 0], "fov": 45}]]},
                    },
                    root / "segment-01-seeded",
                    copy.deepcopy(EMPTY_WORLD),
                    [],
                    transition="opening",
                    prior_frame=None,
                    identities=identities,
                    identity_history={},
                )
            seeded_reroll_desc = img_gen.generate.call_args_list[1].args[0]
            self.assertNotIn("Wider medium-wide cinematic framing", seeded_reroll_desc)
            self.assertIn("strictly preserving Image 1's exact camera viewpoint", seeded_reroll_desc)

            # render_from_photo runs inspect_proxy(..., opening_image=photo) on non-uniform photos
            att_dir = root / "segment-02" / "attempt-01"
            att_dir.mkdir(parents=True)
            photo = _draw_textured_png(att_dir / "opening-frame.png", pattern="rect")
            variant = att_dir / "simulation" / "v1"
            (variant / "simulation").mkdir(parents=True)
            write(variant / "simulation" / "scene.json", {"frames": 24, "shots": []})
            (variant / "proxy.mp4").write_bytes(b"proxy")
            decoded = _draw_textured_png(variant / "0000.png", pattern="rect")
            for n in ("proxy_quality.json", "proxy_manifest.json", "camera_trajectory.json"):
                write(variant / n, {})
            with patch.object(mv2, "fit_guided_opening", return_value=(copy.deepcopy(prep_template), {"frame": 0, "position": [0, 1.5, 4], "target": [0, 1, 0], "fov": 45}, {})), \
                 patch("movie.camera_retarget.retarget_first_shot", side_effect=lambda p, _c, **_kw: copy.deepcopy(p)), \
                 patch("movie.guide_repair.render_verified", return_value=(world, copy.deepcopy(prep_template), variant, decoded, None)), \
                 patch("movie.proxy_quality.inspect_proxy", return_value=[{"passed": False, "start_frame": 0, "end_frame": 24, "flat_frames": 0, "alignment_error": "mismatch"}]) as insp:
                with self.assertRaises(ProxyQualityError):
                    mv2.render_from_photo(
                        att_dir,
                        world,
                        copy.deepcopy(prep_template),
                        {"file": str(photo.relative_to(root)), "entry_transition": "cut", "source": "ark-seedream"},
                    )
            self.assertEqual(insp.call_args.kwargs["opening_image"], photo)


class ReviewPolicyAndRetryEscalationTests(unittest.TestCase):
    def test_review_schema_spatial_review_and_grade_review_retry_kinds(self):
        schema_path = Path(__file__).resolve().parent.parent / "movie" / "schemas" / "review.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        for kind in ("proxy_nonadherence", "cut_mismatch"):
            sample = {
                "observed_cuts": [],
                "issues": [{"frame": 12, "description": "Departed from guide.", "severity": "material", "retry_kind": kind}],
                "observations": "Observed.",
                "scene_updates": [],
                "entity_updates": [],
                "connection_updates": [],
                "reference_candidates": [],
            }
            _validate(sample, schema, str(schema_path))

        # spatial_review mismatch -> proxy_nonadherence; unverifiable -> none
        side = {"face": "profile", "direction": "left", "fact": "Left side."}
        front = {"face": "front", "direction": "center", "fact": "Front."}
        expected = [{"shot": 1, "frame": 12, "quality": "paired"}, {"shot": 2, "frame": 60, "quality": "missing_guide"}]
        applied = spatial_review.apply(
            {"issues": [], "observed_cuts": [48]},
            [{"frame": 12, "guide": side, "film": front, "layout": "matched"}, {"frame": 60, "guide": side, "film": side, "layout": "matched"}],
            expected,
        )
        self.assertEqual([(i["frame"], i["retry_kind"]) for i in applied["issues"]], [(12, "proxy_nonadherence"), (60, "none")])

        # grade_review synthesizes proxy_nonadherence and cut_mismatch even if issues is empty
        grade = grade_review(
            {"observed_cuts": [72], "issues": [], "spatial_alignment": {"status": "mismatch", "checks": [{"frame": 18, "status": "mismatch"}]}},
            {"shots": [{"start_frame": 0}, {"start_frame": 48}]},
        )
        self.assertFalse(grade["pass"])
        self.assertEqual([i["retry_kind"] for i in grade["retry_issues"]], ["proxy_nonadherence", "cut_mismatch"])

    def test_attempt2_ark_escalation_drops_competing_refs_unless_identity_mismatch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "story.txt").write_text("Hero in yard.")
            write(root / "progress.json", {"segments": [], "initial_references": [], "video_provider": "ark"})
            world, identities = _make_world_and_identities()
            ref_img = _draw_textured_png(root / "refs" / "lantern.jpg", pattern="rect")
            refs = [{"id": "ref-lantern", "kind": "identity", "target_id": "lantern", "view": "front", "file": str(ref_img.relative_to(root))}]

            agent = Mock()
            agent.prepare.side_effect = lambda ctx, _imgs: {
                "duration": 4,
                "prompt": "Hero stands in yard.",
                "shots": [{"start_frame": 0, "scene_id": "yard", "description": "Hero stands.", "identity_ids": ["hero", "lantern"],
                           "camera": [{"frame": 0, "position": [0, 1.5, 4], "target": [0, 1, 0], "fov": 45}],
                           "tracks": [
                               {"entity_id": "hero", "action": "Stands.", "keys": [{"frame": 0, "position": [0, 0, 0], "yaw": 0}]},
                               {"entity_id": "lantern", "action": "Rests.", "keys": [{"frame": 0, "position": [0.4, 0.9, 0.1], "yaw": 0}]},
                           ]}],
                "setup": {"scenes": [], "entities": [], "connections": []},
                "opening_frame": {"description": "Wide shot.", "reference_ids": []},
                "references": [{"reference_id": "ref-lantern", "reason": "Keep lantern."}],
            }
            agent.prepare.__name__ = "prepare"
            agent.retrieve.return_value = {
                "opening": [],
                "video": [{"reference_id": "ref-lantern", "reason": "Keep lantern."}],
                "selected": refs,
            }

            review_seq = [
                {
                    "observed_cuts": [],
                    "issues": [{"frame": 12, "severity": "material", "retry_kind": "proxy_nonadherence", "description": "Zoomed in."}],
                    "observations": "Zoomed.",
                    "scene_updates": [],
                    "entity_updates": [],
                    "reference_candidates": [],
                },
                {
                    "observed_cuts": [],
                    "issues": [],
                    "observations": "Matched.",
                    "scene_updates": [],
                    "entity_updates": [],
                    "reference_candidates": [],
                },
            ]
            agent.review.side_effect = review_seq
            agent.review.__name__ = "review"

            svc = Mock()
            svc.submit.side_effect = ["take-1", "take-2"]
            svc.status.return_value = {"status": "succeeded", "content": {"url": "https://cdn.example/v.mp4"}}
            svc.download.side_effect = lambda _u, out: out.write_bytes(b"mp4") or out
            img_gen = Mock()
            img_gen.source_name = "ark-seedream"
            img_gen.generate.side_effect = lambda _d, _s, out: Image.new("RGB", (64, 64), "#556677").save(out) or out
            seed = root / "seed.png"
            Image.new("RGB", (64, 64), "#112233").save(seed)

            mv = Movie(root, agent, svc, image_generator=img_gen, poll_interval=0.0)

            def fake_render(att, _st, pl, _op, **_kw):
                p = att / "proxy.mp4"
                p.write_bytes(b"proxy")
                write(att / "camera_trajectory.json", {"trajectory": [{"frame": 0, **pl["shots"][0]["camera"][0]}]})
                return p

            def fake_ev(_v, _p, _pl, folder):
                f0 = folder / "output" / "0000.png"
                f0.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 64)).save(f0)
                return {"sampled_frames": [0], "frame_count": 96, "panels": ["output/0000.png"]}, [f0]

            with patch("movie.opening_seed.render_seed_frame", return_value=seed), \
                 patch("movie.screen_guidance.screen_guidance", return_value=None), \
                 patch("movie.pipeline.evidence", side_effect=fake_ev), \
                 patch.object(mv, "render_from_photo", side_effect=fake_render):
                accepted = mv.generate_segment(
                    2,
                    {"duration": 4, "entry_transition": "cut", "prompt": "Hero stands.", "shots": [{"start_frame": 0, "scene_id": "yard", "description": "Hero stands.", "identity_ids": ["hero", "lantern"]}]},
                    root / "segment-02",
                    world,
                    refs,
                    transition="cut",
                    prior_frame=None,
                    identities=identities,
                    identity_history={},
                )
            self.assertEqual(accepted["attempt"], 2)
            attempt1_call, attempt2_call = svc.submit.call_args_list
            self.assertEqual([p.name for p in attempt1_call.args[1]], ["lantern.jpg"])
            self.assertEqual(attempt2_call.args[1], [])
            self.assertIn("RETRY CORRECTION", attempt2_call.args[0])

            # When identity_mismatch IS also present, secondary refs are retained
            svc.submit.reset_mock()
            svc.submit.side_effect = ["take-3", "take-4"]
            agent.review.side_effect = [
                {
                    "observed_cuts": [],
                    "issues": [
                        {"frame": 12, "severity": "material", "retry_kind": "proxy_nonadherence", "description": "Zoomed in."},
                        {"frame": 12, "severity": "material", "retry_kind": "identity_mismatch", "description": "Wrong prop look."},
                    ],
                    "observations": "Zoomed and wrong prop.",
                    "scene_updates": [],
                    "entity_updates": [],
                    "reference_candidates": [],
                },
                {
                    "observed_cuts": [],
                    "issues": [],
                    "observations": "Matched.",
                    "scene_updates": [],
                    "entity_updates": [],
                    "reference_candidates": [],
                },
            ]
            with patch("movie.opening_seed.render_seed_frame", return_value=seed), \
                 patch("movie.screen_guidance.screen_guidance", return_value=None), \
                 patch("movie.pipeline.evidence", side_effect=fake_ev), \
                 patch.object(mv, "render_from_photo", side_effect=fake_render):
                mv.generate_segment(
                    2,
                    {"duration": 4, "entry_transition": "cut", "prompt": "Hero stands.", "shots": [{"start_frame": 0, "scene_id": "yard", "description": "Hero stands.", "identity_ids": ["hero", "lantern"]}]},
                    root / "segment-02-id",
                    world,
                    refs,
                    transition="cut",
                    prior_frame=None,
                    identities=identities,
                    identity_history={},
                )
            self.assertEqual([p.name for p in svc.submit.call_args_list[1].args[1]], ["lantern.jpg"])

    def test_continue_proxy_quality_error_resets_opening_and_adds_occluder_hint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "story.txt").write_text("Hero stands.")
            write(root / "progress.json", {"segments": [], "initial_references": [], "video_provider": "ark"})
            world, identities = _make_world_and_identities()
            world["entities"].append({
                "id": "umbrella",
                "scene_id": "yard",
                "label": "Umbrella",
                "kind": "prop",
                "position": [0.0, 0.8, 1.5],
                "size": [0.9, 0.8, 0.9],
                "yaw": 0.0,
                "parts": [
                    {"id": "shaft", "parent_id": None, "shape": "cylinder", "position": [0, 0.3, 0], "rotation": [0, 0, 0], "size": [0.05, 0.6, 0.05]},
                    {"id": "canopy", "parent_id": "shaft", "shape": "dome", "position": [0, 0.35, 0], "rotation": [0, 0, 0], "size": [0.9, 0.3, 0.9]},
                ],
            })
            identities.append({"id": "umbrella", "kind": "prop", "prompt_name": "Umbrella", "appearance": "Black umbrella."})
            prior = root / "segment-01" / "attempt-01" / "frames" / "output" / "0041.png"
            _draw_textured_png(prior, pattern="rect")

            agent = Mock(spec=["retrieve", "prepare", "review"])
            agent.retrieve.return_value = {"opening": [], "video": [], "selected": []}
            agent.prepare.__name__ = "prepare"

            def make_plan(desc, umb_pos):
                return {
                    "duration": 4,
                    "prompt": "Hero stands.",
                    "opening_frame": {"description": desc, "reference_ids": []},
                    "references": [],
                    "setup": {"scenes": [], "entities": [], "connections": []},
                    "shots": [{
                        "start_frame": 0,
                        "scene_id": "yard",
                        "description": "Hero stands.",
                        "identity_ids": ["hero", "umbrella"],
                        "camera": [{"frame": 0, "position": [0.0, 1.4, 3.5], "target": [0.0, 1.1, 0.0], "fov": 44}],
                        "tracks": [
                            {"entity_id": "hero", "action": "Stand", "keys": [{"frame": 0, "position": [0.0, 0.0, 0.0], "yaw": 0.0}]},
                            {"entity_id": "umbrella", "action": "Sweep", "keys": [{"frame": 0, "position": umb_pos, "yaw": 0.0}, {"frame": 24, "position": [1.8, 0.8, 1.5], "yaw": 0.0}]},
                        ],
                    }],
                }

            agent.prepare.side_effect = [
                make_plan("Attempt 1 occluded opening.", [0.0, 0.8, 1.5]),
                make_plan("Attempt 2 unoccluded opening.", [2.5, 0.8, 1.5]),
            ]
            agent.review.return_value = {
                "observed_cuts": [],
                "issues": [],
                "observations": "Matched.",
                "scene_updates": [],
                "entity_updates": [],
                "reference_candidates": [],
            }
            agent.review.__name__ = "review"
            svc = Mock()
            svc.submit.return_value = "take-ok"
            svc.status.return_value = {"status": "succeeded", "content": {"url": "https://cdn.example/v.mp4"}}
            svc.download.side_effect = lambda _u, out: out.write_bytes(b"mp4") or out
            mv = Movie(root, agent, svc, poll_interval=0.0)

            call_idx = 0

            def fake_render(att, st, pl, op, **_kw):
                nonlocal call_idx
                call_idx += 1
                if call_idx == 1:
                    hint = mv._continuation_occluder_hint(pl, st)
                    self.assertIn("umbrella", hint)
                    raise ProxyQualityError("Frame 0 of white guide disagrees with opening frame" + hint)
                p = att / "proxy.mp4"
                p.write_bytes(b"proxy")
                write(att / "camera_trajectory.json", {"trajectory": [{"frame": 0, **pl["shots"][0]["camera"][0]}]})
                return p

            def fake_ev(_v, _p, _pl, folder):
                f0 = folder / "output" / "0000.png"
                f0.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 64)).save(f0)
                return {"sampled_frames": [0], "frame_count": 96, "panels": ["output/0000.png"]}, [f0]

            with patch("movie.screen_guidance.screen_guidance", return_value=None), \
                 patch("movie.pipeline.evidence", side_effect=fake_ev), \
                 patch.object(mv, "render_from_photo", side_effect=fake_render):
                mv.generate_segment(
                    2,
                    {"duration": 4, "entry_transition": "continue", "prompt": "Hero stands.", "shots": [{"start_frame": 0, "scene_id": "yard", "description": "Hero stands.", "identity_ids": ["hero", "umbrella"]}]},
                    root / "segment-02",
                    world,
                    [],
                    transition="continue",
                    prior_frame=prior,
                    identities=identities,
                    identity_history={},
                )
            self.assertEqual(call_idx, 2)
            saved_open = read(root / "segment-02" / "attempt-01" / "opening-source.json")
            self.assertEqual(saved_open["description"], "Attempt 2 unoccluded opening.")

    def test_sensitive_content_error_on_raw_continuation_synthesizes_seedream_still(self):
        from movie.pipeline import SensitiveContentError

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "story.txt").write_text("Hero stands.")
            write(root / "progress.json", {"segments": [], "initial_references": [], "video_provider": "ark"})
            world, identities = _make_world_and_identities()
            raw_prior = root / "segment-01" / "attempt-01" / "frames" / "output" / "0029.png"
            _draw_textured_png(raw_prior, pattern="rect")
            raw_person_ref = root / "refs" / "seg1-person.jpg"
            _draw_textured_png(raw_person_ref, pattern="poly")
            refs = [{"id": "ref-hero", "kind": "identity", "target_id": "hero", "view": "front", "file": "refs/seg1-person.jpg"}]

            agent = Mock(spec=["retrieve", "prepare", "review"])
            agent.retrieve.return_value = {"opening": [], "video": [], "selected": refs}
            agent.prepare.return_value = {
                "duration": 4,
                "prompt": "Hero stands.",
                "opening_frame": {"description": "Hero stands in yard.", "reference_ids": ["ref-hero"]},
                "references": [],
                "setup": {"scenes": [], "entities": [], "connections": []},
                "shots": [{
                    "start_frame": 0,
                    "scene_id": "yard",
                    "description": "Hero stands.",
                    "identity_ids": ["hero"],
                    "camera": [{"frame": 0, "position": [0.0, 1.4, 3.5], "target": [0.0, 1.0, 0.0], "fov": 44}],
                    "tracks": [{"entity_id": "hero", "action": "Stand", "keys": [{"frame": 0, "position": [0.0, 0.0, 0.0], "yaw": 0.0}]}],
                }],
            }
            agent.review.return_value = {
                "observed_cuts": [],
                "issues": [],
                "observations": "Matched.",
                "scene_updates": [],
                "entity_updates": [],
                "reference_candidates": [],
            }
            agent.review.__name__ = "review"

            svc = Mock()
            svc.submit.side_effect = [
                SensitiveContentError("HTTP 400 PrivacyInformation on 'content[1]'", content_index=1),
                "take-recovered",
            ]
            svc.status.return_value = {"status": "succeeded", "content": {"url": "https://cdn.example/v.mp4"}}
            svc.download.side_effect = lambda _u, out: out.write_bytes(b"mp4") or out
            img_gen = Mock()
            img_gen.source_name = "ark-seedream"
            img_gen.generate.side_effect = lambda _d, _s, out: _draw_textured_png(out, pattern="rect")
            seed = root / "seed.png"
            _draw_textured_png(seed, pattern="rect")
            mv = Movie(root, agent, svc, image_generator=img_gen, poll_interval=0.0)

            def fake_render(att, _st, pl, op, **_kw):
                p = att / "proxy.mp4"
                p.write_bytes(b"proxy")
                write(att / "camera_trajectory.json", {"trajectory": [{"frame": 0, **pl["shots"][0]["camera"][0]}]})
                return p

            def fake_ev(_v, _p, _pl, folder):
                f0 = folder / "output" / "0000.png"
                f0.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 64)).save(f0)
                return {"sampled_frames": [0], "frame_count": 96, "panels": ["output/0000.png"]}, [f0]

            with patch("movie.opening_seed.render_seed_frame", return_value=seed), \
                 patch("movie.screen_guidance.screen_guidance", return_value=None), \
                 patch("movie.pipeline.evidence", side_effect=fake_ev), \
                 patch.object(mv, "render_from_photo", side_effect=fake_render):
                accepted = mv.generate_segment(
                    2,
                    {"duration": 4, "entry_transition": "continue", "prompt": "Hero stands.", "shots": [{"start_frame": 0, "scene_id": "yard", "description": "Hero stands.", "identity_ids": ["hero"]}]},
                    root / "segment-02",
                    world,
                    refs,
                    transition="continue",
                    prior_frame=raw_prior,
                    identities=identities,
                    identity_history={},
                )
            self.assertEqual(accepted["attempt"], 1)
            self.assertEqual(img_gen.generate.call_count, 1)
            gen_desc, gen_sources, _ = img_gen.generate.call_args.args
            self.assertEqual(gen_sources, [seed])
            self.assertIn("Stylized fictional film characters", gen_desc)
            saved_open = read(root / "segment-02" / "attempt-01" / "opening-source.json")
            self.assertEqual(saved_open["source"], "ark-seedream")
            self.assertTrue(saved_open["synthetic_continuation"])

    def test_accepted_retains_observed_camera_plan_and_populates_reference_cameras(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "story.txt").write_text("Hero stands.")
            write(root / "progress.json", {"segments": [], "initial_references": [], "video_provider": "ark"})
            world, identities = _make_world_and_identities()
            mv = Movie(root, Mock(), Mock(), poll_interval=0.0)
            obs_cam = {"position": [0.1, 1.2, 3.6], "target": [0.0, 0.9, 0.0], "fov": 36.0}
            obs_plan = {
                "duration": 4,
                "frame_count": 96,
                "shots": [{"start_frame": 0, "scene_id": "yard", "description": "Observed shot", "tracks": [], "camera": [{"frame": 0, **obs_cam}]}],
            }
            seg1_dir = root / "segment-01"
            (seg1_dir / "attempt-01").mkdir(parents=True)
            v1 = seg1_dir / "attempt-01" / "video.mp4"
            v1.write_bytes(b"mp4")
            acc = mv.accepted(
                seg1_dir,
                {
                    "attempt": 1,
                    "video": v1,
                    "candidate": world,
                    "people": [],
                    "props": [],
                    "plan": {"duration": 4, "shots": [{"start_frame": 0, "scene_id": "yard", "description": "Hero stands.", "identity_ids": ["hero"]}]},
                    "grade": {"pass": True, "retry_issues": []},
                    "review": {
                        "entity_updates": [],
                        "reference_candidates": [],
                        "observations": "Ok.",
                        "observed_camera_plan": obs_plan,
                    },
                },
                [],
                identities=identities,
            )
            write(seg1_dir / "accepted.json", acc)
            self.assertEqual(acc["observed_camera_plan"], obs_plan)

            agent = Mock(spec=["retrieve", "prepare", "review"])
            agent.retrieve.return_value = {"opening": [], "video": [], "selected": []}
            seen_ctx = {}

            def fake_prepare(ctx, _imgs=()):
                seen_ctx.update(ctx)
                return {
                    "duration": 4,
                    "prompt": "Hero stands.",
                    "opening_frame": {"description": "Hero stands.", "reference_ids": []},
                    "references": [],
                    "setup": {"scenes": [], "entities": [], "connections": []},
                    "shots": [{
                        "start_frame": 0,
                        "scene_id": "yard",
                        "description": "Hero stands.",
                        "identity_ids": ["hero"],
                        "camera": [{"frame": 0, "position": [0.0, 1.5, 4.0], "target": [0.0, 1.0, 0.0], "fov": 45.0}],
                        "tracks": [{"entity_id": "hero", "action": "Stand", "keys": [{"frame": 0, "position": [0.0, 0.0, 0.0], "yaw": 0.0}]}],
                    }],
                }

            agent.prepare.side_effect = fake_prepare
            agent.review.return_value = {
                "observed_cuts": [],
                "issues": [],
                "observations": "Matched.",
                "scene_updates": [],
                "entity_updates": [],
                "reference_candidates": [],
            }
            agent.review.__name__ = "review"
            svc = Mock()
            svc.submit.return_value = "take-2"
            svc.status.return_value = {"status": "succeeded", "content": {"url": "https://cdn.example/v.mp4"}}
            svc.download.side_effect = lambda _u, out: out.write_bytes(b"mp4") or out
            img_gen = Mock()
            img_gen.source_name = "ark-seedream"
            img_gen.generate.side_effect = lambda _d, _s, out: _draw_textured_png(out, pattern="rect")
            seed = root / "seed.png"
            _draw_textured_png(seed, pattern="rect")
            mv2 = Movie(root, agent, svc, image_generator=img_gen, poll_interval=0.0)

            def fake_render(att, _st, pl, _op, **_kw):
                p = att / "proxy.mp4"
                p.write_bytes(b"proxy")
                write(att / "camera_trajectory.json", {"trajectory": [{"frame": 0, **pl["shots"][0]["camera"][0]}]})
                return p

            def fake_ev(_v, _p, _pl, folder):
                f0 = folder / "output" / "0000.png"
                f0.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 64)).save(f0)
                return {"sampled_frames": [0], "frame_count": 96, "panels": ["output/0000.png"]}, [f0]

            with patch("movie.opening_seed.render_seed_frame", return_value=seed), \
                 patch("movie.screen_guidance.screen_guidance", return_value=None), \
                 patch("movie.pipeline.evidence", side_effect=fake_ev), \
                 patch.object(mv2, "render_from_photo", side_effect=fake_render):
                mv2.generate_segment(
                    2,
                    {"duration": 4, "entry_transition": "cut", "prompt": "Hero stands.", "shots": [{"start_frame": 0, "scene_id": "yard", "description": "Hero stands.", "identity_ids": ["hero"]}]},
                    root / "segment-02",
                    world,
                    [],
                    transition="cut",
                    prior_frame=None,
                    identities=identities,
                    identity_history={},
                )
            self.assertEqual(seen_ctx["reference_cameras"]["segment_01"], obs_cam)


if __name__ == "__main__":
    unittest.main()
