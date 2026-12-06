from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from movie.proxy_quality import ProxyQualityError
from movie.media import ffmpeg
from movie.pipeline import (InvalidModelData, Movie, UnusableVideo, compile_prompt, grade_review,
                            normalize_prep, overlay, read, review_plan, valid_review, write)


def shot(frame, scene):
    return {"start_frame": frame, "scene_id": scene, "description": f"Show {scene}."}


def music_box(parts, scene="shop"):
    def part(name, parent):
        return {"id": name, "parent_id": parent, "shape": "box", "position": [0, 0, 0],
                "rotation": [0, 0, 0], "size": [0.1, 0.1, 0.1]}

    return {"id": "music_box", "scene_id": scene, "label": "brass music box", "kind": "prop",
            "position": [0, 1, 0], "yaw": 0, "size": [0.2, 0.1, 0.15],
            "parts": [part(name, None if name == "body" else "body") for name in parts]}


def architecture(name, scene):
    return {**music_box(["body"], scene), "id": name, "label": name, "kind": "architecture",
            "position": [0, 0, 0], "size": [1, 2, 1]}


class FakeAgent:
    def __init__(self):
        self.preparations = []
        self.reviews = []
        self.second_transition = "continue"

    def compare_opening(self, guide, candidate, anchors):
        from movie.opening_alignment import CHECKS
        return {"checks": dict.fromkeys(CHECKS, "match"), "evidence": "Aligned", "fix": "",
                "anchors": [{"id": row["id"], "guide_box": [20, 25, 65, 70], "image_box": [20, 25, 65, 70]}
                            for row in (anchors or [{"id": "landmark"}])]}

    def plan(self, story):
        identity = {"id": "music_box", "kind": "prop", "prompt_name": "Fern music box",
                    "color": "#23A58B", "appearance": "Worn brass corners and a green enamel lid."}
        plan = {"title": "Rain", "identities": [identity], "segments": [
            {"duration": 4, "entry_transition": "opening", "prompt": "Establish the box.",
             "shots": [shot(0, "shop"), shot(48, "shop")]},
            {"duration": 4, "entry_transition": self.second_transition, "prompt": "Carry the box outside.",
             "shots": [shot(0, "shop"), shot(54, "hall")]},
        ]}
        for segment in plan["segments"]:
            for item in segment["shots"]:
                item["identity_ids"] = [identity["id"]]
        return plan

    def prepare(self, context, images):
        self.preparations.append((context, images))
        source = context["segment"]
        shots = [{**original, "tracks": [], "camera": [
            {"frame": original["start_frame"], "position": [3, 2, 3], "target": [0, 1, 0], "fov": 40},
        ]} for original in source["shots"]]
        prompt = source["prompt"]
        setup = {"scenes": [], "entities": [], "connections": []}
        if not context["initial"]:
            floor, ceiling, *walls = ({"entity_id": name, "part_id": "body"} for name in
                                      ("shop_floor", "shop_ceiling", "shop_north", "shop_east",
                                       "shop_south", "shop_west"))
            setup["scenes"] = [{"id": "hall", "description": "New exterior view.", "enclosure": None},
                               {"id": "shop", "description": "Enclosed watch shop.",
                                "enclosure": {"floor": [floor], "ceiling": [ceiling],
                                              "walls": [[wall] for wall in walls]}}]
            setup["entities"] = [architecture("hall_floor", "hall"), *(
                architecture(ref["entity_id"], "shop") for ref in (floor, ceiling, *walls))]
            setup["connections"] = [{"id": "shop_door", "from_scene": "shop", "to_scene": "hall",
                                     "kind": "passage", "position": [0, 0, 0], "anchor_entity_id": "doorway",
                                     "description": "A shared doorway leads to the hall."}]
            for item in shots:
                item["tracks"] = [{"entity_id": "music_box", "action": "Hold the box.", "keys": [
                    {"frame": item["start_frame"], "position": [0, 1, 0], "yaw": 0},
                ]}]
        if "review" in context:
            prompt = "Revised framing and careful winding."
            shots[0]["tracks"][0]["action"] = "Pinch the key."
        available = context["reference_candidates"]
        return {"duration": source["duration"], "prompt": prompt, "shots": shots, "setup": setup,
                "opening_frame": {"description": f"Still at frame zero. {prompt}",
                                  "reference_ids": [ref["id"] for ref in available[:1]]},
                "references": [{"reference_id": ref["id"], "reason": "Keep the established appearance."}
                               for ref in available]}

    def review(self, context, images):
        self.reviews.append((context, images))
        attempt = len(self.reviews)
        scene = "shop" if attempt == 1 else "hall"
        detail = ["cracked lid", "stone arch", "brick column"][attempt - 1]
        prop = music_box(["body", "lid", "crack" if attempt == 1 else "hinge"], scene)
        review = {
            "observed_cuts": [[67], [70], [72]][attempt - 1],
            "issues": [{
                "frame": 0, "severity": "material", "retry_kind": "major_disorder",
                "description": "The established shop abruptly becomes an unrelated highway.",
            }],
            "observations": detail,
            "scene_updates": [{"scene": {"id": scene, "description": detail}, "evidence_frame": 0}],
            "entity_updates": [{"entity": prop, "evidence_frame": 0, "state_note": detail}],
            "reference_candidates": [
                {"kind": "scene", "id": scene, "frame": 0, "bbox": None, "view": "front", "reason": detail},
                {"kind": "identity", "id": "music_box", "frame": 0,
                 "bbox": [0.25, 0.25, 0.5, 0.5], "view": "front", "reason": detail},
            ] if attempt == 1 else [],
        }
        if attempt == 1:
            review["entity_updates"].append({"entity": architecture("doorway", "shop"),
                                             "evidence_frame": 0, "state_note": "The shop entrance."})
        return review


class CharacterAgent(FakeAgent):
    def __init__(self):
        super().__init__()
        self.second_transition = "cut"

    def prepare(self, context, images):
        plan = super().prepare(context, images)
        if not context["initial"]:
            plan["shots"][1]["tracks"].append({
                "entity_id": "zhou", "action": "Walks past the pillars, then shakes her head gently.",
                "keys": [{"frame": 54, "position": [0, 0, 0], "yaw": 0},
                         {"frame": 85, "position": [1, 0, 0], "yaw": 0}],
            })
        return plan

    def review(self, context, images):
        review = super().review(context, images)
        initial = len(self.reviews) == 1
        zhou = {
            **music_box(["body", "head"], "shop" if initial else "hall"),
            "id": "zhou", "kind": "person",
            "label": "Zhou Ning" if initial else "The new watchmaker",
            "size": [0.6, 1.70, 0.4],
        }
        review["entity_updates"].append({"entity": zhou, "evidence_frame": 0, "state_note": "Carries the box."})
        if initial:
            mo = {
                **music_box(["body", "head"]),
                "id": "mo", "kind": "person", "label": "Watchmaker Mo",
                "size": [0.6, 1.65, 0.4],
            }
            review["entity_updates"].append({"entity": mo, "evidence_frame": 0, "state_note": "Stands behind the counter."})
            for entity_id, x in (("zhou", 0.16), ("mo", 0.60)):
                review["reference_candidates"].append({
                    "kind": "identity", "id": entity_id, "frame": 0,
                    "bbox": [x, 0.1, 0.25, 0.7], "view": "front", "reason": "Clear view of the person.",
                })
        return review


def render_stub(world, plan, attempt):
    (attempt / "simulation").mkdir(exist_ok=True)
    proxy = attempt / "proxy.mp4"
    camera = plan["shots"][0]["camera"][0]
    write(attempt / "camera_trajectory.json", {"trajectory": [{"frame": 0, **camera}]})
    write(attempt / "proxy_manifest.json", {"frames": 1})
    write(attempt / "proxy_quality.json", {"passed": True})
    ffmpeg("-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=96x54:rate=24",
           "-frames:v", "1", "-pix_fmt", "yuv420p", proxy)
    return proxy


def evidence_stub(video, proxy, plan, folder):
    frame = folder / "output" / "0000.png"
    frame.parent.mkdir(parents=True)
    Image.new("RGB", (512, 288), "#b88b45").save(frame)
    count = plan["duration"] * 24
    tail_color = "#47009d" if video.read_text(encoding="utf-8") == "take-1" else "#143aa4"
    Image.new("RGB", (512, 288), tail_color).save(frame.with_name(f"{count - 1:04d}.png"))
    return {"sampled_frames": [0, count - 1], "frame_count": count,
            "panels": ["output/0000.png"]}, [frame]


def download_stub(url, output):
    output.write_text(url.rsplit("/", 1)[-1], encoding="utf-8")
    return output


def image_stub(description, sources, output):
    Image.new("RGB", (512, 288), "#3e8c27").save(output)
    return output


def join_stub(clips, output):
    output.write_bytes(b"\n".join(clip.read_bytes() for clip in clips))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        (self.directory / "story.txt").write_text("A watchmaker carries a music box outside.", encoding="utf-8")
        write(self.directory / "progress.json", {"segments": [], "initial_references": []})
        self.agent = FakeAgent()
        def fit(agent, world, plan, photo, folder):
            self.assertTrue(photo.is_file())
            camera = dict(plan["shots"][0]["camera"][0])
            return camera, {"camera": camera, "opening_image": str(photo)}
        fit_patch = patch("movie.opening_camera.fit_opening_camera", side_effect=fit)
        self.fit = fit_patch.start()
        self.addCleanup(fit_patch.stop)

        def seed_still(world, plan, folder):
            path = folder / "opening-seed" / "fixture" / "frame-0000.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (96, 54), "#b4008c").save(path)
            return path
        seed_patch = patch("movie.opening_seed.render_seed_frame", side_effect=seed_still)
        self.seed = seed_patch.start()
        self.addCleanup(seed_patch.stop)
        self.service = Mock()
        self.service.submit.side_effect = ["take-1", "take-2", "take-3"]
        self.service.status.side_effect = lambda task_id: {
            "status": "succeeded", "content": {"url": f"https://example.test/{task_id}"},
        }
        self.service.download.side_effect = download_stub
        self.image_generator = Mock()
        self.image_generator.generate.side_effect = image_stub

    def runner(self):
        return Movie(self.directory, self.agent, self.service, image_generator=self.image_generator)

    def test_opening_review_defers_passage_until_both_regions_are_modeled(self):
        doorway = architecture("doorway", "shop")
        observed_passage = {"id": "shop_door", "from_scene": "shop", "to_scene": "hall",
                            "kind": "passage", "position": [0, 0, 0],
                            "anchor_entity_id": "doorway", "description": "The shared doorway."}
        deferred_passage = {**observed_passage, "id": "garden_door", "to_scene": "garden"}
        plan = {"duration": 4, "shots": [shot(0, "shop"), shot(48, "hall")]}
        review = {
            "observed_cuts": [48], "reference_candidates": [],
            "scene_updates": [{"scene": {"id": scene, "description": scene, "enclosure": None},
                               "evidence_frame": frame} for scene, frame in (("shop", 0), ("hall", 48))],
            "entity_updates": [{"entity": doorway, "evidence_frame": 0}],
            "connection_updates": [{"connection": passage, "evidence_frame": 0}
                                   for passage in (observed_passage, deferred_passage)],
        }

        world = valid_review(review, [0, 48], {"scenes": [], "entities": []}, plan)

        self.assertEqual(world["entities"], [doorway])
        self.assertEqual(world["connections"], [observed_passage])
        with self.assertRaisesRegex(InvalidModelData, "distinct existing scene endpoints"):
            valid_review(review, [0, 48], world, plan, connected=True)

    def test_ordinary_errors_are_recorded_without_triggering_retry(self):
        plan = {"shots": [shot(0, "shop"), shot(48, "hall")]}
        review = {
            "observed_cuts": [54],
            "issues": [
                {"frame": 2, "severity": "material", "retry_kind": "none", "description": "Wrong camera angle."},
                {"frame": 3, "severity": "minor", "retry_kind": "none", "description": "Finger movement differs."},
                {"frame": 4, "severity": "material", "description": "Legacy style issue."},
            ],
        }
        grade = grade_review(review, plan)
        self.assertFalse(grade["pass"])
        self.assertEqual(grade["cut_errors"][0]["error_seconds"], 6 / 24)
        self.assertEqual(grade["retry_issues"], [])

        bad_cut_review = {**review, "observed_cuts": [70]}
        bad_grade = grade_review(bad_cut_review, plan)
        self.assertFalse(bad_grade["pass"])
        self.assertEqual(bad_grade["cut_errors"][0]["error_seconds"], 22 / 24)
        self.assertEqual([i["retry_kind"] for i in bad_grade["retry_issues"]], ["cut_mismatch"])

    def test_review_preserves_root_motion_parts_and_new_staged_geometry(self):
        scene = {"id": "shop", "description": "shop", "enclosure": None}
        box = music_box(["body", "lid"])
        world = overlay({"scenes": [], "entities": []}, {"scenes": [scene], "entities": [box]})
        candidate = {**box, "position": [1, 2, 3], "parts": []}
        desk = architecture("desk", "shop")
        staging = overlay(world, {"scenes": [], "entities": [candidate, desk]})
        timeline = {"duration": 4, "shots": [shot(0, "shop")], "prompt": "Move the box."}
        plan = review_plan(timeline, world, staging)
        self.assertEqual([e["parts"] for e in plan["setup"]["entities"]], [[], desk["parts"]])
        self.assertEqual(overlay(world, plan["setup"]), staging)
        review = {"scene_updates": [], "observed_cuts": [], "reference_candidates": [],
                  "entity_updates": [{"entity": candidate, "evidence_frame": 23, "state_note": "Moved."}]}
        observed = valid_review(review, [23], world, plan)
        self.assertEqual(len(observed["entities"]), 1)
        self.assertEqual(observed["entities"][0]["position"], [1, 2, 3])
        self.assertEqual(observed["entities"][0]["parts"], box["parts"])
        changed_lid = {**box["parts"][1], "rotation": [0.7, 0, 0]}
        review["entity_updates"][0]["entity"] = {**candidate, "parts": [changed_lid]}
        refined = valid_review(review, [23], world, plan)
        self.assertEqual(refined["entities"][0]["parts"], [box["parts"][0], changed_lid])
        self.assertEqual(review_plan(timeline, world, refined)["setup"]["entities"][0]["parts"], [changed_lid])

    def test_retry_requires_a_material_critical_issue(self):
        plan = {"shots": [shot(0, "shop")]}
        for kind in ("major_disorder", "identity_mismatch", "world_distortion", "major_collision"):
            with self.subTest(kind=kind):
                issue = {"frame": 4, "severity": "material", "retry_kind": kind, "description": "Clear severe failure."}
                review = {"observed_cuts": [], "issues": [issue, {**issue, "severity": "minor"}]}
                self.assertEqual(grade_review(review, plan)["retry_issues"], [issue])

    def test_library_agent_controls_each_attempt_and_resume_reuses_accepted_plans(self):
        def select(source, refs, segment, world, identities, cache, *, transition, purpose, repair):
            picked = [ref for ref in refs if ref["kind"] == "identity"][:1]
            return {"selected": picked, "opening": [],
                    "video": [{"reference_id": r["id"], "reason": "Visible subject"} for r in picked]}
        self.agent.retrieve = Mock(side_effect=select)
        with patch("movie.pipeline.render_proxy", side_effect=render_stub), \
             patch("movie.pipeline.evidence", side_effect=evidence_stub), \
             patch("movie.pipeline.join", side_effect=join_stub):
            self.runner().run()
            self.runner().run()
        self.assertEqual(self.agent.retrieve.call_count, 3)
        self.assertIsNotNone(self.agent.retrieve.call_args.kwargs["repair"])
        for number in (1, 2):
            plan = read(self.directory / "segment-02" / f"attempt-{number:02d}" / "plan.json")
            self.assertEqual(plan["opening_frame"]["reference_ids"], [])
            self.assertEqual([r["reason"] for r in plan["references"]], ["Visible subject"])
        ctx, panels = self.agent.preparations[1]
        self.assertEqual(len(ctx["reference_candidates"]), 1)
        self.assertEqual(ctx["previous_end_frame_attachment"], len(panels))
        self.assertEqual(ctx["reference_candidates"][0]["tile"], 1)

    def test_bootstrap_uses_first_take_and_only_later_segments_retry(self):
        with patch("movie.pipeline.render_proxy", side_effect=render_stub), \
             patch("movie.pipeline.evidence", side_effect=evidence_stub), \
             patch("movie.pipeline.join", side_effect=join_stub):
            film = self.runner().run()
            self.assertEqual(film.read_text(encoding="utf-8"), "take-1\ntake-3")
            self.runner().run()

        requests = self.service.submit.call_args_list
        initial, next_segment, retry = [call.args for call in requests]
        self.assertIsNone(initial[2])
        self.assertEqual(initial[1], [])
        self.assertNotIn("<Video 1>", initial[0])
        self.assertNotIn("white model", initial[0])
        self.assertIn("Worn brass corners and a green enamel lid.", initial[0])
        self.assertIn("At 00:02.000, hard cut", initial[0])
        self.assertIn("Revised framing", retry[0])
        self.assertIn("At 00:02.250, hard cut", retry[0])
        self.assertIn("Pinch the key", retry[0])
        self.assertTrue(next_segment[2].is_file())
        self.assertTrue(retry[2].is_file())
        self.assertFalse((retry[2].parent / "simulation").exists())
        self.assertEqual([image.name for image in next_segment[1]],
                         ["segment-01-a1-01.jpg", "segment-01-a1-02.jpg"])
        self.assertIn("<Picture 1>", next_segment[0])
        self.assertIn("<Picture 2>", next_segment[0])
        self.assertIn("<Picture 3>", next_segment[0])
        self.assertIn("At 00:02.250, hard cut", next_segment[0])
        self.image_generator.generate.assert_called_once()
        self.seed.assert_not_called()  # A continuation freezes the accepted last frame.
        for request, color in zip(requests, ((62, 140, 39), (71, 0, 157), (71, 0, 157))):
            with Image.open(request.kwargs["first_frame"]) as opening:
                self.assertEqual(opening.convert("RGB").getpixel((0, 0)), color)
        for prompt in (next_segment[0], retry[0]):
            appearance, motion, _ = prompt.split("\n\n", 2)
            self.assertTrue(appearance.startswith("Use <Picture 1> as the finished look throughout the clip"))
            self.assertIn("Keep markings attached to their physical surfaces", appearance)
            self.assertIn("Use the numbered library images", appearance)
            self.assertIn("<Video 1> sets the world-space positions, the action and the camera at each instant", motion)
            self.assertIn("body facing, viewing side, depth order and crop", motion)
            self.assertIn("Keep fixed landmarks anchored and keep each moving subject on its timed path", motion)
            self.assertIn("with all subjects and objects placed as shown in <Video 1>", prompt)
            self.assertIn("for the appearance and materials of the landmarks", prompt)
            self.assertNotIn("rough guide", prompt)
            self.assertIn("Keep the specified hard-cut timestamps", motion)
            self.assertIn("Use that color to identify the prop, then render its intended materials", prompt)
            self.assertIn("Fern music box is the #23A58B prop in <Video 1> in [Shot 1], [Shot 2]", prompt)
            self.assertIn("Use <Picture 3> (reference image 3) for the appearance of Fern music box.", prompt)
            self.assertNotIn("cuboid", prompt.lower())

        self.assertEqual(len(self.agent.reviews), 3)
        first_context, _ = self.agent.preparations[0]
        self.assertEqual(first_context["world"]["entities"], [])
        [registered] = first_context["appearance_library"]
        self.assertEqual(registered["kind"], "prop")
        self.assertEqual(registered["appearance_reference_ids"], [])
        self.assertIn(registered["appearance"], self.image_generator.generate.call_args.args[0])
        next_context, next_catalogue = self.agent.preparations[1]
        self.assertNotIn("review", next_context)
        self.assertEqual(next_context["world"]["scenes"][0]["description"], "cracked lid")
        self.assertEqual([part["id"] for part in next_context["world"]["entities"][0]["parts"]],
                         ["body", "lid", "crack"])
        self.assertTrue(next_catalogue[0].is_file())
        retry_context, _ = self.agent.preparations[2]
        self.assertEqual(retry_context["review"]["observations"], "stone arch")

        bootstrap = self.directory / "segment-01"
        accepted_first = read(bootstrap / "accepted.json")
        self.assertEqual(accepted_first["attempt"], 1)
        self.assertFalse(accepted_first["grade"]["pass"])
        self.assertFalse((bootstrap / "attempt-02").exists())
        accepted = read(self.directory / "segment-02" / "accepted.json")
        self.assertEqual(accepted["attempt"], 2)
        self.assertFalse(accepted["grade"]["pass"])
        self.assertEqual(accepted["grade"]["cut_errors"][0]["error_seconds"], 0.75)
        self.assertFalse((self.directory / "segment-02" / "attempt-03").exists())
        [prop] = read(self.directory / "people.json")
        self.assertEqual(prop["color"], "#23A58B")
        self.assertEqual(prop["appearance_refs"][0]["target_id"], "music_box")
        self.assertEqual({item["scene_id"] for item in prop["dynamic_scenes"]}, {"shop", "hall"})
        self.assertNotIn("prompt_name", accepted["world"]["entities"][0])
        self.assertNotIn("color", accepted["world"]["entities"][0])
        app_db = read(self.directory / "appearance.json")
        self.assertEqual(app_db["identities"]["music_box"]["prompt_name"], "Fern music box")
        self.assertEqual(app_db["identities"]["music_box"]["identity_color"], "#23A58B")
        [passage] = accepted["world"]["connections"]
        self.assertEqual(passage["anchor_entity_id"], "doorway")
        self.assertIn("Connected rooms and exterior areas share one physical set", next_segment[0])
        self.assertIn("Treat the interior as an enclosed volume", next_segment[0])

        prepared = read(self.directory / "segment-02" / "attempt-01" / "plan.json")
        prepared["shots"][1]["tracks"] = []
        story = read(self.directory / "plan.json")
        with self.assertRaisesRegex(InvalidModelData, "Shot 2 needs multipart geometry.*music_box"):
            normalize_prep(prepared, story["segments"][1], accepted_first["world"],
                           accepted_first["references"], False, identities=story["identities"])
        prepared["setup"]["scenes"][1]["enclosure"]["ceiling"] = []
        with self.assertRaisesRegex(InvalidModelData, "Interior shop needs a floor, ceiling"):
            normalize_prep(prepared, story["segments"][1], accepted_first["world"],
                           accepted_first["references"], False, identities=story["identities"], connected=True)
        prepared["setup"]["connections"] = []
        with self.assertRaisesRegex(InvalidModelData, "Connect these regions"):
            normalize_prep(prepared, story["segments"][1], accepted_first["world"],
                           accepted_first["references"], False, identities=story["identities"], connected=True)

    def test_unplayable_first_segment_has_no_retry(self):
        seed = self.directory / "shop-seed.jpg"
        Image.new("RGB", (512, 288), "#285068").save(seed)
        write(self.directory / "progress.json", {"segments": [], "initial_references": [
            {"id": "seed-shop", "kind": "scene", "file": seed.name, "target_id": "shop",
             "view": "front", "reason": "Establish the watchmaker's shop."}
        ]})
        with patch("movie.pipeline.evidence", side_effect=RuntimeError("invalid video")):
            with self.assertRaisesRegex(UnusableVideo, "invalid video"):
                self.runner().run()

        self.service.submit.assert_called_once()
        [prop] = read(self.directory / "people.json")
        self.assertEqual(prop["prompt_name"], "Fern music box")
        self.assertEqual(prop["appearance_refs"], [])
        self.assertEqual(self.service.submit.call_args.args[1], [])
        self.assertEqual(list(self.image_generator.generate.call_args.args[1]), [seed.resolve()])
        self.assertFalse((self.directory / "segment-01" / "attempt-02").exists())

    def test_cut_synthesizes_opening_image_using_selected_library_sources(self):
        self.agent.second_transition = "cut"
        with patch("movie.pipeline.render_proxy", side_effect=render_stub), \
             patch("movie.pipeline.evidence", side_effect=evidence_stub), \
             patch("movie.pipeline.join", side_effect=join_stub):
            self.runner().run()

        syntheses = self.image_generator.generate.call_args_list
        self.assertEqual(len(syntheses), 3)
        self.assertEqual(list(syntheses[0].args[1]), [])
        for request, synthesis in zip(self.service.submit.call_args_list[1:], syntheses[1:]):
            self.assertEqual([image.name for image in synthesis.args[1]], ["frame-0000.png", "segment-01-a1-01.jpg"])
            self.assertTrue(synthesis.args[1][0].is_file())
            self.assertIn("Image 2 supplies", synthesis.args[0])
            self.assertNotIn(synthesis.args[1][0], request.args[1])
            receipt = read(synthesis.args[2].parent / "opening-source.json")
            self.assertEqual(receipt["seed_frame"], receipt["image_sources"][0])
            self.assertEqual(len(request.args[1]), 2)
            self.assertEqual(synthesis.args[2], request.kwargs["first_frame"])

    def test_people_keep_distinct_visual_identities_and_scene_history(self):
        self.agent = CharacterAgent()
        with patch("movie.pipeline.render_proxy", side_effect=render_stub), \
             patch("movie.pipeline.evidence", side_effect=evidence_stub), \
             patch("movie.pipeline.join", side_effect=join_stub):
            self.runner().run()
            self.runner().run()

        people = {person["id"]: person for person in read(self.directory / "people.json") if person["kind"] == "person"}
        self.assertEqual(set(people), {"zhou", "mo"})
        zhou, mo = people["zhou"], people["mo"]
        self.assertEqual(zhou["prompt_name"], "Zhou Ning")
        self.assertRegex(zhou["color"], r"^#[0-9a-fA-F]{6}$")
        self.assertEqual(mo["prompt_name"], "Watchmaker Mo")
        self.assertNotEqual(zhou["color"], mo["color"])
        for person in people.values():
            self.assertEqual(len(person["appearance_refs"]), 1)
            reference = person["appearance_refs"][0]
            self.assertEqual(reference["target_id"], person["id"])
            self.assertEqual(reference["source"], "segment-01/attempt-01/video.mp4")
            self.assertTrue((self.directory / reference["file"]).is_file())

        walking = [scene for scene in zhou["dynamic_scenes"] if scene["scene_id"] == "hall"]
        self.assertEqual(len(walking), 1)
        self.assertEqual(walking[0], {
            "scene_id": "hall", "shot": 2, "start_frame": 54, "end_frame": 96,
            "action": "Walks past the pillars, then shakes her head gently.",
            "clip": "segment-02/attempt-02/video.mp4",
        })
        self.assertEqual({scene["scene_id"] for scene in mo["dynamic_scenes"]}, {"shop"})
        for request in self.service.submit.call_args_list[1:]:
            prompt = request.args[0]
            self.assertIn(f"Zhou Ning is the {zhou['color']} figure in <Video 1>", prompt)
            self.assertIn(f"Watchmaker Mo is the {mo['color']} figure in <Video 1>", prompt)
            self.assertIn("Zhou Ning: Walks past the pillars, then shakes her head gently.", prompt)

    def test_legacy_label_survives_a_new_model_alias(self):
        from movie.appearance_db import build_appearance_db, normalize_legacy_world

        legacy = {**music_box(["body", "head"]), "id": "mo", "kind": "person", "label": "Watchmaker Mo", "color": "#4a91d2"}
        pure_legacy, extracted = normalize_legacy_world({"scenes": [], "entities": [legacy]})
        self.assertNotIn("color", pure_legacy["entities"][0])
        update = {**music_box(["body", "head"]), "id": "mo", "kind": "person", "label": "Mo by the window"}
        db = build_appearance_db({"scenes": [], "entities": [update]}, existing=extracted)
        self.assertEqual(db["identities"]["mo"]["prompt_name"], "Watchmaker Mo")
        self.assertEqual(db["identities"]["mo"]["identity_color"], "#4a91d2")

        with self.assertRaises(InvalidModelData):
            overlay({"scenes": [], "entities": []}, {"scenes": [], "entities": [legacy]})

    def test_legacy_box_ranges_do_not_enter_the_h3_prompt(self):
        prop = music_box(["body", "lid"])
        plan = {"duration": 4, "prompt": "Establish the workshop.", "shots": [{
            **shot(0, "shop"), "tracks": [{
                "entity_id": prop["id"], "action": "Hold the lid open.",
                "box_ranges": [{"start_frame": 24, "end_frame": 40,
                                "details": "OBSOLETE replacement detail."}],
            }],
        }]}

        prompt = compile_prompt(plan, [], {"scenes": [], "entities": [prop]}, use_proxy=True)

        self.assertIn("Hold the lid open.", prompt)
        self.assertNotIn("OBSOLETE replacement detail", prompt)
        self.assertNotIn("cuboid", prompt.lower())

    def test_invalid_guide_replans_before_spending_another_h3_attempt(self):
        def reject_guide(*args):
            raise ProxyQualityError("Shot 1: guide is featureless.")

        with patch("movie.pipeline.render_proxy", side_effect=reject_guide) as render, \
             patch("movie.pipeline.evidence", side_effect=evidence_stub), \
             self.assertRaisesRegex(RuntimeError, "featureless"):
            self.runner().run()
        self.assertEqual(render.call_count, 2)
        self.assertEqual(self.service.submit.call_count, 1)  # Only the guide-free first clip was sent.
        self.assertEqual(self.image_generator.generate.call_count, 1)
        self.assertIn("featureless", self.agent.preparations[-1][0]["validation_error"])
        self.assertFalse((self.directory / "segment-02/attempt-01/submission.json").exists())

    def test_cut_freezes_the_photo_before_a_camera_replan(self):
        attempt = self.directory / "attempt"
        attempt.mkdir()
        ref = {"id": "i", "file": "tile.jpg", "kind": "identity", "target_id": "tile", "view": "side"}
        Image.new("RGB", (32, 32)).save(self.directory / "tile.jpg")
        plan = {"opening_frame": {"description": "A tile on a table.", "reference_ids": ["i"]},
                "shots": [{"identity_ids": ["tile"]}]}
        movie = self.runner()
        staging = {"entities": []}
        opening = movie.prepare_opening(attempt, plan, [ref], "cut", None, staging=staging)
        seed = self.directory.resolve() / opening["seed_frame"]
        self.assertEqual(self.image_generator.generate.call_args.args[1], [seed, self.directory.resolve() / "tile.jpg"])
        plan["opening_frame"]["description"] = "Different camera planning on resume."
        self.assertEqual(movie.prepare_opening(attempt, plan, [ref], "cut", None, staging=staging), opening)
        self.image_generator.generate.assert_called_once()
        self.seed.assert_called_once()

    def test_unsolved_photo_pose_blocks_video_without_repainting_the_photo(self):
        self.agent.second_transition = "cut"
        self.fit.side_effect = RuntimeError("No grounded photo camera.")
        with patch("movie.pipeline.render_proxy", side_effect=render_stub) as render, \
             patch("movie.pipeline.evidence", side_effect=evidence_stub):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "grounded photo"):
                    self.runner().run()
        render.assert_not_called()
        self.assertEqual(self.service.submit.call_count, 1)
        self.assertEqual(self.image_generator.generate.call_count, 2)
        self.assertFalse((self.directory / "segment-02/attempt-01/submission.json").exists())

    def test_exported_pose_cannot_silently_change_the_opening_lens(self):
        def changed_lens(world, plan, folder):
            proxy = render_stub(world, plan, folder)
            camera_file = folder / "camera_trajectory.json"
            camera = read(camera_file)
            camera["trajectory"][0]["fov"] += 10
            write(camera_file, camera)
            return proxy
        with patch("movie.pipeline.render_proxy", side_effect=changed_lens), \
             patch("movie.pipeline.evidence", side_effect=evidence_stub):
            with self.assertRaisesRegex(RuntimeError, "frame-zero lens"):
                self.runner().run()
        self.assertEqual(self.service.submit.call_count, 1)

    def test_existing_task_id_resumes_polling_without_resubmission(self):
        attempt = self.directory / "segment-01" / "attempt-01"
        write(attempt / "submission.json", {"state": "submitted", "task_id": "saved-task"})

        clip = self.runner().generate_video(attempt, "Prompt", [], None, 4)

        self.service.submit.assert_not_called()
        self.service.status.assert_called_once_with("saved-task")
        self.assertEqual(clip.read_text(encoding="utf-8"), "saved-task")
