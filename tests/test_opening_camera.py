import unittest

import numpy as np

from movie.opening_camera import _angles, _screen, solve_camera
from movie.pipeline import PipelineError


class OpeningCameraTests(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array([[-1.8, .3, -1], [1., 1., 0], [-.8, 1.6, 2.2], [.5, .2, 1.6],
                             [.3, .4, -.4], [1.4, 2., .5], [-1.4, 1.7, .6], [1.1, .7, -1.2],
                             [0., 1.8, -.6], [.3, .2, 2.1], [-.3, 1.3, .8], [-1.9, .8, -2.]])
        self.seed = {"frame":0, "position":[0, 2, 8],"target":[0.,1.,0],"fov":47}
        self.pose = {"frame":0,"position":[2.4, 3.5, 6.1],"target":[-.4, .7, .3],"fov":47}

    def test_three_camera_basis_y_up_and_vertical_fov(self):
        points = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        pixel, depth = _screen(points, np.array([0., 0., 4.]), 0, 0, 90, 2)
        np.testing.assert_allclose(pixel, [[56.25, 50.], [50., 37.5], [50., 50.]])
        np.testing.assert_allclose(depth, [4., 4., 3.])
        reverse = dict(position=[0,0,-4], target=[0,0,0])
        pixel, _ = _screen(points, np.array(reverse["position"]), *_angles(reverse), 90, 2)
        self.assertAlmostEqual(pixel[0, 0], 43.75)

    def test_fitted_camera_has_to_keep_photographed_identity_order(self):
        from movie.opening_camera import _verify_roles
        cam = {"position":[0,1,4], "target":[0,1,0], "fov":45}
        matches = [{"world":[0,1,1],"photo_xy":[50,50],"entity":"companion"},
                   {"world":[0,1,0],"photo_xy":[50,50],"entity":"lead"}]
        order = ["companion","lead"]
        self.assertEqual(_verify_roles(cam, matches, {"near_to_far":order}, [])["near_to_far"], order)
        with self.assertRaisesRegex(PipelineError, "inverts"):
            _verify_roles(cam, matches, {"near_to_far":list(reversed(order))}, [])

    def test_known_geometry_and_outlier_recover_camera(self):
        yaw, pitch = _angles(self.pose)
        obs = _screen(self.xyz, np.array(self.pose["position"]), yaw, pitch, 47, 16/9)[0]
        obs[-1] += [25,-20]
        fitted, report = solve_camera(self.seed, self.xyz, obs, focus_indices=list(range(8)))
        np.testing.assert_allclose(fitted["position"], self.pose["position"], atol=.001)
        self.assertEqual(fitted["frame"],0)
        self.assertNotIn(11,report["inlier_indices"])
        self.assertLess(report["fit_median_error_pp"], .01)
        self.assertGreater(np.linalg.norm(np.subtract(fitted["target"],fitted["position"])), 3.)

    def test_collinear_features_or_identical_pixels_are_ambiguous(self):
        with self.assertRaisesRegex(PipelineError,"collinear"):
            solve_camera(self.seed, np.stack([np.arange(9),np.zeros(9),np.zeros(9)], axis=1), np.full((9,2), 40))
        with self.assertRaisesRegex(PipelineError,"too little"):
            solve_camera(self.seed, self.xyz, np.full((len(self.xyz),2), 40))


class IterativeOpeningTests(unittest.TestCase):
    def setUp(self):
        self.pose = {"frame": 0, "position": [0, 1, 8], "target": [0, 1, 0], "fov": 46}
        self.seed = self.translated(.95)
        rng = np.random.default_rng(40)
        xyz = rng.uniform([-2.5, -.7, -2], [2.5, 2.7, 2], (22, 3))
        xy = _screen(xyz, np.array(self.pose["position"]), *_angles(self.pose), 46, 16/9)[0]
        self.rows = [{"entity": "subject", "name": f"corner {i}", "world": p.tolist(),
                      "photo_xy": pixel.tolist()} for i, (p, pixel) in enumerate(zip(xyz, xy))]

    def translated(self, displacement):
        return {**self.pose, "position": [displacement, 1, 8], "target": [displacement, 1, 0]}

    def test_rounds_use_one_fixed_holdout_and_reject_worse_local_candidates(self):
        from unittest.mock import patch
        from movie.opening_camera import _fit_round, _refine_local

        fixed_training = []
        proposal_starts = []
        def fixed_solver(seed, training, track_ids):
            result = _fit_round(seed, training, track_ids)
            result["camera"] = self.translated(.36)
            fixed_training.extend(training)
            return result
        def local_proposal(camera, training, bounds, vertices, step):
            self.assertEqual(training, fixed_training)
            proposal_starts.append(camera)
            return self.translated(.18 if step == 1 else .3)
        with patch("movie.opening_camera._fit_round", side_effect=fixed_solver), \
             patch("movie.camera_local_refine.propose", side_effect=local_proposal):
            result = _refine_local(self.seed, self.pose, self.rows, {"subject"}, {}, {})
        self.assertEqual(result["selected_round"], 2)
        self.assertEqual(result["camera"], self.translated(.18))
        self.assertFalse(result["rounds"][-1]["accepted"])
        self.assertEqual(proposal_starts, [self.translated(.36), self.translated(.18)])
        held = {x["name"] for x in result["verification_points"]}
        self.assertGreaterEqual(len(held), 4)
        self.assertTrue(held.isdisjoint({x["name"] for x in fixed_training}))

    def test_one_semantic_batch_per_fresh_photo_and_none_when_resuming(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        from PIL import Image
        from movie.opening_camera import fit_opening_camera
        from movie.pipeline import write
        first = {"camera":[self.seed],"tracks":[{"entity_id":"subject"}],"visible_scene_ids":["s"]}
        sim = {"shots":[first]}
        model = Mock()
        def observed(agent, scene, cameras, photo, entities, folder):
            folder.mkdir(parents=True)
            agent._request()
            write(folder/"matches.json", {"matches":self.rows,"selected":0})
            return 0, self.rows
        def render(scene, folder, requests):
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(len(requests)):
                Image.new("RGB", (160,90)).save(folder/f"view-{i}.png")
            return [[] for _ in requests]
        with TemporaryDirectory() as path, patch("movie.opening_camera.build_simulation", return_value=sim), \
             patch("movie.opening_camera._ray_matches", side_effect=observed), \
             patch("movie.opening_camera._calibrate", side_effect=render), \
             patch("movie.camera_silhouette.photo_bounds", return_value={}):
            folder=Path(path)
            photo=folder/"photo.png"
            Image.new("RGB",(160,90)).save(photo)
            first_camera, report = fit_opening_camera(model, {"entities":[]}, {}, photo, folder)
            repeated, _ = fit_opening_camera(model, {"entities":[]}, {}, photo, folder)
        self.assertEqual(first_camera, repeated)
        self.assertEqual(report["refinement_model_calls"], 0)
        self.assertGreaterEqual(len(report["rounds"]), 2)
        model._request.assert_called_once()

    def test_too_few_correspondences_block_the_camera_without_extra_vision_calls(self):
        from movie.opening_camera import _refine_local
        with self.assertRaisesRegex(RuntimeError, "six"):
            _refine_local(self.seed, self.seed, self.rows[:4], {"subject"}, {}, {})


class RepositionedSceneEvidenceTests(unittest.TestCase):
    def test_transfers_mounted_feature_in_object_local_coordinates(self):
        from movie.opening_recovery import _relocate
        old = {"parts": [{"id": "head"}], "size": [1, 2, 1], "position": [2, .4, 5], "yaw": 0.}
        new = {**old, "position": [2, 0., -1], "yaw": np.pi / 2}
        np.testing.assert_allclose(_relocate([[2, 1.7, 5.2]], old, new), [[2.2, 1.3, -1.]])
        with self.assertRaisesRegex(PipelineError, "mesh changed"):
            _relocate([2, 1.7, 5.2], old, {**new, "parts": [{"id": "new_head"}]})

    def test_candidate_camera_grid_stays_behind_identified_foreground(self):
        from movie.opening_recovery import _camera_grid
        pose = {"frame": 0, "position": [0, 1.2, 3], "target": [0, 1.1, 0], "fov": 40}
        entities = {"near": {"position": [0, .4, 1], "size": [.5, 1.5, .5]},
                    "far": {"position": [0, 0, -1], "size": [.6, 1.7, .6]}}
        grid = _camera_grid(pose, entities, ["near", "far"])
        self.assertTrue(all(camera["position"][2] > camera["target"][2] for camera in grid))
        self.assertTrue(all(camera["fov"] == pose["fov"] for camera in grid))
