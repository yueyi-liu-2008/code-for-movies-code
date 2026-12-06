import unittest
from itertools import product

import numpy as np

from movie.camera_local_refine import propose, silhouette_error
from movie.opening_camera import ASPECT, _angles, _screen


class LocalPoseTests(unittest.TestCase):
    def setUp(self):
        self.vertices = np.asarray(list(product((-1.6, 1.6), (.1, 1.5), (-1., 1.))))
        self.truth = {"position": [.3, 1.8, 8.], "target": [0, .85, 0], "fov": 43,
                      "frame": 0, "focus_entity_id": "subject"}
        self.seed = {**self.truth, "position": [.44, 2.1, 8.65], "target": [.15, 1., 0]}
        xy = self.project(self.truth)
        self.matches = [{"world": w.tolist(), "photo_xy": x.tolist()}
                        for w, x in zip(self.vertices, xy)]
        self.bounds = {"subject": list(xy.min(axis=0)) + list(xy.max(axis=0))}
        self.objects = {"subject": self.vertices}

    def project(self, camera):
        return _screen(self.vertices, np.asarray(camera["position"]), *_angles(camera),
                       camera["fov"], ASPECT)[0]

    def test_boxes_and_internal_landmarks_converge_without_changing_optics(self):
        result = propose(self.seed, self.matches, self.bounds, self.objects, 1)
        initial = silhouette_error(self.seed, self.bounds, self.objects)
        after = silhouette_error(result, self.bounds, self.objects)
        self.assertLess(after, initial / 20)
        self.assertEqual((result["fov"], result["frame"], result["focus_entity_id"]),
                         (43, 0, "subject"))

    def test_landmarks_work_without_an_identifiable_instance(self):
        result = propose(self.seed, self.matches, {}, self.objects, 2)
        self.assertIsNone(silhouette_error(result, {}, self.objects))
        self.assertLess(np.max(np.abs(self.project(result) - self.project(self.truth))), .02)
        self.assertEqual(propose(self.seed, self.matches[:3], {}, {}, 1), self.seed)

    def test_mismatched_shape_cannot_overrule_feature_projection(self):
        result = propose(self.truth, self.matches, {"subject": [4., 3., 96., 99.]}, self.objects, 2)
        point_error = np.linalg.norm(self.project(result) - self.project(self.truth), axis=1)
        self.assertLessEqual(float(np.median(point_error)), .80001)

    def test_object_behind_camera_produces_no_valid_box(self):
        obj = {"subject": self.vertices + [0, 0, 25.]}
        self.assertIsNone(silhouette_error(self.seed, self.bounds, obj))
        result = propose(self.seed, self.matches, self.bounds, obj, 1)
        self.assertLess(np.max(np.abs(self.project(result) - self.project(self.truth))), .02)
